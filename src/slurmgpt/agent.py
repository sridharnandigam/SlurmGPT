from __future__ import annotations

import logging
import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents import Agent, RunContextWrapper, Runner, function_tool, set_default_openai_client, set_default_openai_key

from .config import parse_env
from .tunnel import TunnelError


AGENT_ENV_FILE_NAME = ".agent.env"
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
DEFAULT_AGENT_NAME = "SlurmGPT"
DEFAULT_AGENT_INSTRUCTIONS = (
    "You are a SLURM operations assistant embedded in a local terminal UI. "
    "Use the available tools to inspect tunnel state and run SLURM commands when the user asks "
    "for live cluster information. Prefer tool calls over guessing. "
    "You also have read-only login-node exploration tools for directory inspection. "
    "Those tools are limited to these commands only: `pwd`, `ls`, `find`, `du`, and `stat`. "
    "Do not attempt to execute scripts, shells, Python, or any custom command outside that allowlist. "
    "Use `run_sbatch_tool` only when the user clearly wants to submit a project with `sbatch` and you "
    "have both a local project directory and a remote directory. "
    "SCP transfer is already implemented internally; you only need to provide the local project directory "
    "and the remote directory to the tool. "
    "The project directory must contain exactly one `.sbatch` entry script, which will be submitted after upload. "
    "Before calling `run_sbatch_tool`, first verify the relevant local path exists with `inspect_local_path_tool`. "
    "When a user wants to submit from a local directory or repository, check that directory first, then submit. "
    "After `run_sbatch_tool`, treat a returned result as success unless the tool raised an error. "
    "Do not wait for the submitted SLURM job to finish. Once `run_sbatch_tool` returns successfully, stop calling tools "
    "and reply with the returned job ID. Do not perform extra post-submit checks unless the user explicitly asks for them."
)
CHAT_HISTORY_LIMIT = 20
DEFAULT_MAX_TURNS = 20
logger = logging.getLogger(__name__)


class AgentError(RuntimeError):
    """Raised when the agent scaffold cannot be initialized or run."""


@dataclass(frozen=True)
class OpenAIConfig:
    api_key: str | None
    model: str
    base_url: str | None = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)


@dataclass(frozen=True)
class SlurmAgentContext:
    app: object


def agent_env_path(root: Path) -> Path:
    return root / AGENT_ENV_FILE_NAME


def load_agent_config(root: Path) -> OpenAIConfig:
    path = agent_env_path(root)
    file_values = parse_env(path) if path.exists() else {}
    return OpenAIConfig(
        api_key=os.environ.get("OPENAI_API_KEY") or file_values.get("OPENAI_API_KEY"),
        model=os.environ.get("OPENAI_MODEL") or file_values.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL,
        base_url=os.environ.get("OPENAI_BASE_URL") or file_values.get("OPENAI_BASE_URL"),
    )


class SlurmAgent:
    def __init__(
        self,
        app: object,
        config: OpenAIConfig,
        *,
        name: str = DEFAULT_AGENT_NAME,
        instructions: str = DEFAULT_AGENT_INSTRUCTIONS,
    ) -> None:
        self.app = app
        self.config = config
        self.name = name
        self.instructions = instructions
        self._agent: Any | None = None

    @classmethod
    def from_app(cls, app: object) -> "SlurmAgent":
        root = Path(getattr(app, "root", Path.cwd()))
        return cls(app, load_agent_config(root))

    async def run(self, prompt: str) -> str:
        if not self.config.is_configured:
            raise AgentError(
                f"Create `{agent_env_path(self.root)}` with `OPENAI_API_KEY=...` "
                "to enable OpenAI Agent SDK execution."
            )

        prompt_with_history = self._prompt_with_chat_history(prompt)
        logger.info("agent run start prompt=%r", prompt)
        try:
            result = await Runner.run(
                self.sdk_agent,
                prompt_with_history,
                context=SlurmAgentContext(app=self.app),
                max_turns=DEFAULT_MAX_TURNS,
            )
        except Exception:
            logger.exception("agent run failed prompt=%r", prompt)
            raise
        final_output = getattr(result, "final_output", None)
        if final_output is None:
            raise AgentError("Agent finished without a final response.")
        logger.info("agent run complete final_output=%r", final_output)
        return str(final_output)

    @property
    def root(self) -> Path:
        return Path(getattr(self.app, "root", Path.cwd()))

    @property
    def sdk_agent(self) -> Any:
        if self._agent is None:
            self._configure_openai()
            self._agent = Agent(
                name=self.name,
                model=self.config.model,
                instructions=self.instructions,
                tools=self._build_tools(),
            )
        return self._agent

    def _configure_openai(self) -> None:
        set_default_openai_key(self.config.api_key)
        set_default_openai_client(self._build_openai_client())

    def _build_openai_client(self) -> Any:
        if not self.config.api_key:
            raise AgentError("Missing OPENAI_API_KEY. Configure it in `.agent.env` or the process environment.")

        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise AgentError("The `openai` package is not installed. Install the agent dependencies first.") from exc

        client_kwargs: dict[str, str] = {"api_key": self.config.api_key}
        if self.config.base_url:
            client_kwargs["base_url"] = self.config.base_url
        return AsyncOpenAI(**client_kwargs)

    def _build_tools(self) -> list[Any]:
        agent = self

        @function_tool
        def get_tunnel_status_tool(wrapper: RunContextWrapper[SlurmAgentContext]) -> str:
            """Return the current SSH tunnel status and endpoint details."""
            return agent._log_tool_call("get_tunnel_status_tool", agent.get_tunnel_status)

        @function_tool
        def retry_tunnel_tool(wrapper: RunContextWrapper[SlurmAgentContext]) -> str:
            """Restart the SSH tunnel if it is disconnected or stale."""
            return agent._log_tool_call("retry_tunnel_tool", agent.retry_tunnel)

        @function_tool
        def inspect_local_path_tool(wrapper: RunContextWrapper[SlurmAgentContext], path: str) -> str:
            """Inspect a local filesystem path before upload or submission.

            Use this before `run_sbatch_tool` when the user references a local directory
            or repository.

            Args:
                path: Local path to inspect.
            """
            return agent._log_tool_call("inspect_local_path_tool", agent.inspect_local_path, path=path)

        @function_tool
        def run_squeue_tool(wrapper: RunContextWrapper[SlurmAgentContext], arguments: str = "") -> str:
            """Run `squeue` with optional CLI arguments.

            Args:
                arguments: Optional argument string, for example `--me` or `-j 12345`.
            """
            return agent._log_tool_call("run_squeue_tool", agent.run_squeue, arguments=arguments)

        @function_tool
        def run_sacct_tool(wrapper: RunContextWrapper[SlurmAgentContext], arguments: str = "") -> str:
            """Run `sacct` with optional CLI arguments.

            Args:
                arguments: Optional argument string, for example `-j 12345 --format=JobID,State`.
            """
            return agent._log_tool_call("run_sacct_tool", agent.run_sacct, arguments=arguments)

        @function_tool
        def run_sstat_tool(wrapper: RunContextWrapper[SlurmAgentContext], arguments: str = "") -> str:
            """Run `sstat` with optional CLI arguments.

            Args:
                arguments: Optional argument string, for example `-j 12345.batch --format=AveCPU,MaxRSS`.
            """
            return agent._log_tool_call("run_sstat_tool", agent.run_sstat, arguments=arguments)

        @function_tool
        def run_sbatch_tool(
            wrapper: RunContextWrapper[SlurmAgentContext],
            local_project_directory: str,
            remote_directory: str,
        ) -> str:
            """Upload a local project directory, then submit its `.sbatch` entry script.

            Workflow requirement:
            1. Verify the relevant local path with `inspect_local_path_tool` first.
            2. Call this tool.
            3. If it returns successfully, stop and report the returned job ID.
            4. Do not wait for job completion and do not make extra tool calls unless the user asks.

            Args:
                local_project_directory: Local project directory to upload recursively with SCP.
                    SCP is already implemented internally. This directory must contain exactly one
                    `.sbatch` file that will be used as the entry script.
                remote_directory: Remote parent directory where the uploaded project directory should
                    be copied before submission.
            """
            return agent._log_tool_call(
                "run_sbatch_tool",
                agent.run_sbatch,
                local_project_directory=local_project_directory,
                remote_directory=remote_directory,
            )

        @function_tool
        def explore_login_node_tool(wrapper: RunContextWrapper[SlurmAgentContext], arguments: str = "") -> str:
            """Inspect login-node directories with read-only commands only.

            Allowed commands are limited to: `pwd`, `ls`, `find`, `du`, and `stat`.

            Args:
                arguments: Full command line to run, for example `ls -lah ~/project` or
                    `find ~/project -maxdepth 2 -type d`.
            """
            return agent._log_tool_call("explore_login_node_tool", agent.run_exploration_command, arguments=arguments)

        @function_tool
        def list_remote_directory_tool(wrapper: RunContextWrapper[SlurmAgentContext], path: str = "~") -> str:
            """List a remote directory on the login node with `ls -lah`.

            Args:
                path: Remote directory path to inspect. Defaults to the remote home directory.
            """
            normalized_path = path.strip() or "~"
            return agent._log_tool_call(
                "list_remote_directory_tool",
                agent.run_exploration_command,
                arguments=f"ls -lah {shlex.quote(normalized_path)}",
            )

        return [
            get_tunnel_status_tool,
            retry_tunnel_tool,
            inspect_local_path_tool,
            run_squeue_tool,
            run_sacct_tool,
            run_sstat_tool,
            run_sbatch_tool,
            explore_login_node_tool,
            list_remote_directory_tool,
        ]

    def get_tunnel_status(self) -> str:
        tunnel = self.app.tunnel
        if tunnel is None:
            return "Tunnel is not connected."
        return (
            f"Tunnel is active on {tunnel.info.local_host}:{tunnel.info.local_port} "
            f"for {tunnel.info.remote_host}:{tunnel.info.remote_port} via {tunnel.info.cluster_endpoint}."
        )

    def retry_tunnel(self) -> str:
        self.app.retry_tunnel()
        return self.get_tunnel_status()

    def _log_tool_call(self, tool_name: str, func: Any, /, **kwargs: Any) -> str:
        logger.info("tool start %s args=%r", tool_name, kwargs)
        try:
            result = func(**kwargs)
        except Exception:
            logger.exception("tool failed %s args=%r", tool_name, kwargs)
            raise
        logger.info("tool complete %s result=%r", tool_name, result)
        return str(result)

    def inspect_local_path(self, path: str) -> str:
        candidate = self._resolve_local_path(path)
        resolved = Path(candidate)
        if not resolved.exists():
            return f"Local path does not exist: {resolved}"
        if resolved.is_dir():
            return f"Local directory exists: {resolved}"
        if resolved.is_file():
            return f"Local file exists: {resolved}"
        return f"Local path exists but is not a regular file or directory: {resolved}"

    def run_squeue(self, arguments: str = "") -> str:
        return self._run_command("squeue", arguments)

    def run_sacct(self, arguments: str = "") -> str:
        return self._run_command("sacct", arguments)

    def run_sstat(self, arguments: str = "") -> str:
        return self._run_command("sstat", arguments)

    def run_sbatch(self, local_project_directory: str, remote_directory: str) -> str:
        resolved_project_directory = self._resolve_local_path(local_project_directory)
        return self.app.run_slurm_command(["sbatch", resolved_project_directory, remote_directory])

    def run_exploration_command(self, arguments: str = "") -> str:
        argv = self._parse_command_arguments(arguments)
        if not argv:
            raise AgentError("A login-node exploration command is required.")
        return self.app.run_exploration_command(argv)

    def _run_command(self, executable: str, arguments: str) -> str:
        argv = [executable, *self._parse_command_arguments(arguments)]
        return self.app.run_slurm_command(argv)

    def _parse_command_arguments(self, arguments: str) -> list[str]:
        if not arguments.strip():
            return []
        try:
            return shlex.split(arguments)
        except ValueError as exc:
            raise AgentError(f"Invalid command arguments: {exc}") from exc

    def _resolve_local_path(self, value: str) -> str:
        candidate = Path(value).expanduser()
        if candidate.is_absolute():
            return str(candidate)
        return str((self.root / candidate).resolve())

    def _prompt_with_chat_history(self, prompt: str) -> str:
        history_getter = getattr(self.app, "recent_chat_messages", None)
        if not callable(history_getter):
            return prompt

        raw_messages = history_getter(CHAT_HISTORY_LIMIT)
        history_lines: list[str] = []
        for message in raw_messages:
            role = str(getattr(message, "role", "")).strip().lower()
            content = str(getattr(message, "content", "")).strip()
            if not role or not content:
                continue
            history_lines.append(f"{role.title()}: {content}")

        if not history_lines:
            return prompt

        return "\n".join(
            [
                "Use the recent chat history below as conversation context.",
                "Recent chat history:",
                *history_lines,
                "Respond to the latest user message.",
            ]
        )


async def run_agent_prompt(app: object, prompt: str) -> str:
    try:
        return await SlurmAgent.from_app(app).run(prompt)
    except (AgentError, TunnelError) as exc:
        return f"Agent setup error: {exc}"
    except Exception as exc:
        return f"Agent execution failed: {exc}"
