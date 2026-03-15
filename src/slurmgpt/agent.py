from __future__ import annotations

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
    "Use `run_sbatch_tool` only when the user clearly wants to submit a local batch script and you "
    "have both a local script path and a remote directory."
)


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

        result = await Runner.run(self.sdk_agent, prompt, context=SlurmAgentContext(app=self.app))
        final_output = getattr(result, "final_output", None)
        if final_output is None:
            raise AgentError("Agent finished without a final response.")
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
            return agent.get_tunnel_status()

        @function_tool
        def retry_tunnel_tool(wrapper: RunContextWrapper[SlurmAgentContext]) -> str:
            """Restart the SSH tunnel if it is disconnected or stale."""
            return agent.retry_tunnel()

        @function_tool
        def run_squeue_tool(wrapper: RunContextWrapper[SlurmAgentContext], arguments: str = "") -> str:
            """Run `squeue` with optional CLI arguments.

            Args:
                arguments: Optional argument string, for example `--me` or `-j 12345`.
            """
            return agent.run_squeue(arguments)

        @function_tool
        def run_sacct_tool(wrapper: RunContextWrapper[SlurmAgentContext], arguments: str = "") -> str:
            """Run `sacct` with optional CLI arguments.

            Args:
                arguments: Optional argument string, for example `-j 12345 --format=JobID,State`.
            """
            return agent.run_sacct(arguments)

        @function_tool
        def run_sstat_tool(wrapper: RunContextWrapper[SlurmAgentContext], arguments: str = "") -> str:
            """Run `sstat` with optional CLI arguments.

            Args:
                arguments: Optional argument string, for example `-j 12345.batch --format=AveCPU,MaxRSS`.
            """
            return agent.run_sstat(arguments)

        @function_tool
        def run_sbatch_tool(
            wrapper: RunContextWrapper[SlurmAgentContext],
            local_batch_script: str,
            remote_directory: str,
        ) -> str:
            """Upload a local batch script, then submit it with `sbatch`.

            Args:
                local_batch_script: Local path to the `.sbatch` script to upload.
                remote_directory: Remote directory where the script should be copied before submission.
            """
            return agent.run_sbatch(local_batch_script, remote_directory)

        return [
            get_tunnel_status_tool,
            retry_tunnel_tool,
            run_squeue_tool,
            run_sacct_tool,
            run_sstat_tool,
            run_sbatch_tool,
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

    def run_squeue(self, arguments: str = "") -> str:
        return self._run_command("squeue", arguments)

    def run_sacct(self, arguments: str = "") -> str:
        return self._run_command("sacct", arguments)

    def run_sstat(self, arguments: str = "") -> str:
        return self._run_command("sstat", arguments)

    def run_sbatch(self, local_batch_script: str, remote_directory: str) -> str:
        resolved_script = self._resolve_local_path(local_batch_script)
        return self.app.run_slurm_command(["sbatch", resolved_script, remote_directory])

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


async def run_agent_prompt(app: object, prompt: str) -> str:
    try:
        return await SlurmAgent.from_app(app).run(prompt)
    except (AgentError, TunnelError) as exc:
        return f"Agent setup error: {exc}"
    except Exception as exc:
        return f"Agent execution failed: {exc}"
