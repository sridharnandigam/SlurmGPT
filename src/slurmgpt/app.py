from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path

from textual import events
from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.widgets import Footer, Header, Input, TextArea

from .agent import run_agent_prompt
from .config import PROMPTS, SlurmConfig, env_path, has_complete_config, load_config, save_env
from .router import CommandContext, CommandRouter
from .tunnel import ALLOWED_SLURM_COMMANDS, SshTunnel, TunnelError


FIELD_ORDER = [
    "SLURM_USER_NAME",
    "SLURM_JWT",
    "SLURM_API_URL",
    "SLURM_API_PORT",
    "SLURM_CLUSTER_ENDPOINT",
]

COMMAND_HISTORY_LIMIT = 20
CHAT_HISTORY_LIMIT = 20


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


class SlurmGPTApp(App[None]):
    CSS = """
    Screen {
        layout: vertical;
    }

    #body {
        height: 1fr;
        padding: 1 2;
    }

    #transcript {
        height: 1fr;
        border: solid $primary;
    }

    #command {
        margin-top: 1;
    }
    """

    BINDINGS = [("ctrl+c", "quit", "Quit")]

    def __init__(self, root: Path | None = None) -> None:
        super().__init__()
        self.root = root or Path.cwd()
        self._env_path = env_path(self.root)
        self._transcript: TextArea | None = None
        self._input: Input | None = None
        self._answers: dict[str, str] = {}
        self._setup_index = 0
        self._config: SlurmConfig | None = None
        self._tunnel: SshTunnel | None = None
        self._mode = "boot"
        self._command_history: list[str] = []
        self._chat_history: list[ChatMessage] = []
        self._history_index: int | None = None
        self._history_pending_value = ""

        ## Custom router for commands + subcommands
        self._router = build_command_router()

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Vertical(id="body"):
            yield TextArea("", id="transcript", read_only=True)
            yield Input(placeholder="Starting SlurmGPT...", id="command")
        yield Footer()

    def on_mount(self) -> None:
        self._transcript = self.query_one("#transcript", TextArea)
        self._input = self.query_one("#command", Input)
        self.call_after_refresh(self._focus_input)
        self._write_line("SlurmGPT")
        self._write_line("")

        if has_complete_config(self._env_path):
            try:
                self._config = load_config(self._env_path)
            except ValueError as exc:
                self._write_line(f"Failed to load .env: {exc}")
                self._begin_setup()
                return

            self._write_line(f"Loaded configuration from {self._env_path}.")
            self._start_tunnel()
            return

        self._begin_setup()

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        raw_value = event.value.strip()
        event.input.value = ""
        self._echo_input(raw_value)

        if self._mode == "setup":
            self._handle_setup_input(raw_value)
            self.call_after_refresh(self._focus_input)
            return

        self._remember_command(raw_value)
        await self._handle_command(raw_value)
        self.call_after_refresh(self._focus_input)

    def on_key(self, event: events.Key) -> None:
        if event.key not in {"up", "down"}:
            return
        if self._mode == "setup" or self._input is None or self.focused is not self._input:
            return
        if not self._command_history:
            return

        if event.key == "up":
            self._show_previous_command()
        else:
            self._show_next_command()

        event.stop()
        event.prevent_default()

    def action_quit(self) -> None:
        self.exit()

    def on_unmount(self) -> None:
        if self._tunnel is not None:
            self._tunnel.stop()
            self._tunnel = None

    def _begin_setup(self) -> None:
        self._mode = "setup"
        self._answers = {}
        self._setup_index = 0
        self._write_line("No complete .env file found.")
        self._write_line("Enter the required SLURM values.")
        self._prompt_next_field()

    def _prompt_next_field(self) -> None:
        if self._setup_index >= len(FIELD_ORDER):
            self._finish_setup()
            return

        key = FIELD_ORDER[self._setup_index]
        label = PROMPTS[key]
        assert self._input is not None
        self._input.placeholder = f"{label}"
        self._write_line(f"{label}:")

    def _handle_setup_input(self, value: str) -> None:
        key = FIELD_ORDER[self._setup_index]
        if not value:
            self._write_line(f"{PROMPTS[key]} is required.")
            self._prompt_next_field()
            return

        self._answers[key] = value
        self._setup_index += 1
        self._prompt_next_field()

    def _finish_setup(self) -> None:
        self._config = SlurmConfig.from_mapping(self._answers).with_default_ssh_user()
        save_env(self._env_path, self._config)
        self._write_line(f"Saved configuration to {self._env_path}.")
        self._start_tunnel()


    ## SSH Tunnel Setup
    def _start_tunnel(self) -> None:
        assert self._config is not None
        self._mode = "session"
        assert self._input is not None
        self._input.placeholder = "Enter /help or ask the agent"
        self._write_line("Establishing SSH tunnel...")

        try:
            self._tunnel = SshTunnel.start(self._config)
        except TunnelError as exc:
            self._write_line(f"Failed to establish SSH tunnel: {exc}")
            self._write_line("Use `/tunnel retry` to try again or `/quit` to exit.")
            return

        self._write_line(
            "Tunnel ready at "
            f"http://{self._tunnel.info.local_host}:{self._tunnel.info.local_port} "
            f"to {self._tunnel.info.remote_host}:{self._tunnel.info.remote_port} "
            f"via {self._tunnel.info.cluster_endpoint}."
        )
        self._write_line("")
        self._write_line(self._router.help_text())

    async def _handle_command(self, value: str) -> None:
        if not value:
            return
        if self._router.dispatch(self, value):
            return
        self._remember_chat_message("user", value)
        thinking_message = "Thinking..."
        self._write_line(thinking_message)
        response = await run_agent_prompt(self, value)
        self._remember_chat_message("assistant", response)
        self._replace_last_line(thinking_message, response)

    def _echo_input(self, value: str) -> None:
        if self._mode == "setup" and self._setup_index < len(FIELD_ORDER):
            key = FIELD_ORDER[self._setup_index]
            if key == "SLURM_JWT" and value:
                self._write_line("> " + "*" * min(len(value), 12))
                return
        self._write_line(f"> {value}")

    def _write_line(self, message: str) -> None:
        assert self._transcript is not None
        existing = self._transcript.text
        self._transcript.text = f"{existing}\n{message}".strip()
        self._transcript.cursor_location = (self._transcript.document.line_count - 1, 0)

    def _replace_last_line(self, expected: str, replacement: str) -> None:
        assert self._transcript is not None
        lines = self._transcript.text.splitlines()
        if lines and lines[-1] == expected:
            lines[-1] = replacement
            self._transcript.text = "\n".join(lines)
            self._transcript.cursor_location = (self._transcript.document.line_count - 1, 0)
            return
        self._write_line(replacement)

    def write_line(self, message: str) -> None:
        self._write_line(message)

    def command_help(self) -> str:
        return self._router.help_text()

    def recent_chat_messages(self, limit: int = CHAT_HISTORY_LIMIT) -> list[ChatMessage]:
        if limit <= 0:
            return []
        return self._chat_history[-limit:]

    @property
    def tunnel(self) -> SshTunnel | None:
        return self._tunnel

    def retry_tunnel(self) -> None:
        if self._tunnel is not None:
            self._tunnel.stop()
            self._tunnel = None
        self._start_tunnel()

    def run_slurm_command(self, argv: list[str]) -> str:
        if self._tunnel is None:
            raise TunnelError("Tunnel is not connected.")
        return self._tunnel.run_slurm_command(argv)

    def run_exploration_command(self, argv: list[str]) -> str:
        if self._tunnel is None:
            raise TunnelError("Tunnel is not connected.")
        return self._tunnel.run_exploration_command(argv)

    def _remember_command(self, value: str) -> None:
        if not value:
            self._history_index = None
            self._history_pending_value = ""
            return

        self._command_history.append(value)
        if len(self._command_history) > COMMAND_HISTORY_LIMIT:
            self._command_history = self._command_history[-COMMAND_HISTORY_LIMIT:]
        self._history_index = None
        self._history_pending_value = ""

    def _remember_chat_message(self, role: str, content: str) -> None:
        normalized_role = role.strip().lower()
        normalized_content = content.strip()
        if not normalized_role or not normalized_content:
            return

        self._chat_history.append(ChatMessage(role=normalized_role, content=normalized_content))
        if len(self._chat_history) > CHAT_HISTORY_LIMIT:
            self._chat_history = self._chat_history[-CHAT_HISTORY_LIMIT:]

    def _show_previous_command(self) -> None:
        assert self._input is not None
        if self._history_index is None:
            self._history_pending_value = self._input.value
            self._history_index = len(self._command_history) - 1
        elif self._history_index > 0:
            self._history_index -= 1

        self._input.value = self._command_history[self._history_index]
        self._input.cursor_position = len(self._input.value)

    def _show_next_command(self) -> None:
        assert self._input is not None
        if self._history_index is None:
            return

        if self._history_index < len(self._command_history) - 1:
            self._history_index += 1
            self._input.value = self._command_history[self._history_index]
        else:
            self._history_index = None
            self._input.value = self._history_pending_value
            self._history_pending_value = ""

        self._input.cursor_position = len(self._input.value)

    def _focus_input(self) -> None:
        if self._input is not None:
            self.set_focus(self._input)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    app = SlurmGPTApp()
    app.run()
    return 0

## Command definitions and routing
def build_command_router() -> CommandRouter:
    router = CommandRouter()
    router.command("help", help_text="Show available commands", handler=_handle_help, aliases=("?",))
    router.command("quit", help_text="Exit the app", handler=_handle_quit, aliases=("exit",))

    tunnel_cmd = router.command("tunnel", help_text="SSH tunnel commands")
    tunnel_cmd.command("status", help_text="Show tunnel details", handler=_handle_tunnel_status)
    tunnel_cmd.command("retry", help_text="Retry the SSH tunnel", handler=_handle_tunnel_retry)

    allowed = ", ".join(sorted(ALLOWED_SLURM_COMMANDS))
    run_cmd = router.command("run", help_text=f"Execute an allowed SLURM command: {allowed}")
    run_cmd.command("squeue", help_text="Run squeue over SSH", handler=_handle_squeue)
    run_cmd.command(
        "sbatch",
        help_text="Upload a local project directory to a remote directory, then run its .sbatch entry script",
        handler=_handle_sbatch,
    )
    run_cmd.command("sacct", help_text="Run sacct over SSH", handler=_handle_sacct)
    run_cmd.command("sstat", help_text="Run sstat over SSH", handler=_handle_sstat)
    # api_get = router.command("get", help_text="use /slurm/ REST API GET command. See REST API docs for endpoint info", handler=_handle_api_get)


    return router


def _handle_help(context: CommandContext) -> None:
    context.app.write_line(context.app.command_help())


def _handle_quit(context: CommandContext) -> None:
    context.app.exit()


def _handle_tunnel_status(context: CommandContext) -> None:
    tunnel = context.app.tunnel
    if tunnel is None:
        context.app.write_line("Tunnel is not connected.")
        return
    context.app.write_line(
        f"Tunnel is active on {tunnel.info.local_host}:{tunnel.info.local_port} "
        f"for {tunnel.info.remote_host}:{tunnel.info.remote_port}."
    )

def _handle_tunnel_retry(context: CommandContext) -> None:
    context.app.retry_tunnel()

def _handle_squeue(context: CommandContext) -> None:
    _handle_run_command(context, "squeue")


def _handle_sbatch(context: CommandContext) -> None:
    _handle_run_command(context, "sbatch")


def _handle_sacct(context: CommandContext) -> None:
    _handle_run_command(context, "sacct")


def _handle_sstat(context: CommandContext) -> None:
    _handle_run_command(context, "sstat")


def _handle_run_command(context: CommandContext, executable: str) -> None:
    try:
        output = context.app.run_slurm_command([executable, *context.args])
    except TunnelError as exc:
        context.app.write_line(f"Failed to run `{executable}`: {exc}")
        return

    context.app.write_line(f"$ {executable}{_format_args(context.args)}")
    context.app.write_line(output)


def _format_args(args: list[str]) -> str:
    if not args:
        return ""
    return " " + " ".join(args)


if __name__ == "__main__":
    raise SystemExit(main())
