from __future__ import annotations

from pathlib import Path

from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.widgets import Footer, Header, Input, TextArea

from .config import PROMPTS, SlurmConfig, env_path, has_complete_config, load_config, save_env
from .tunnel import SshTunnel, TunnelError


FIELD_ORDER = [
    "SLURM_USER_NAME",
    "SLURM_JWT",
    "SLURM_API_URL",
    "SLURM_API_PORT",
    "SLURM_CLUSTER_ENDPOINT",
]


HELP_TEXT = """Commands:
  status  Show tunnel details
  help    Show available commands
  retry   Retry the SSH tunnel after a failure
  quit    Exit the app"""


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

    def on_input_submitted(self, event: Input.Submitted) -> None:
        raw_value = event.value.strip()
        event.input.value = ""
        self._echo_input(raw_value)

        if self._mode == "setup":
            self._handle_setup_input(raw_value)
            self.call_after_refresh(self._focus_input)
            return

        self._handle_command(raw_value)
        self.call_after_refresh(self._focus_input)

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

    def _start_tunnel(self) -> None:
        assert self._config is not None
        self._mode = "session"
        assert self._input is not None
        self._input.placeholder = "status, help, retry, quit"
        self._write_line("Establishing SSH tunnel...")

        try:
            self._tunnel = SshTunnel.start(self._config)
        except TunnelError as exc:
            self._write_line(f"Failed to establish SSH tunnel: {exc}")
            self._write_line("Use `retry` to try again or `quit` to exit.")
            return

        self._write_line(
            "Tunnel ready at "
            f"http://{self._tunnel.info.local_host}:{self._tunnel.info.local_port} "
            f"to {self._tunnel.info.remote_host}:{self._tunnel.info.remote_port} "
            f"via {self._tunnel.info.cluster_endpoint}."
        )
        self._write_line("")
        self._write_line(HELP_TEXT)

    def _handle_command(self, value: str) -> None:
        command = value.lower()
        if not command:
            return
        if command in {"quit", "exit"}:
            self.exit()
            return
        if command in {"help", "?"}:
            self._write_line(HELP_TEXT)
            return
        if command == "status":
            if self._tunnel is None:
                self._write_line("Tunnel is not connected.")
                return
            self._write_line(
                f"Tunnel is active on {self._tunnel.info.local_host}:{self._tunnel.info.local_port} "
                f"for {self._tunnel.info.remote_host}:{self._tunnel.info.remote_port}."
            )
            return
        if command == "retry":
            if self._tunnel is not None:
                self._tunnel.stop()
                self._tunnel = None
            self._start_tunnel()
            return
        self._write_line("Unknown command. Type `help` for available commands.")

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

    def _focus_input(self) -> None:
        if self._input is not None:
            self.set_focus(self._input)


def main() -> int:
    app = SlurmGPTApp()
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
