from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import parse_env


AGENT_ENV_FILE_NAME = ".agent.env"
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"


class AgentError(RuntimeError):
    """Raised when the agent scaffold cannot be initialized or run."""


@dataclass(frozen=True)
class AgentConfig:
    api_key: str | None
    model: str
    base_url: str | None = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)


def agent_env_path(root: Path) -> Path:
    return root / AGENT_ENV_FILE_NAME


def load_agent_config(root: Path) -> AgentConfig:
    path = agent_env_path(root)
    file_values = parse_env(path) if path.exists() else {}

    api_key = os.environ.get("OPENAI_API_KEY") or file_values.get("OPENAI_API_KEY")
    model = os.environ.get("OPENAI_MODEL") or file_values.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
    base_url = os.environ.get("OPENAI_BASE_URL") or file_values.get("OPENAI_BASE_URL")

    return AgentConfig(
        api_key=api_key,
        model=model,
        base_url=base_url,
    )


def build_openai_client(config: AgentConfig) -> Any:
    if not config.api_key:
        raise AgentError("Missing OPENAI_API_KEY. Configure it in `.agent.env` or the process environment.")

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise AgentError("The `openai` package is not installed. Add it to the environment before enabling the agent.") from exc

    client_kwargs: dict[str, str] = {"api_key": config.api_key}
    if config.base_url:
        client_kwargs["base_url"] = config.base_url

    return OpenAI(**client_kwargs)


def run_agent_prompt(app: object, prompt: str) -> None:
    tunnel = getattr(app, "tunnel", None)
    if tunnel is None:
        getattr(app, "write_line")(
            "Agent routing is ready, but the SSH tunnel is not connected. Use `/tunnel retry` first."
        )
        return

    root = Path(getattr(app, "root", Path.cwd()))
    config = load_agent_config(root)

    getattr(app, "write_line")("Agent scaffold ready.")
    getattr(app, "write_line")(f"Prompt: {prompt}")
    getattr(app, "write_line")(f"Tunnel endpoint: http://{tunnel.info.local_host}:{tunnel.info.local_port}")

    if not config.is_configured:
        getattr(app, "write_line")(
            f"Create `{agent_env_path(root)}` with `OPENAI_API_KEY=...` to enable provider-backed agent calls."
        )
        return

    try:
        build_openai_client(config)
    except AgentError as exc:
        getattr(app, "write_line")(f"Agent setup error: {exc}")
        return

    getattr(app, "write_line")(f"Loaded agent config for model `{config.model}`.")
    getattr(app, "write_line")("Provider client initialized. Request execution is still scaffold-only.")
