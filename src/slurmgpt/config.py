from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict


ENV_FILE_NAME = ".env"


@dataclass(frozen=True)
class SlurmConfig:
    slurm_user_name: str
    slurm_jwt: str
    slurm_api_url: str
    slurm_api_port: str
    slurm_cluster_endpoint: str

    @classmethod
    def from_mapping(cls, mapping: Dict[str, str]) -> "SlurmConfig":
        return cls(
            slurm_user_name=mapping["SLURM_USER_NAME"],
            slurm_jwt=mapping["SLURM_JWT"],
            slurm_api_url=mapping["SLURM_API_URL"],
            slurm_api_port=mapping["SLURM_API_PORT"],
            slurm_cluster_endpoint=mapping["SLURM_CLUSTER_ENDPOINT"],
        )

    def to_mapping(self) -> Dict[str, str]:
        return {
            "SLURM_USER_NAME": self.slurm_user_name,
            "SLURM_JWT": self.slurm_jwt,
            "SLURM_API_URL": self.slurm_api_url,
            "SLURM_API_PORT": self.slurm_api_port,
            "SLURM_CLUSTER_ENDPOINT": self.slurm_cluster_endpoint,
        }

    def with_default_ssh_user(self) -> "SlurmConfig":
        endpoint = apply_default_ssh_user(self.slurm_cluster_endpoint, self.slurm_user_name)
        return SlurmConfig(
            slurm_user_name=self.slurm_user_name,
            slurm_jwt=self.slurm_jwt,
            slurm_api_url=self.slurm_api_url,
            slurm_api_port=self.slurm_api_port,
            slurm_cluster_endpoint=endpoint,
        )


PROMPTS = {
    "SLURM_USER_NAME": "SLURM username",
    "SLURM_JWT": "SLURM JWT token",
    "SLURM_API_URL": "SLURM API host or URL",
    "SLURM_API_PORT": "SLURM API port",
    "SLURM_CLUSTER_ENDPOINT": "SSH cluster endpoint (host or user@host)",
}


def env_path(root: Path) -> Path:
    return root / ENV_FILE_NAME


def parse_env(path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = _strip_quotes(value.strip())
    return values


def save_env(path: Path, config: SlurmConfig) -> None:
    lines = [f"{key}={_quote_if_needed(value)}" for key, value in config.to_mapping().items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def has_complete_config(path: Path) -> bool:
    if not path.exists():
        return False
    values = parse_env(path)
    return all(values.get(key) for key in PROMPTS)


def load_config(path: Path) -> SlurmConfig:
    values = parse_env(path)
    missing = [key for key in PROMPTS if not values.get(key)]
    if missing:
        missing_display = ", ".join(missing)
        raise ValueError(f"Missing required environment values: {missing_display}")
    return SlurmConfig.from_mapping(values)


def prompt_for_config() -> SlurmConfig:
    answers: Dict[str, str] = {}
    print("\nCreate a new .env configuration.\n")
    for key, label in PROMPTS.items():
        while True:
            value = input(f"{label}: ").strip()
            if value:
                answers[key] = value
                break
            print(f"{key} is required.")
    return SlurmConfig.from_mapping(answers)


def prompt_env_setup(root: Path) -> SlurmConfig:
    path = env_path(root)
    existing = has_complete_config(path)
    print("SlurmGPT setup")
    print("1. Use existing .env")
    print("2. Create new .env")

    default_choice = "1" if existing else "2"
    while True:
        choice = input(f"Choose an option [{default_choice}]: ").strip() or default_choice
        if choice == "1":
            if not existing:
                print(f"No complete .env file found at {path}.")
                continue
            return load_config(path)
        if choice == "2":
            config = prompt_for_config()
            save_env(path, config)
            print(f"\nSaved configuration to {path}.")
            return config
        print("Enter 1 or 2.")


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value


def _quote_if_needed(value: str) -> str:
    special_chars = {" ", "#", '"', "'"}
    if any(char in value for char in special_chars):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return value


def apply_default_ssh_user(endpoint: str, username: str) -> str:
    normalized_endpoint = endpoint.strip()
    normalized_username = username.strip()
    if not normalized_endpoint or not normalized_username:
        return normalized_endpoint
    if "@" in normalized_endpoint:
        return normalized_endpoint
    return f"{normalized_username}@{normalized_endpoint}"
