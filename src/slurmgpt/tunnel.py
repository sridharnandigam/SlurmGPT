from __future__ import annotations

import shlex
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass
from urllib.parse import urlparse

from .config import SlurmConfig, apply_default_ssh_user


ALLOWED_SLURM_COMMANDS = frozenset({"squeue", "sbatch", "sacct", "sstat"})


@dataclass(frozen=True)
class TunnelInfo:
    local_host: str
    local_port: int
    remote_host: str
    remote_port: int
    cluster_endpoint: str


class TunnelError(RuntimeError):
    """Raised when the SSH tunnel cannot be established."""


class SshTunnel:
    def __init__(self, info: TunnelInfo, process: subprocess.Popen[str]) -> None:
        self.info = info
        self._process = process

    @classmethod
    def start(cls, config: SlurmConfig) -> "SshTunnel":
        ssh_path = shutil.which("ssh")
        if not ssh_path:
            raise TunnelError("ssh is not installed or not on PATH.")

        remote_host = _normalize_api_host(config.slurm_api_url)
        remote_port = int(config.slurm_api_port)
        local_port = _find_open_port()
        cluster_endpoint = apply_default_ssh_user(
            config.slurm_cluster_endpoint,
            config.slurm_user_name,
        )

        command = [
            ssh_path,
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=60",
            "-N",
            "-L",
            f"{local_port}:{remote_host}:{remote_port}",
            cluster_endpoint,
        ]
        process = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )

        info = TunnelInfo(
            local_host="127.0.0.1",
            local_port=local_port,
            remote_host=remote_host,
            remote_port=remote_port,
            cluster_endpoint=cluster_endpoint,
        )

        deadline = time.time() + 5
        while time.time() < deadline:
            if process.poll() is not None:
                stderr = (process.stderr.read() or "").strip() if process.stderr else ""
                message = stderr or "ssh terminated before the tunnel came up."
                raise TunnelError(message)
            if _port_is_open(info.local_host, info.local_port):
                return cls(info, process)
            time.sleep(0.1)

        process.terminate()
        raise TunnelError("Timed out waiting for the SSH tunnel to become ready.")

    def stop(self) -> None:
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=3)

    def run_slurm_command(self, argv: list[str]) -> str:
        if not argv:
            raise TunnelError("No SLURM command provided.")

        executable = argv[0].strip().lower()
        if executable not in ALLOWED_SLURM_COMMANDS:
            allowed = ", ".join(sorted(ALLOWED_SLURM_COMMANDS))
            raise TunnelError(f"Unsupported SLURM command: {argv[0]}. Allowed commands: {allowed}.")

        ssh_path = shutil.which("ssh")
        if not ssh_path:
            raise TunnelError("ssh is not installed or not on PATH.")

        remote_command = shlex.join([executable, *argv[1:]])
        result = subprocess.run(
            [
                ssh_path,
                "-o",
                "ServerAliveInterval=60",
                self.info.cluster_endpoint,
                remote_command,
            ],
            capture_output=True,
            text=True,
        )

        stdout = result.stdout.strip()
        stderr = result.stderr.strip()
        if result.returncode != 0:
            raise TunnelError(stderr or f"{executable} exited with status {result.returncode}.")

        return stdout or "(no output)"


def _normalize_api_host(value: str) -> str:
    parsed = urlparse(value if "://" in value else f"http://{value}")
    if not parsed.hostname:
        raise TunnelError(f"Invalid SLURM_API_URL: {value}")
    return parsed.hostname


def _find_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _port_is_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex((host, port)) == 0
