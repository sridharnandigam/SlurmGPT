from __future__ import annotations

import shlex
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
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

        if executable == "sbatch":
            if len(argv) != 3:
                raise TunnelError("sbatch requires a local batch script path and a remote directory.")
            return self.run_sbatch(argv[1], argv[2])

        remote_command = shlex.join([executable, *argv[1:]])
        result = self._run_ssh_command(remote_command)

        stdout = result.stdout.strip()
        stderr = result.stderr.strip()
        if result.returncode != 0:
            raise TunnelError(stderr or f"{executable} exited with status {result.returncode}.")

        return stdout or "(no output)"

    def scp_file_transfer(self, local_path: str, remote_path: str) -> None:
        source = Path(local_path).expanduser()
        if not source.is_file():
            raise TunnelError(f"Local file does not exist: {source}")

        scp_path = shutil.which("scp")
        if not scp_path:
            raise TunnelError("scp is not installed or not on PATH.")

        result = subprocess.run(
            [
                scp_path,
                "-o",
                "ServerAliveInterval=60",
                str(source),
                f"{self.info.cluster_endpoint}:{remote_path}",
            ],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            stderr = result.stderr.strip()
            raise TunnelError(stderr or f"scp exited with status {result.returncode}.")

    def run_sbatch(self, local_batch_script: str, remote_directory: str) -> str:
        source = Path(local_batch_script).expanduser()
        if not source.is_file():
            raise TunnelError(f"Local batch script does not exist: {source}")
        if not remote_directory.strip():
            raise TunnelError("Remote directory is required for sbatch.")

        normalized_remote_directory = self._resolve_remote_directory(remote_directory)
        remote_batch_file = f"{normalized_remote_directory}/{source.name}"
        if not self._remote_directory_exists(normalized_remote_directory):
            mkdir_result = self._run_ssh_command(f"mkdir -p {shlex.quote(normalized_remote_directory)}")
            if mkdir_result.returncode != 0:
                stderr = mkdir_result.stderr.strip()
                raise TunnelError(stderr or f"Failed to create remote batch directory `{normalized_remote_directory}`.")

        self.scp_file_transfer(str(source), remote_batch_file)
        stat_result = self._run_ssh_command(f"ls -l {shlex.quote(remote_batch_file)}")
        if stat_result.returncode != 0:
            stderr = stat_result.stderr.strip()
            raise TunnelError(
                stderr
                or f"Batch script upload could not be verified at `{remote_batch_file}` after scp transfer."
            )

        result = self._run_ssh_command(f"sbatch {shlex.quote(remote_batch_file)}")

        stdout = result.stdout.strip()
        stderr = result.stderr.strip()
        if result.returncode != 0:
            verification = stat_result.stdout.strip()
            details = stderr or f"sbatch exited with status {result.returncode}."
            if verification:
                details = f"{details} Remote file check: {verification}"
            raise TunnelError(details)

        return stdout or "(no output)"

    def _run_ssh_command(self, remote_command: str) -> subprocess.CompletedProcess[str]:
        ssh_path = shutil.which("ssh")
        if not ssh_path:
            raise TunnelError("ssh is not installed or not on PATH.")

        return subprocess.run(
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

    def _resolve_remote_directory(self, remote_directory: str) -> str:
        normalized = remote_directory.strip()
        if not normalized:
            raise TunnelError("Remote directory is required for sbatch.")

        if normalized == "~":
            return self._remote_home_directory()
        if normalized.startswith("~/"):
            return f"{self._remote_home_directory()}/{normalized[2:]}"
        return normalized.rstrip("/")

    def _remote_home_directory(self) -> str:
        result = self._run_ssh_command("printf %s \"$HOME\"")
        stdout = result.stdout.strip()
        stderr = result.stderr.strip()
        if result.returncode != 0 or not stdout:
            raise TunnelError(stderr or "Failed to resolve the remote home directory.")
        return stdout

    def _remote_directory_exists(self, remote_directory: str) -> bool:
        result = self._run_ssh_command(f"test -d {shlex.quote(remote_directory)}")
        if result.returncode == 0:
            return True
        if result.returncode == 1:
            return False

        stderr = result.stderr.strip()
        raise TunnelError(stderr or f"Failed to check remote directory `{remote_directory}`.")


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
