import os
import subprocess
from pathlib import Path
from typing import Any

from app.agents.guardrails import redact_secrets
from app.mcp.repo_server import _is_safe_repo_path

SANDBOX_IMAGE = os.getenv("SANDBOX_IMAGE", "python:3.11-slim")
SANDBOX_TIMEOUT_SECONDS = 60
SANDBOX_MEMORY = "256m"
SANDBOX_CPUS = "0.5"
SANDBOX_PIDS_LIMIT = "64"
DEFAULT_TEST_CMD = ["pytest", "-p", "no:cacheprovider", "-q"]
MAX_OUTPUT_CHARS = 4000


# Build a locked-down docker run command with no network and strict resource limits.
def build_docker_command(
    workdir: Path,
    test_cmd: list[str] | None = None,
    *,
    image: str = SANDBOX_IMAGE,
) -> list[str]:
    cmd = test_cmd if test_cmd else DEFAULT_TEST_CMD
    mount_src = str(workdir.resolve())
    return [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--memory",
        SANDBOX_MEMORY,
        "--cpus",
        SANDBOX_CPUS,
        "--pids-limit",
        SANDBOX_PIDS_LIMIT,
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--read-only",
        "--tmpfs",
        "/tmp:size=64m",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "HOME=/tmp",
        "-v",
        f"{mount_src}:/workspace:ro",
        "-w",
        "/workspace",
        image,
        *cmd,
    ]


# Write proposed file edits inside repo_dir while blocking traversal and sensitive paths.
def apply_file_edits(repo_dir: Path, edits: list[dict[str, str]]) -> list[str]:
    root = repo_dir.resolve()
    applied: list[str] = []

    for edit in edits:
        rel_path = edit.get("path", "").strip()
        if not _is_safe_repo_path(rel_path):
            raise ValueError(f"Blocked unsafe or sensitive edit path: {rel_path!r}")

        target = (root / rel_path).resolve()
        if root not in target.parents:
            raise ValueError(f"Edit path escapes sandbox workspace: {rel_path!r}")

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(edit.get("content", ""), encoding="utf-8")
        applied.append(rel_path)

    return applied


# Run tests inside a network-disabled Docker sandbox and return redacted output.
def run_in_sandbox(
    repo_dir: Path,
    test_cmd: list[str] | None = None,
    *,
    timeout: int = SANDBOX_TIMEOUT_SECONDS,
    image: str = SANDBOX_IMAGE,
) -> dict[str, Any]:
    docker_cmd = build_docker_command(repo_dir, test_cmd=test_cmd, image=image)
    try:
        proc = subprocess.run(
            docker_cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "passed": proc.returncode == 0,
            "exit_code": proc.returncode,
            "stdout": redact_secrets(proc.stdout[-MAX_OUTPUT_CHARS:]),
            "stderr": redact_secrets(proc.stderr[-MAX_OUTPUT_CHARS:]),
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return {
            "passed": False,
            "exit_code": -1,
            "stdout": redact_secrets(out[-MAX_OUTPUT_CHARS:]),
            "stderr": redact_secrets(f"Sandbox timed out after {timeout}s.\n{err}"[-MAX_OUTPUT_CHARS:]),
            "timed_out": True,
        }
    except FileNotFoundError:
        return {
            "passed": False,
            "exit_code": -1,
            "stdout": "",
            "stderr": "Docker CLI is not available in this environment.",
            "timed_out": False,
        }
