"""Resource-limited execution of agent-written Python.

Layer 1 (this module): every run gets its own session and process group, so a timeout
kills the whole tree, including grandchildren and background processes. POSIX rlimits
cap CPU time, address space, file size and open files, and stdout and stderr are written
to temporary files and read back with a byte cap, so an output flood cannot exhaust memory.

This is not a security boundary on its own. See SECURITY.md for the layers that sit above it.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

try:  # POSIX only
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None


@dataclass(frozen=True)
class Limits:
    wall_seconds: float = 5.0
    cpu_seconds: int = 5
    memory_bytes: int = 512 * 1024 * 1024
    file_bytes: int = 1024 * 1024  # largest single file the agent may write, incl. stdout
    max_open_files: int = 64
    output_bytes: int = 4096  # bytes of stdout / stderr returned to the agent


@dataclass(frozen=True)
class RunOutcome:
    stdout: str
    stderr: str
    returncode: int | None
    timed_out: bool


def _preexec(limits: Limits):
    def apply() -> None:
        if resource is None:
            return
        for kind, value in (
            (resource.RLIMIT_CPU, (limits.cpu_seconds, limits.cpu_seconds + 1)),
            (resource.RLIMIT_AS, (limits.memory_bytes, limits.memory_bytes)),
            (resource.RLIMIT_FSIZE, (limits.file_bytes, limits.file_bytes)),
            (resource.RLIMIT_NOFILE, (limits.max_open_files, limits.max_open_files)),
            (resource.RLIMIT_CORE, (0, 0)),
        ):
            resource.setrlimit(kind, value)

    return apply


def _kill_group(pid: int) -> None:
    try:
        os.killpg(pid, 9)
    except (ProcessLookupError, PermissionError):
        pass


def _read_capped(path: Path, cap: int) -> str:
    with path.open("rb") as fh:
        data = fh.read(cap + 1)
    text = data[:cap].decode("utf-8", errors="replace")
    if len(data) > cap:
        text += f"\n...[output truncated at {cap} bytes]"
    return text


def run_process(
    argv: list[str],
    *,
    cwd: Path,
    limits: Limits,
    env: dict[str, str] | None = None,
) -> RunOutcome:
    """Run argv in its own session with the given limits. The whole process group is killed on exit."""
    env = env or {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"}
    with tempfile.TemporaryDirectory(prefix="run_") as tmp:
        out_path, err_path = Path(tmp) / "stdout", Path(tmp) / "stderr"
        with out_path.open("wb") as out_f, err_path.open("wb") as err_f:
            proc = subprocess.Popen(
                argv,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=out_f,
                stderr=err_f,
                env=env,
                start_new_session=True,
                preexec_fn=_preexec(limits) if os.name == "posix" else None,
            )
            timed_out = False
            try:
                returncode: int | None = proc.wait(timeout=limits.wall_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_group(proc.pid)
                proc.wait()
                returncode = None
            finally:
                # Also reap anything the script left running in its process group.
                _kill_group(proc.pid)
        return RunOutcome(
            stdout=_read_capped(out_path, limits.output_bytes),
            stderr=_read_capped(err_path, limits.output_bytes),
            returncode=returncode,
            timed_out=timed_out,
        )


def run_python_file(script: Path, *, cwd: Path, limits: Limits) -> RunOutcome:
    """Run a script with the isolated interpreter flags (-I ignores env vars and cwd on sys.path)."""
    return run_process([sys.executable, "-I", str(script)], cwd=cwd, limits=limits)
