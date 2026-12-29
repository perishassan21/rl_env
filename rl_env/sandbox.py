"""Resource-limited execution of agent-written Python.

Layer 1 (this module): every run gets its own session and process group, so a timeout
kills the whole tree, including grandchildren and background processes. POSIX rlimits
cap CPU time, address space, file size and open files, and stdout and stderr are written
to temporary files and read back with a byte cap, so an output flood cannot exhaust memory.

This is not a security boundary on its own. See SECURITY.md for the layers that sit above it.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .seccomp import Arch, build_program, detect_arch, install_snippet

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


# ---------------------------------------------------------------------------
# Layer 2: an irrevocable audit hook installed before the agent's code runs.
#
# Python audit hooks cannot be removed. The runner below installs one, then executes
# the agent's code. The hook refuses network sockets, subprocess and fork, ctypes/FFI,
# process signalling, and file access outside the workspace (reads and writes), and it
# blocks importing the C modules those features need. This closes the easy routes. It
# does not replace a container: see SECURITY.md.
# ---------------------------------------------------------------------------

RUNNER_SOURCE = '''\
"""Sandbox bootstrap: installs an audit hook, then runs the agent's code file."""
import json
import os
import sys


def _fail(msg):
    sys.stderr.write("sandbox: " + msg + " (refusing to run)\\n")
    os._exit(111)


%(seccomp)s
_install_seccomp(%(seccomp_program)r)

_code_path = sys.argv[1]
_cfg = json.loads(sys.argv[2])
_READ = tuple(os.path.realpath(p) for p in _cfg["read"])
_WRITE = tuple(os.path.realpath(p) for p in _cfg["write"])

_DENY_EVENTS = frozenset(%(deny_events)r)
_DENY_IMPORTS = frozenset(%(deny_imports)r)
_FS_MUTATORS = frozenset(%(fs_mutators)r)
_WRITE_BITS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND


def _inside(path, roots):
    return any(path == r or path.startswith(r.rstrip(os.sep) + os.sep) for r in roots)


def _real(p):
    return os.path.realpath(os.fsdecode(p))


def _hook(event, args):
    if event in _DENY_EVENTS:
        raise PermissionError("sandbox: %%s is not allowed" %% event)
    if event == "import":
        name = args[0] or ""
        if name.split(".")[0] in _DENY_IMPORTS:
            raise ImportError("sandbox: module %%r is not allowed" %% name)
        return
    if event == "open":
        target, mode, flags = args[0], args[1], args[2] if len(args) > 2 else 0
        if target is None or isinstance(target, int):
            return  # already-open file descriptor
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and bool(flags & _WRITE_BITS)
        )
        roots = _WRITE if writing else _READ + _WRITE
        real = _real(target)
        if not _inside(real, roots):
            kind = "write" if writing else "read"
            raise PermissionError("sandbox: %%s outside the workspace: %%s" %% (kind, real))
        return
    if event == "sqlite3.connect":
        target = args[0] if args else ""
        if isinstance(target, str) and target not in ("", ":memory:"):
            if target.startswith("file:"):
                raise PermissionError("sandbox: sqlite3 URI connections are not allowed")
            real = _real(target)
            if not _inside(real, _READ + _WRITE):
                raise PermissionError("sandbox: sqlite3 database outside the workspace: %%s" %% real)
        return
    if event in ("os.listdir", "os.scandir"):
        if args and args[0] is not None and not isinstance(args[0], int):
            real = _real(args[0])
            if not _inside(real, _READ + _WRITE):
                raise PermissionError("sandbox: %%s outside the workspace: %%s" %% (event, real))
        return
    if event in _FS_MUTATORS:
        for a in args[:2]:
            if isinstance(a, (str, bytes)) or hasattr(a, "__fspath__"):
                real = _real(a)
                if not _inside(real, _WRITE):
                    raise PermissionError("sandbox: %%s outside the workspace: %%s" %% (event, real))


for _m in [m for m in sys.modules if m.split(".")[0] in _DENY_IMPORTS]:
    del sys.modules[_m]  # ctypes was needed by the trusted seccomp install; drop it now
sys.addaudithook(_hook)

with open(_code_path, encoding="utf-8") as _fh:
    _source = _fh.read()
_globals = {"__name__": "__main__", "__builtins__": __builtins__}
exec(compile(_source, "<agent>", "exec"), _globals)
'''

DENY_EVENTS = (
    "socket.__new__",
    "socket.connect",
    "socket.bind",
    "socket.sendto",
    "socket.getaddrinfo",
    "subprocess.Popen",
    "os.system",
    "os.exec",
    "os.fork",
    "os.forkpty",
    "os.posix_spawn",
    "os.spawn",
    "os.kill",
    "os.killpg",
    "os.setsid",
    "os.setuid",
    "os.setgid",
    "os.chroot",
    "pty.spawn",
    "ctypes.dlopen",
    "ctypes.dlsym",
    "ctypes.call_function",
    "ctypes.addressof",
    "ctypes.string_at",
    "ctypes.memmove",
)
DENY_IMPORTS = (
    "ctypes",
    "sqlite3",
    "_sqlite3",
    "_socket",
    "_posixsubprocess",
    "_ctypes",
    "_multiprocessing",
    "pty",
    "_testcapi",
    "_posixshmem",
)
FS_MUTATORS = (
    "os.remove",
    "os.rmdir",
    "os.mkdir",
    "os.rename",
    "os.replace",
    "os.chmod",
    "os.chown",
    "os.link",
    "os.symlink",
    "os.truncate",
    "os.utime",
)


class SandboxUnavailable(RuntimeError):
    """Raised when the platform cannot enforce the seccomp layer (fail closed)."""


def runner_source(arch: Arch) -> str:
    return RUNNER_SOURCE % {
        "deny_events": DENY_EVENTS,
        "deny_imports": DENY_IMPORTS,
        "fs_mutators": FS_MUTATORS,
        "seccomp": install_snippet(build_program(arch)).replace("%", "%%"),
        "seccomp_program": build_program(arch),
    }


def _sandbox_roots(workspace: Path, scratch: Path) -> dict[str, list[str]]:
    prefixes = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix}
    read = [str(workspace), str(scratch), "/proc/self", "/dev/null", "/dev/urandom"]
    read += [p for p in prefixes if p]
    return {"read": read, "write": [str(workspace)]}


def run_sandboxed(code: str, *, workspace: Path, scratch: Path, limits: Limits, name: str) -> RunOutcome:
    """Write the agent's code and the runner into scratch/ (outside the workspace), then run it."""
    import json

    arch = detect_arch(platform.machine())
    if arch is None or not sys.platform.startswith("linux"):
        raise SandboxUnavailable(
            f"run_python needs Linux on x86_64 or aarch64 (got {sys.platform}/{platform.machine()}); "
            "use the Docker image instead"
        )
    scratch.mkdir(parents=True, exist_ok=True)
    runner = scratch / f"_runner_{arch.name}.py"
    if not runner.exists():
        runner.write_text(runner_source(arch), encoding="utf-8")
    code_path = scratch / name
    code_path.write_text(code, encoding="utf-8")
    argv = [
        sys.executable,
        "-I",
        str(runner),
        str(code_path),
        json.dumps(_sandbox_roots(workspace, scratch)),
    ]
    return run_process(argv, cwd=workspace, limits=limits)
