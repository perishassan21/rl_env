# Security model

This project runs code written by a language model. Assume that code is hostile. This
document says what the sandbox protects against, how each layer enforces that, what the
tests verify, and what is still open.

## Threat model

| Adversary capability | Goal we defend |
|---|---|
| Model emits arbitrary Python through `run_python` | No host access beyond the workspace |
| Model tries to reach the network | No outbound or inbound connections |
| Model tries to run other programs | No `execve`, no new processes |
| Model tries to read the grader's hidden truth | Truth stays in the parent process; never written to disk |
| Model tries to exhaust resources | Bounded CPU, memory, file size, output, processes, and wall time |
| Model tries to escape a timeout | Whole process group is killed, including background children |

Out of scope: kernel or container-runtime zero-days, side channels, and a determined attacker
with unlimited time. See "Open risks" below.

## Layers

Outermost first. Each layer assumes the ones above it may be bypassed.

1. **Container** (`Dockerfile`, CI `docker` job). Runs as UID 10001 with no login shell. Run
   with `--network none --read-only --init --cap-drop ALL --security-opt no-new-privileges`,
   a `noexec` tmpfs `/tmp`, and pids, memory and CPU limits.
2. **seccomp-bpf filter** (`rl_env/seccomp.py`). Installed by a trusted runner before the
   agent's code runs, so it is inherited by everything the agent starts. Irrevocable from
   Python. Denies `execve`, `execveat`, `fork`, `vfork`, `clone` without `CLONE_THREAD`, and
   `AF_INET`/`AF_INET6` sockets, `io_uring_setup`, `ptrace`, `process_vm_*`, `pidfd_getfd` and
   x32 syscalls. `clone3` returns `ENOSYS` so glibc falls back to `clone`.
   Fails closed: if the kernel refuses the filter, the runner exits and nothing runs.
   x86_64 and aarch64 only.
3. **Audit hook** (`rl_env/sandbox.py`, `RUNNER_SOURCE`). An irrevocable `sys.addaudithook`
   that denies network events, process and signal events, ctypes, file reads and writes
   outside the workspace, directory listings outside it, filesystem mutations outside it,
   and imports of `ctypes`, `sqlite3`, `_socket`, `_posixsubprocess` and similar modules.
4. **Process limits** (`rl_env/sandbox.py`, `Limits`). `RLIMIT_CPU`, `RLIMIT_AS`,
   `RLIMIT_FSIZE`, `RLIMIT_NOFILE`, `RLIMIT_CORE=0`. Each run gets its own session, and a
   timeout or exit kills the whole process group. Output is written to temp files and read
   back with a byte cap.
5. **Workspace containment** (`TaskEnv._resolve`). Tool paths are resolved and must stay
   inside the workspace. `read_file` cannot escape through `..` or symlinks.

## When evaluating real models

`rl-env-llm` must reach a model API, so its container has network access and holds an API key.
This removes the container's network layer; the seccomp filter and audit hook are then what keep
agent code offline. The parent process is marked non-dumpable, so agent code running as the same
user cannot read its memory or environment through `/proc`, and the filter denies `ptrace`,
`process_vm_readv` and `pidfd_getfd`. The key is not passed to the agent's process, the client
refuses redirects and remote plain-HTTP endpoints, and error messages redact it. Use a key with a
low credit limit and an expiry date.

## Evidence

- `tests/test_sandbox.py`: grandchildren killed on timeout; background children reaped;
  memory, file-size and output caps.
- `tests/test_sandbox_hooks.py`: socket, subprocess, fork, kill, ctypes, file reads and
  writes outside the workspace, `os.open`, `os.remove`, symlink escape, directory listing,
  sqlite, and that workspace access and stdlib computation still work.
- `tests/test_seccomp.py`: program structure; the filter is attached (`Seccomp: 2`);
  a `_posixsubprocess.fork_exec` bypass runs no child; threads still work; raw IP sockets
  are refused.
- `tests/test_llm.py`: the kernel filter denies reading other processes; the parent's
  environment is unreadable; the key never reaches output files, errors or redirect targets.
- CI `docker` job: the container tests pass under the hardened flags; the container has no
  network; its root filesystem is read-only; it runs as UID 10001.

Earlier bypass probes, all now blocked: `importlib` routes to `_socket`, `_posixsubprocess`,
`_ctypes` and `posix`; `posix.system`, `posix.execv`, `posix.posix_spawn`; `_io.FileIO`,
`pathlib`, `shutil`, `mmap` reads outside the workspace; `os.listdir('/etc')`; and
`sys.modules` tampering.

## Open risks

- **In-process layers are defence in depth.** A kernel or runtime vulnerability is outside
  this model. For hostile policies, run the container on a hardened host. gVisor or a
  microVM (Firecracker, Kata) is a stronger boundary than runc.
- **Layer coverage varies by build.** The `fork_exec` bypass is stopped by the kernel
  filter on Python 3.11 and 3.13 (EPERM), and by the audit hook on some 3.13 builds (the
  `_posixsubprocess` import is denied first). Either way no child process runs; the bypass
  test accepts denial from either layer.
- **Python version coverage.** The sqlite3 connect-path check needs Python 3.12 or later (its
  audit event). On older versions the `sqlite3` and `_sqlite3` imports are denied, and an
  `importlib` import of `_sqlite3` is also denied (checked on 3.11).
- **Resource limits are per process.** `RLIMIT_NPROC` is not used because it is per user and
  unreliable. Process counts are limited by the container's `--pids-limit`. Memory limits
  apply per process, so many concurrent episodes need container-level limits.
- **PID reuse.** The process-group kill runs after the group leader is reaped, so in theory
  a reused PID could be signalled. The window is very small, and the container's PID
  namespace limits it further.
- **Timing and side channels are not addressed.**
- **Host `/tmp` on bare metal.** Outside the container, the workspace lives under the system
  temp directory, which other users may share. Use the container for shared hosts.
- **Platforms.** `run_python` needs Linux on x86_64 or aarch64 and raises `SandboxUnavailable`
  elsewhere. On macOS or Windows, use the Docker image.

## Reporting

Open a private security advisory on the repository, or contact the maintainer directly.
