"""Seccomp-bpf filter for the agent's Python process (Linux x86_64 and aarch64).

Once installed, the filter is inherited by every child and cannot be removed by
Python code. It denies:
  * execve, execveat          : no running other programs
  * fork, vfork               : no new processes (x86_64 only; arm64 has only clone)
  * clone without CLONE_THREAD: no new processes (threads still allowed)
  * clone3                    : answered with ENOSYS so glibc falls back to clone
  * socket(AF_INET | AF_INET6): no IP networking (AF_UNIX stays available)
  * io_uring_setup            : io_uring can open sockets without calling socket()
  * ptrace, process_vm_*, pidfd_getfd: no reading or controlling other processes, such as
    the parent that holds the grader's truth and the model API key
  * x32 syscalls (x86_64)     : they alias the denied calls under different numbers

Denied calls return EPERM, so Python code sees a normal OSError.

Why this exists: Python audit hooks can be bypassed by reaching C modules through
importlib (for example _posixsubprocess.fork_exec). The kernel filter does not depend
on what Python code does.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

# seccomp_data offsets
_OFF_NR = 0
_OFF_ARCH = 4
_OFF_ARG0 = 16

# BPF opcodes
_LD_W_ABS = 0x20  # BPF_LD | BPF_W | BPF_ABS
_JEQ_K = 0x15  # BPF_JMP | BPF_JEQ | BPF_K
_JGE_K = 0x35  # BPF_JMP | BPF_JGE | BPF_K
_JSET_K = 0x45  # BPF_JMP | BPF_JSET | BPF_K
_RET_K = 0x06  # BPF_RET | BPF_K

SECCOMP_RET_KILL_PROCESS = 0x80000000
SECCOMP_RET_ALLOW = 0x7FFF0000
SECCOMP_RET_ERRNO = 0x00050000
EPERM = 1
ENOSYS = 38

CLONE_THREAD = 0x00010000
X32_SYSCALL_BIT = 0x40000000
AF_INET = 2
AF_INET6 = 10


@dataclass(frozen=True)
class Arch:
    name: str
    audit_arch: int
    nr: dict[str, int]


X86_64 = Arch(
    name="x86_64",
    audit_arch=0xC000003E,
    nr={
        "socket": 41,
        "clone": 56,
        "fork": 57,
        "vfork": 58,
        "execve": 59,
        "execveat": 322,
        "ptrace": 101,
        "process_vm_readv": 310,
        "process_vm_writev": 311,
        "io_uring_setup": 425,
        "pidfd_getfd": 438,
        "clone3": 435,
    },
)

AARCH64 = Arch(
    name="aarch64",
    audit_arch=0xC00000B7,
    nr={
        "socket": 198,
        "clone": 220,
        "execve": 221,
        "execveat": 281,
        "ptrace": 117,
        "process_vm_readv": 270,
        "process_vm_writev": 271,
        "io_uring_setup": 425,
        "pidfd_getfd": 438,
        "clone3": 435,
    },
)

ARCHES = {"x86_64": X86_64, "aarch64": AARCH64}


def detect_arch(machine: str) -> Arch | None:
    return ARCHES.get(machine)


def _stmt(code: int, k: int) -> tuple[int, int, int, int]:
    return (code, 0, 0, k)


def build_program(arch: Arch) -> bytes:
    """Assemble the filter as a sock_filter array (8 bytes per instruction)."""
    # Each entry: (opcode, k, jt_label, jf_label). Labels are resolved to relative offsets.
    prog: list[tuple[int, int, str | None, str | None]] = []
    labels: dict[str, int] = {}

    def emit(code: int, k: int = 0, jt: str | None = None, jf: str | None = None) -> None:
        prog.append((code, k, jt, jf))

    def label(name: str) -> None:
        labels[name] = len(prog)

    # Arch check: kill the process if it isn't the architecture we built the filter for.
    emit(_LD_W_ABS, _OFF_ARCH)
    emit(_JEQ_K, arch.audit_arch, "arch_ok", "kill")
    label("kill")
    emit(_RET_K, SECCOMP_RET_KILL_PROCESS)
    label("arch_ok")
    emit(_LD_W_ABS, _OFF_NR)

    if arch.name == "x86_64":
        emit(_JGE_K, X32_SYSCALL_BIT, "deny", None)
    always_deny = [nr for name, nr in arch.nr.items() if name not in ("socket", "clone", "clone3")]
    for nr in always_deny:
        emit(_JEQ_K, nr, "deny", None)
    emit(_JEQ_K, arch.nr["clone3"], "clone3", None)
    emit(_JEQ_K, arch.nr["clone"], "clone", None)
    emit(_JEQ_K, arch.nr["socket"], "socket", None)
    label("allow")
    emit(_RET_K, SECCOMP_RET_ALLOW)

    label("clone3")
    emit(_RET_K, SECCOMP_RET_ERRNO | ENOSYS)

    label("clone")
    emit(_LD_W_ABS, _OFF_ARG0)
    emit(_JSET_K, CLONE_THREAD, "allow_thread", None)
    emit(_RET_K, SECCOMP_RET_ERRNO | EPERM)
    label("allow_thread")  # BPF jumps are forward only, so the clone path needs its own ALLOW
    emit(_RET_K, SECCOMP_RET_ALLOW)

    label("socket")
    emit(_LD_W_ABS, _OFF_ARG0)
    emit(_JEQ_K, AF_INET, "deny", None)
    emit(_JEQ_K, AF_INET6, "deny", None)
    emit(_RET_K, SECCOMP_RET_ALLOW)

    label("deny")
    emit(_RET_K, SECCOMP_RET_ERRNO | EPERM)

    out = bytearray()
    for i, (code, k, jt, jf) in enumerate(prog):
        jt_off = labels[jt] - (i + 1) if jt is not None else 0
        jf_off = labels[jf] - (i + 1) if jf is not None else 0
        if jt_off < 0 or jf_off < 0 or jt_off > 255 or jf_off > 255:
            raise ValueError("seccomp jump out of range")
        out += struct.pack("<HBBI", code, jt_off, jf_off, k)
    return bytes(out)


def install_snippet(program: bytes) -> str:
    """Python source for the trusted runner to install the filter. Fails closed on error."""
    return """
def _install_seccomp(prog):
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        _fail("PR_SET_NO_NEW_PRIVS failed")
    buf = ctypes.create_string_buffer(prog, len(prog))

    class SockFprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

    fprog = SockFprog(len(prog) // 8, ctypes.cast(buf, ctypes.c_void_p))
    if libc.prctl(22, 2, ctypes.byref(fprog), 0, 0) != 0:  # PR_SET_SECCOMP, MODE_FILTER
        _fail("PR_SET_SECCOMP failed")
    return ctypes
"""
