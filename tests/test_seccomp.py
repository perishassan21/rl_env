import platform
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rl_env import TaskEnv, make_gc_orf_task  # noqa: E402
from rl_env.seccomp import AARCH64, X86_64, build_program  # noqa: E402

LINUX_SUPPORTED = sys.platform.startswith("linux") and platform.machine() in ("x86_64", "aarch64")
MARKER = Path("/tmp/rl_env_seccomp_marker.txt")


def run(code: str) -> str:
    with TaskEnv(make_gc_orf_task) as env:
        env.reset(seed=0)
        return env.step({"tool": "run_python", "args": {"code": code}}).observation


class ProgramTests(unittest.TestCase):
    def test_programs_are_whole_instructions_and_fit_limits(self):
        for arch in (X86_64, AARCH64):
            prog = build_program(arch)
            self.assertEqual(len(prog) % 8, 0, arch.name)
            self.assertLess(len(prog) // 8, 4096, arch.name)  # kernel limit is 4096 instructions

    def test_first_instruction_checks_arch(self):
        # First instruction loads seccomp_data.arch (offset 4): BPF_LD|BPF_W|BPF_ABS, k = 4
        for arch in (X86_64, AARCH64):
            prog = build_program(arch)
            code = int.from_bytes(prog[0:2], "little")
            k = int.from_bytes(prog[4:8], "little")
            self.assertEqual((code, k), (0x20, 4), arch.name)


@unittest.skipUnless(LINUX_SUPPORTED, "seccomp layer needs Linux x86_64 or aarch64")
class KernelLayerTests(unittest.TestCase):
    def tearDown(self):
        MARKER.unlink(missing_ok=True)

    @unittest.skipUnless(
        sys.version_info >= (3, 13),
        "the _posixsubprocess.fork_exec argument list differs across CPython versions; "
        "this call uses the 3.13 signature",
    )
    def test_fork_exec_bypass_is_blocked(self):
        code = (
            "import importlib, os\n"
            "fe = importlib.import_module('_posixsubprocess').fork_exec\n"
            "r, w = os.pipe()\n"
            f"fe([b'/bin/sh', b'-c', b'echo PWNED > {MARKER}'], (b'/bin/sh',), False, (), None, None,\n"
            "   -1, -1, -1, -1, -1, -1, r, w, False, False, -1, None, None, None, -1, None, False)\n"
        )
        obs = run(code)
        # Either layer may stop it: the audit hook (import of _posixsubprocess is denied) or the
        # kernel filter (EPERM). The property under test is that no child process ran.
        self.assertTrue("not allowed" in obs or "Operation not permitted" in obs, obs)
        self.assertFalse(MARKER.exists())

    def test_seccomp_filter_is_installed(self):
        # /proc/self/status reports "Seccomp: 2" when a filter is attached (any Python version)
        obs = run("print([l for l in open('/proc/self/status') if l.startswith('Seccomp:')][0])")
        self.assertIn("Seccomp:\t2", obs)

    def test_importlib_fork_blocked(self):
        obs = run("import importlib\nimportlib.import_module('posix').fork()\nprint('forked')")
        self.assertNotIn("forked", obs)
        self.assertIn("exit code 1", obs)

    def test_threads_still_work(self):
        code = (
            "import threading\n"
            "out = []\n"
            "ts = [threading.Thread(target=lambda i=i: out.append(i * i)) for i in range(8)]\n"
            "[t.start() for t in ts]\n"
            "[t.join() for t in ts]\n"
            "print(sorted(out))\n"
        )
        obs = run(code)
        self.assertIn("[0, 1, 4, 9, 16, 25, 36, 49]", obs)
        self.assertIn("exit code 0", obs)

    def test_raw_ip_socket_blocked_by_kernel_too(self):
        code = (
            "import importlib\n"
            "s = importlib.import_module('_socket')\n"
            "s.socket(s.AF_INET, s.SOCK_STREAM)\n"
            "print('socket made')\n"
        )
        obs = run(code)
        self.assertNotIn("socket made", obs)
        self.assertIn("exit code 1", obs)


if __name__ == "__main__":
    unittest.main()
