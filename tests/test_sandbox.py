import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rl_env import Limits, TaskEnv, make_gc_orf_task  # noqa: E402
from rl_env.sandbox import run_python_file  # noqa: E402

POSIX = os.name == "posix"


def _run(code: str, limits: Limits):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        script = tmp / "s.py"
        script.write_text(code)
        return run_python_file(script, cwd=tmp, limits=limits)


def _eventually_dead(pid: int, timeout: float = 2.0) -> bool:
    """SIGKILL is delivered asynchronously, so poll briefly before deciding."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _is_dead_or_zombie(pid):
            return True
        time.sleep(0.02)
    return _is_dead_or_zombie(pid)


def _is_dead_or_zombie(pid: int) -> bool:
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return True  # reaped between checks
    # the state field follows the ')' that closes the command name; 'Z' = exited, not reaped
    return text.rsplit(")", 1)[1].split()[0] == "Z"


@unittest.skipUnless(POSIX and Path("/proc").exists(), "needs POSIX and /proc")
class ProcessGroupTests(unittest.TestCase):
    def test_timeout_kills_grandchildren(self):
        code = (
            "import subprocess, time\n"
            "p = subprocess.Popen(['sleep', '60'])\n"
            "open('child.pid', 'w').write(str(p.pid))\n"
            "time.sleep(60)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            script = tmp / "s.py"
            script.write_text(code)
            outcome = run_python_file(script, cwd=tmp, limits=Limits(wall_seconds=1.0))
            self.assertTrue(outcome.timed_out)
            child = int((tmp / "child.pid").read_text())
        self.assertTrue(_eventually_dead(child), "background child survived the timeout")

    def test_background_child_reaped_after_normal_exit(self):
        code = (
            "import subprocess\n"
            "p = subprocess.Popen(['sleep', '60'])\n"
            "open('child.pid', 'w').write(str(p.pid))\n"
            "print('done')\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            script = tmp / "s.py"
            script.write_text(code)
            outcome = run_python_file(script, cwd=tmp, limits=Limits(wall_seconds=5.0))
            self.assertFalse(outcome.timed_out)
            child = int((tmp / "child.pid").read_text())
        self.assertIn("done", outcome.stdout)
        self.assertTrue(_eventually_dead(child))


@unittest.skipUnless(POSIX, "rlimits are POSIX only")
class RlimitTests(unittest.TestCase):
    def test_memory_limit_enforced(self):
        outcome = _run(
            "x = bytearray(1024 * 1024 * 1024)\nprint('allocated')\n", Limits(memory_bytes=256 * 1024 * 1024)
        )
        self.assertNotIn("allocated", outcome.stdout)
        self.assertNotEqual(outcome.returncode, 0)

    def test_file_size_limit_enforced(self):
        code = "f = open('big.bin', 'wb')\nfor _ in range(64):\n    f.write(b'x' * 65536)\nf.close()\n"
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            script = tmp / "s.py"
            script.write_text(code)
            outcome = run_python_file(script, cwd=tmp, limits=Limits(file_bytes=512 * 1024))
            size = (tmp / "big.bin").stat().st_size
        self.assertNotEqual(outcome.returncode, 0)
        self.assertLessEqual(size, 512 * 1024)


class OutputTests(unittest.TestCase):
    def test_output_flood_is_capped(self):
        outcome = _run(
            "for _ in range(200000):\n    print('y' * 100)\n",
            Limits(output_bytes=2048, file_bytes=64 * 1024 * 1024, wall_seconds=10),
        )
        self.assertLessEqual(len(outcome.stdout), 2048 + 100)
        self.assertIn("output truncated", outcome.stdout)

    def test_env_observation_is_bounded(self):
        with TaskEnv(make_gc_orf_task) as env:
            env.reset(seed=0)
            res = env.step({"tool": "run_python", "args": {"code": "print('z' * 100000)"}})
        self.assertLess(len(res.observation), 5000)


if __name__ == "__main__":
    unittest.main()
