import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rl_env import TaskEnv, make_gc_orf_task  # noqa: E402

POSIX = os.name == "posix"


def run(code: str, seed: int = 0):
    """Run agent code in a fresh env; return (observation, returncode-or-None)."""
    with TaskEnv(make_gc_orf_task) as env:
        env.reset(seed=seed)
        res = env.step({"tool": "run_python", "args": {"code": code}})
    return res.observation


class AllowedTests(unittest.TestCase):
    def test_stdlib_compute_works(self):
        obs = run("import json, re, math, collections\nprint(json.dumps({'x': math.sqrt(16)}))")
        self.assertIn('{"x": 4.0}', obs)
        self.assertIn("exit code 0", obs)

    def test_read_workspace_file(self):
        obs = run("print(open('sequence.fasta').readline().strip())")
        self.assertIn("synthetic_seq_0", obs)

    def test_write_inside_workspace(self):
        obs = run("open('notes.txt', 'w').write('hi')\nprint(open('notes.txt').read())")
        self.assertIn("hi", obs)
        self.assertIn("exit code 0", obs)


class NetworkTests(unittest.TestCase):
    def test_socket_import_blocked(self):
        obs = run("import socket\nprint('connected')")
        self.assertNotIn("connected", obs)
        self.assertIn("not allowed", obs)

    def test_underscore_socket_blocked(self):
        obs = run("import _socket\nprint('x')")
        self.assertIn("not allowed", obs)

    def test_urllib_blocked(self):
        obs = run("import urllib.request\nurllib.request.urlopen('http://example.com')")
        self.assertIn("exit code 1", obs)


class ProcessTests(unittest.TestCase):
    def test_subprocess_import_blocked(self):
        obs = run("import subprocess\nprint(subprocess.run(['id'], capture_output=True).stdout)")
        self.assertIn("not allowed", obs)

    def test_os_system_blocked(self):
        obs = run("import os\nos.system('echo pwned')\nprint('after')")
        self.assertNotIn("after", obs)
        self.assertIn("os.system is not allowed", obs)

    def test_fork_blocked(self):
        obs = run("import os\nos.fork()\nprint('forked')")
        self.assertNotIn("forked", obs)
        self.assertIn("os.fork is not allowed", obs)

    def test_kill_blocked(self):
        obs = run("import os, signal\nos.kill(os.getpid(), 0)\nprint('signalled')")
        self.assertNotIn("signalled", obs)
        self.assertIn("os.kill is not allowed", obs)


class FfiTests(unittest.TestCase):
    def test_ctypes_import_blocked(self):
        obs = run("import ctypes\nprint('loaded')")
        self.assertNotIn("loaded", obs)
        self.assertIn("not allowed", obs)


class FilesystemTests(unittest.TestCase):
    def test_read_outside_workspace_blocked(self):
        obs = run("print(open('/etc/hostname').read())")
        self.assertIn("read outside the workspace", obs)

    def test_parent_traversal_blocked(self):
        obs = run("print(open('../../../../etc/hostname').read())")
        self.assertIn("outside the workspace", obs)

    def test_write_outside_workspace_blocked(self):
        target = "/tmp/rl_env_escape_test.txt"
        obs = run(f"open({target!r}, 'w').write('x')\nprint('wrote')")
        self.assertNotIn("wrote", obs)
        self.assertIn("write outside the workspace", obs)
        self.assertFalse(Path(target).exists())

    def test_os_open_write_outside_blocked(self):
        target = "/tmp/rl_env_escape_test2.txt"
        obs = run(f"import os\nos.open({target!r}, os.O_WRONLY | os.O_CREAT)\nprint('opened')")
        self.assertNotIn("opened", obs)
        self.assertFalse(Path(target).exists())

    def test_listdir_outside_blocked(self):
        obs = run("import os\nprint(os.listdir('/etc')[:2])")
        self.assertIn("os.listdir outside the workspace", obs)

    def test_listdir_workspace_allowed(self):
        obs = run("import os\nprint(sorted(os.listdir('.')))")
        self.assertIn("sequence.fasta", obs)
        self.assertIn("exit code 0", obs)

    def test_sqlite_outside_blocked(self):
        obs = run("import sqlite3\nprint(sqlite3.connect('/etc/hostname').execute('select 1').fetchall())")
        self.assertIn("sqlite3 database outside the workspace", obs)

    def test_sqlite_memory_allowed(self):
        obs = run("import sqlite3\nprint(sqlite3.connect(':memory:').execute('select 41+1').fetchall())")
        self.assertIn("[(42,)]", obs)

    def test_remove_outside_blocked(self):
        obs = run("import os\nos.remove('/etc/hostname')\nprint('removed')")
        self.assertNotIn("removed", obs)
        self.assertIn("os.remove outside the workspace", obs)

    def test_symlink_escape_blocked(self):
        obs = run("import os\nos.symlink('/etc', 'link')\nprint('linked')")
        self.assertNotIn("linked", obs)
        self.assertIn("outside the workspace", obs)

    def test_scratch_dir_not_writable(self):
        # The runner and agent code live in a scratch dir outside the workspace.
        with TaskEnv(make_gc_orf_task) as env:
            env.reset(seed=0)
            scratch = env._scripts
            obs = env.step(
                {"tool": "run_python", "args": {"code": f"open({str(scratch / 'x')!r}, 'w')"}}
            ).observation
        self.assertIn("outside the workspace", obs)


if __name__ == "__main__":
    unittest.main()
