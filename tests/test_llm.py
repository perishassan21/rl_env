import contextlib
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rl_env.baselines import SOLVERS  # noqa: E402
from rl_env.llm import (  # noqa: E402
    ApiError,
    BudgetExceeded,
    ChatClient,
    FatalApiError,
    LLMPolicy,
    ModelUnavailable,
)
from rl_env.llm_eval import describe_key, main, protect_process  # noqa: E402
from rl_env.seccomp import build_program, detect_arch, install_snippet  # noqa: E402

KEY = "sk-test-SECRET"


def ok(content, cost=0.01):
    usage = {"prompt_tokens": 10, "completion_tokens": 5}
    if cost is not None:
        usage["cost"] = cost
    return 200, {"choices": [{"message": {"content": content}}], "usage": usage}, {}


def solve(body):
    """A fake model that solves tasks, but only if it is sent the whole conversation."""
    msgs = body["messages"]
    if len(msgs) == 2:
        family = "motif_scan" if "motif.txt" in msgs[1]["content"] else "gc_orf"
        return ok("Running code.\n" + json.dumps({"tool": "run_python", "args": {"code": SOLVERS[family]}}))
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    answer = json.loads(msgs[-1]["content"].split("ANSWER: ")[1].splitlines()[0])
    return ok(json.dumps({"tool": "submit", "args": {"answer": answer}}))


class FakeApi:
    """Local HTTP server. `reply` maps a request body to (status, json, headers)."""

    def __init__(self, reply):
        self.requests = []
        api = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                api.requests.append((body, self.headers.get("Authorization")))
                status, payload, headers = reply(body)
                data = json.dumps(payload).encode()
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()

    def client(self, **kw):
        self.waits = []
        return ChatClient(KEY, base_url=self.url, sleep=self.waits.append, **kw)


MSG = [{"role": "user", "content": "hi"}]


class ClientTests(unittest.TestCase):
    def test_retries_rate_limits_and_honours_retry_after(self):
        replies = [(429, {"error": {"code": 429, "message": "slow"}}, {"Retry-After": "7"}), ok("done")]
        with FakeApi(lambda b: replies.pop(0)) as api:
            self.assertEqual(api.client().chat("m", MSG), "done")
            self.assertEqual(api.waits, [7.0])

    def test_error_inside_a_200_reply_is_not_a_model_answer(self):
        with FakeApi(lambda b: (200, {"error": {"code": 502, "message": "down"}}, {})) as api:
            with self.assertRaises(ApiError):
                api.client(retries=1).chat("m", MSG)
            self.assertEqual(len(api.requests), 2)

    def test_error_types(self):
        for status, kind in ((401, FatalApiError), (402, FatalApiError), (404, ModelUnavailable)):
            with FakeApi(lambda b, s=status: (s, {"error": {"code": s, "message": f"bad {KEY}"}}, {})) as api:
                with self.assertRaises(kind) as caught:
                    api.client().chat("m", MSG)
                self.assertNotIn(KEY, str(caught.exception))
                self.assertEqual(len(api.requests), 1)

    def test_redirect_never_forwards_the_key(self):
        with FakeApi(lambda b: ok("stolen")) as other:
            with FakeApi(lambda b: (302, {}, {"Location": other.url})) as api:
                with self.assertRaises(ApiError):
                    api.client().chat("m", MSG)
            self.assertEqual(other.requests, [])

    def test_spending_cap_blocks_the_next_call(self):
        with FakeApi(lambda b: ok("x", cost=0.3)) as api:
            client = api.client(max_cost=0.5)
            client.chat("m", MSG)
            client.chat("m", MSG)
            with self.assertRaises(BudgetExceeded):
                client.chat("m", MSG)
            self.assertEqual(len(api.requests), 2)

    def test_plain_http_refused_for_remote_hosts(self):
        with self.assertRaises(ValueError):
            ChatClient(KEY, base_url="http://example.com/v1")

    def test_empty_reply_is_kept_out_of_history(self):
        with FakeApi(lambda b: ok(None)) as api:
            policy = LLMPolicy(api.client(), "m")
            self.assertEqual(policy("task"), "")
            self.assertEqual(policy.messages[-1]["content"], "(empty reply)")


class EvalTests(unittest.TestCase):
    def run_cli(self, reply, *extra):
        with FakeApi(reply) as api, tempfile.TemporaryDirectory() as tmp:
            args = ["--base-url", api.url, "--seeds", "2", "--out", tmp, *extra]
            out = io.StringIO()
            with (
                mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": KEY}),
                mock.patch("rl_env.llm_eval.protect_process"),
                mock.patch("rl_env.llm.time.sleep"),
            ):
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                    code = main(args)
            files = {p.name: p.read_text() for p in Path(tmp).rglob("*") if p.is_file()}
        self.assertNotIn(KEY, out.getvalue() + "".join(files.values()))
        return code, json.loads(files["summary.json"]), files, api

    def test_full_run_scores_every_family(self):
        code, summary, files, api = self.run_cli(solve, "--models", "good")
        self.assertEqual(code, 0)
        self.assertEqual([r["mean_score"] for r in summary["results"]], [1.0, 1.0])
        self.assertTrue(summary["settings"]["complete"])
        self.assertEqual(len(files["episodes.jsonl"].splitlines()), 4)
        self.assertIn("| `good` | `gc_orf` | 2 | 1.00 | 100% |", files["summary.md"])
        self.assertEqual(api.requests[0][1], f"Bearer {KEY}")

    def test_unknown_model_is_skipped_and_not_scored_zero(self):
        def reply(body):
            if body["model"] == "bad":
                return 404, {"error": {"code": 404, "message": "no such model"}}, {}
            return solve(body)

        code, summary, _files, _api = self.run_cli(reply, "--models", "bad", "good")
        self.assertEqual(code, 1)
        self.assertEqual({r["model"] for r in summary["results"]}, {"good"})
        self.assertFalse(summary["settings"]["complete"])

    def test_expired_key_stops_the_run(self):
        reply = (401, {"error": {"code": 401, "message": "expired"}}, {})
        code, summary, _files, api = self.run_cli(lambda b: reply, "--models", "a", "b")
        self.assertEqual((code, summary["results"], len(api.requests)), (1, [], 1))

    def test_spending_cap_keeps_finished_results(self):
        code, summary, _files, _api = self.run_cli(solve, "--models", "good", "--max-cost", "0.03")
        self.assertEqual(code, 1)
        self.assertEqual(summary["results"][0]["episodes"], 1)
        self.assertFalse(summary["settings"]["complete"])


class KeyInfoTests(unittest.TestCase):
    now = datetime(2026, 12, 29, tzinfo=timezone.utc)

    def test_expiry_warning(self):
        soon = describe_key({"expires_at": "2027-01-02T00:00:00Z", "limit_remaining": 5}, self.now)
        later = describe_key({"expires_at": "2027-01-28T00:00:00Z", "limit_remaining": 5}, self.now)
        self.assertIn("4 days left", soon)
        self.assertIn("WARNING", soon)
        self.assertNotIn("WARNING", later)

    def test_missing_fields(self):
        self.assertIn("No expiry date", describe_key({"expires_at": None}, self.now))


@unittest.skipUnless(sys.platform.startswith("linux") and detect_arch(platform.machine()), "needs Linux")
class ParentProtectionTests(unittest.TestCase):
    def test_kernel_filter_denies_reading_other_processes(self):
        arch = detect_arch(platform.machine())
        names = ("ptrace", "process_vm_readv", "io_uring_setup", "pidfd_getfd")
        code = (
            "import os\ndef _fail(m): os._exit(9)\n"
            + install_snippet(build_program(arch))
            + f"c = _install_seccomp({build_program(arch)!r})\n"
            + "libc = c.CDLL(None, use_errno=True)\n"
            + f"for nr in {[arch.nr[n] for n in names]}:\n"
            + "    c.set_errno(0); r = libc.syscall(nr, 0, 0, 0, 0, 0, 0); print(r, c.get_errno())\n"
        )
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(run.stdout.split("\n")[:4], ["-1 1"] * 4, run.stderr)

    @unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "root can read any process")
    def test_parent_environment_is_unreadable(self):
        pid = os.fork()
        if pid == 0:
            protect_process()
            signal_pause()
        try:
            for _ in range(200):
                try:
                    Path(f"/proc/{pid}/environ").read_bytes()
                except PermissionError:
                    return
                threading.Event().wait(0.01)
            self.fail("another process of the same user could read the environment")
        finally:
            os.kill(pid, 9)
            os.waitpid(pid, 0)


def signal_pause():
    import signal

    while True:
        signal.pause()


if __name__ == "__main__":
    unittest.main()
