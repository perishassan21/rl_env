import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rl_env.env import EpisodeResult  # noqa: E402
from rl_env.evaluate import main, parse_seeds, run_eval, summarize  # noqa: E402


class ParseSeedsTests(unittest.TestCase):
    def test_count(self):
        self.assertEqual(list(parse_seeds("3")), [0, 1, 2])

    def test_range(self):
        self.assertEqual(list(parse_seeds("10:13")), [10, 11, 12])


class SummaryTests(unittest.TestCase):
    def test_summary_fields(self):
        results = [
            EpisodeResult(0.9, 3, 1.0, False, {"a": 1.0, "b": 1.0}, 0),
            EpisodeResult(-0.1, 2, 0.0, True, {"a": 0.0, "b": 0.0}, 1),
        ]
        s = summarize(results, "gc_orf", "x")
        self.assertEqual(s["episodes"], 2)
        self.assertEqual(s["mean_score"], 0.5)
        self.assertEqual(s["truncation_rate"], 0.5)
        self.assertEqual(s["invalid_action_rate"], 0.2)
        self.assertEqual(s["per_field_accuracy"], {"a": 0.5, "b": 0.5})

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            summarize([], "gc_orf", "x")


class EvalRunTests(unittest.TestCase):
    def test_oracle_scores_one_for_each_family(self):
        for family in ("gc_orf", "motif_scan"):
            summary = run_eval(family, "oracle", range(3))
            self.assertEqual(summary["mean_score"], 1.0, msg=family)
            self.assertEqual(summary["invalid_action_rate"], 0.0, msg=family)

    def test_random_scores_low(self):
        summary = run_eval("gc_orf", "random", range(10))
        self.assertLess(summary["mean_score"], 0.2)

    def test_trajectories_written_one_line_per_episode(self):
        buf = io.StringIO()
        run_eval("motif_scan", "oracle", range(2), trajectories=buf)
        lines = buf.getvalue().strip().splitlines()
        self.assertEqual(len(lines), 2)
        record = json.loads(lines[0])
        self.assertEqual(record["family"], "motif_scan")
        self.assertEqual(record["score"], 1.0)
        self.assertGreaterEqual(len(record["steps"]), 2)

    def test_unknown_family_and_policy(self):
        with self.assertRaises(KeyError):
            run_eval("nope", "oracle", range(1))
        with self.assertRaises(KeyError):
            run_eval("gc_orf", "nope", range(1))


class CliTests(unittest.TestCase):
    def test_cli_writes_outputs_and_passes_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "s.json"
            traj = Path(tmp) / "t.jsonl"
            with contextlib.redirect_stdout(io.StringIO()):
                code = main(
                    [
                        "--family",
                        "gc_orf",
                        "--policy",
                        "oracle",
                        "--seeds",
                        "2",
                        "--out",
                        str(out),
                        "--trajectories",
                        str(traj),
                        "--min-mean-score",
                        "0.99",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out.read_text())["mean_score"], 1.0)
            self.assertEqual(len(traj.read_text().splitlines()), 2)

    def test_cli_gate_fails_for_random(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = main(
                ["--family", "gc_orf", "--policy", "random", "--seeds", "5", "--min-mean-score", "0.5"]
            )
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
