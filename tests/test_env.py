import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rl_env import (  # noqa: E402
    TaskEnv,
    ToolError,
    find_longest_orf,
    make_gc_orf_task,
    parse_action,
    run_episode,
)
from rl_env.baselines import oracle_policy  # noqa: E402
from rl_env.sandbox import Limits  # noqa: E402


class OrfTests(unittest.TestCase):
    def test_simple_orf(self):
        # ATG at 2, codons ATG AAA TAG -> protein MK, length 9
        self.assertEqual(find_longest_orf("CCATGAAATAGGG"), (2, 9, "MK"))

    def test_atg_stop_only(self):
        self.assertEqual(find_longest_orf("ATGTGA"), (0, 6, "M"))

    def test_no_orf(self):
        self.assertIsNone(find_longest_orf("CCCGGG"))

    def test_atg_without_stop_is_not_orf(self):
        self.assertIsNone(find_longest_orf("ATGAAAAAA"))

    def test_tie_breaks_to_smallest_start(self):
        self.assertEqual(find_longest_orf("ATGTAAATGTAA")[0], 0)

    def test_case_insensitive(self):
        self.assertEqual(find_longest_orf("ccatgaaatagggg".upper()), find_longest_orf("CCATGAAATAGGG"))


class ParseTests(unittest.TestCase):
    def test_fenced_json(self):
        tool, args = parse_action('```json\n{"tool": "list_files", "args": {}}\n```')
        self.assertEqual((tool, args), ("list_files", {}))

    def test_bad_json_raises(self):
        with self.assertRaises(ToolError):
            parse_action('{"tool": ')

    def test_missing_tool_raises(self):
        with self.assertRaises(ToolError):
            parse_action({"args": {}})


class EnvTests(unittest.TestCase):
    def test_task_is_deterministic(self):
        self.assertEqual(make_gc_orf_task(3).truth, make_gc_orf_task(3).truth)

    def test_truth_submission_scores_one(self):
        with TaskEnv(make_gc_orf_task) as env:
            env.reset(seed=1)
            res = env.step({"tool": "submit", "args": {"answer": dict(env.task.truth)}})
            self.assertTrue(res.terminated)
            self.assertAlmostEqual(res.info["score"], 1.0)

    def test_partial_credit(self):
        with TaskEnv(make_gc_orf_task) as env:
            env.reset(seed=1)
            wrong = dict(env.task.truth, orf_start=env.task.truth["orf_start"] + 1)
            res = env.step({"tool": "submit", "args": {"answer": wrong}})
            self.assertAlmostEqual(res.info["score"], 0.75)

    def test_bool_is_not_int(self):
        with TaskEnv(make_gc_orf_task) as env:
            env.reset(seed=1)
            ans = dict(env.task.truth, orf_start=True)
            res = env.step({"tool": "submit", "args": {"answer": ans}})
            self.assertAlmostEqual(res.info["score"], 0.75)

    def test_path_escape_blocked(self):
        with TaskEnv(make_gc_orf_task) as env:
            env.reset()
            res = env.step({"tool": "read_file", "args": {"path": "../../etc/passwd"}})
            self.assertIn("escapes", res.observation)
            self.assertFalse(res.terminated)

    def test_invalid_action_penalised_and_episode_continues(self):
        with TaskEnv(make_gc_orf_task, invalid_penalty=0.05) as env:
            env.reset()
            res = env.step("hello")
            self.assertAlmostEqual(res.reward, -0.05)
            self.assertFalse(res.terminated)

    def test_run_python_sees_workspace(self):
        with TaskEnv(make_gc_orf_task) as env:
            env.reset(seed=2)
            code = "print(len(open('sequence.fasta').read()) > 0)"
            res = env.step({"tool": "run_python", "args": {"code": code}})
            self.assertIn("True", res.observation)

    def test_run_python_timeout(self):
        with TaskEnv(make_gc_orf_task, limits=Limits(wall_seconds=0.5)) as env:
            env.reset()
            res = env.step({"tool": "run_python", "args": {"code": "while True: pass"}})
            self.assertIn("timed out", res.observation)

    def test_truncation_after_max_steps(self):
        with TaskEnv(make_gc_orf_task, max_steps=2) as env:
            env.reset()
            env.step({"tool": "list_files", "args": {}})
            res = env.step({"tool": "list_files", "args": {}})
            self.assertTrue(res.truncated)
            self.assertTrue(env.done)
            with self.assertRaises(RuntimeError):
                env.step({"tool": "list_files", "args": {}})

    def test_workspace_removed_on_close(self):
        env = TaskEnv(make_gc_orf_task)
        env.reset()
        ws = env._workspace
        env.close()
        self.assertFalse(ws.exists())


class OracleTests(unittest.TestCase):
    def test_oracle_solves_every_seed(self):
        with TaskEnv(make_gc_orf_task) as env:
            for seed in range(3):
                res = run_episode(env, oracle_policy("gc_orf"), seed=seed)
                self.assertAlmostEqual(res.score, 1.0, msg=f"seed {seed}")


if __name__ == "__main__":
    unittest.main()
