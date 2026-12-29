import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rl_env import TaskEnv, run_episode  # noqa: E402
from rl_env.baselines import oracle_policy  # noqa: E402
from rl_env.motif_tasks import find_all, grade_motif, make_motif_task, revcomp  # noqa: E402


class HelperTests(unittest.TestCase):
    def test_revcomp(self):
        self.assertEqual(revcomp("AACG"), "CGTT")
        self.assertEqual(revcomp("acgt"), "ACGT")

    def test_find_all_overlapping(self):
        self.assertEqual(find_all("AAAA", "AA"), [0, 1, 2])

    def test_find_all_none(self):
        self.assertEqual(find_all("ACGT", "TTT"), [])


class GraderTests(unittest.TestCase):
    truth = {"rc_motif": "CGTT", "forward_positions": [1, 5], "reverse_positions": [3]}

    def test_perfect(self):
        score, _ = grade_motif(dict(self.truth), self.truth)
        self.assertEqual(score, 1.0)

    def test_order_insensitive_positions(self):
        ans = {"rc_motif": "cgtt", "forward_positions": [5, 1], "reverse_positions": [3]}
        self.assertEqual(grade_motif(ans, self.truth)[0], 1.0)

    def test_partial_credit(self):
        ans = {"rc_motif": "CGTT", "forward_positions": [1], "reverse_positions": [3]}
        self.assertAlmostEqual(grade_motif(ans, self.truth)[0], 2 / 3)

    def test_bool_rejected_as_position(self):
        ans = {"rc_motif": "CGTT", "forward_positions": [True, 5], "reverse_positions": [3]}
        self.assertAlmostEqual(grade_motif(ans, self.truth)[0], 2 / 3)


class MotifEnvTests(unittest.TestCase):
    def test_task_files_present(self):
        task = make_motif_task(0)
        self.assertEqual(set(task.files), {"sequence.fasta", "motif.txt"})
        self.assertEqual(task.family, "motif_scan")

    def test_oracle_solves_every_seed(self):
        with TaskEnv(make_motif_task) as env:
            for seed in range(5):
                res = run_episode(env, oracle_policy("motif_scan"), seed=seed)
                self.assertAlmostEqual(res.score, 1.0, msg=f"seed {seed}")

    def test_truth_is_nontrivial_across_seeds(self):
        # Guard against a generator that rarely plants anything.
        counts = [
            len(make_motif_task(s).truth["forward_positions"])
            + len(make_motif_task(s).truth["reverse_positions"])
            for s in range(20)
        ]
        self.assertGreater(sum(c > 0 for c in counts), 15)


if __name__ == "__main__":
    unittest.main()
