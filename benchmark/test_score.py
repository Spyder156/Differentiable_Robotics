"""Regression checks for paired rollout accounting. All records here are synthetic."""
import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

from benchmark.score import paired, read_runs, summarize


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


class ScoringTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/"toy.csv"
        self.cases = {f"c{t}{l}": dict(task=t, layout=l, suite="toy")
                      for t in range(2) for l in range(2)}
        self.rows = [dict(family="toy", arm=arm, seed=11, step=128, case_id=cid,
                          success=int(arm=="geometry_return" and cid in ("c00", "c11")),
                          initial_sha256=sha(cid), checkpoint_sha256=sha(arm), raw_sha256=sha(arm+cid))
                     for arm in ("native", "geometry_return") for cid in self.cases]

    def read(self):
        with self.path.open("w", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            out.writeheader()
            out.writerows(self.rows)
        return read_runs([self.path], self.cases)

    def test_task_and_trajectory_counts(self):
        runs = self.read()
        ours = next(r for r in summarize(runs,self.cases) if r["arm"]=="geometry_return")
        self.assertEqual((ours["solves"], ours["tasks_solved_on_either_start"],
                          ours["tasks_solved_on_both_starts"]), (2, 2, 0))
        result, = paired(runs, self.cases)
        self.assertEqual((result["new_solves"], result["lost_solves"], result["difference_pp"]), (2,0,50))

    def test_partial_panels_have_no_effect_estimate(self):
        self.rows.pop()
        runs = self.read()
        self.assertEqual(paired(runs, self.cases), [])
        self.assertTrue(any(r["success_rate"] is None for r in summarize(runs,self.cases)))

    def test_mismatched_or_duplicate_starts_rejected(self):
        self.rows[-1]["initial_sha256"] = sha("wrong")
        with self.assertRaisesRegex(ValueError, "Physical reset"):
            self.read()
        self.rows[-1]["initial_sha256"] = sha(self.rows[-1]["case_id"])
        self.rows.append(self.rows[-1])
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            self.read()


if __name__ == "__main__":
    unittest.main()
