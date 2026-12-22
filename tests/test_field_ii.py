"""Checks of the FIELD-II methods on synthetic data with a known answer."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import means_only as mo  # noqa: E402
import shared_courses as sc  # noqa: E402
import upv_entry as ue  # noqa: E402


class Calibration(unittest.TestCase):
    def test_removes_leniency_that_raw_gpa_keeps(self):
        rng = np.random.default_rng(0)
        ns, nc = 600, 60
        ability, group = rng.normal(0, 0.5, ns), np.arange(ns) % 2
        easy = np.where(np.arange(nc) < 40, np.where(np.arange(nc) % 2 == 0, 0.6, -0.6), 0.0)
        s, c = [], []
        for i in range(ns):  # 12 own-group courses and 8 shared ones
            own = np.flatnonzero((np.arange(nc) < 40) & (np.arange(nc) % 2 == group[i]))
            c += list(rng.choice(own, 12, False)) + list(rng.choice(np.arange(40, 60), 8, False))
            s += [i] * 20
        s, c = np.array(s), np.array(c)
        y = 3 + ability[s] + easy[c] + rng.normal(0, 0.3, len(s))
        cal = sc.calibrate(s, c, y, ns, nc)
        raw = np.bincount(s, y) / 20
        self.assertGreater(np.corrcoef(cal, ability)[0, 1], 0.95)
        self.assertGreater(raw[group == 0].mean() - raw[group == 1].mean(), 0.6)
        self.assertLess(abs(cal[group == 0].mean() - cal[group == 1].mean()), 0.12)


class Pairs(unittest.TestCase):
    def test_pairs_cross_majors_skip_unrecorded_sections_and_score_correctly(self):
        u = pd.DataFrame({r: [4.0, 3.0, 2.0, 1.0] for r in sc.RULES})
        u["percentile"] = -u["raw"]
        u["major"] = ["a", "b", "a", "b"]
        t = pd.DataFrame({"s": [0, 1, 2, 3, 0, 3], "sec": [0, 0, 1, 1, -1, -1], "crs": 0, "g": [4, 3, 3, 2, 0, 4]})
        r = sc.pairs(t, u, None, np.random.default_rng(0), reps=1)
        self.assertEqual(sorted(r["sec"]), [0, 1])
        self.assertTrue((r["raw"] == 1).all() and (r["percentile"] == 0).all())


class Decomposition(unittest.TestCase):
    def make(self, strict):
        rng = np.random.default_rng(1)
        code = np.repeat(np.arange(40), 200)
        entry = 10 + rng.normal(0, 1, 40)[code] + rng.normal(0, 1, len(code))
        return ue.decompose(code, 0.5 * entry + strict * rng.normal(0, 1, 40)[code] + rng.normal(0, 0.5, len(code)), entry)

    def test_preparation_only_leaves_nothing_and_strictness_remains(self):
        self.assertLess(self.make(0)["left_between"], 0.05)
        self.assertLess(self.make(0)["left_within_reliability_1.0"], 0.05)
        self.assertGreater(self.make(2)["left_within_reliability_1.0"], 0.8)


class MeansOnly(unittest.TestCase):
    def test_each_rule_wins_when_its_assumption_holds(self):
        p = mo.run_cell((mo.SIZES["all 400"], 1.0, "proportional", 20, 0)).mean(0)
        self.assertGreater(p[0, 0], p[0, 2] + 0.05)   # s = 0: differences are ability, raw GPA wins
        self.assertGreater(p[-1, 2], p[-1, 0] + 0.05)  # s = 1: differences are grading, minus mean wins

    def test_crossing_and_grading_share(self):
        self.assertAlmostEqual(mo.crossing(mo.SHARES - 0.44), 0.44)
        rng = np.random.default_rng(0)
        e = rng.normal(0, 1, 50)
        self.assertAlmostEqual(mo.grading_share(e, 0.3 * e, np.ones(50)), 0.7)


if __name__ == "__main__":
    unittest.main()
