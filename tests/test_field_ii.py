"""Checks of the FIELD-II methods on synthetic data with a known answer."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import entry_or_degree as ed  # noqa: E402
import ie_university as iu  # noqa: E402
import level_bound as lb  # noqa: E402
import means_only as mo  # noqa: E402
import same_student as ss  # noqa: E402
import shared_courses as sc  # noqa: E402
import spain_entry_grades as sg  # noqa: E402
import upv_entry as ue  # noqa: E402


class Calibration(unittest.TestCase):
    def test_no_penalty_recovers_a_known_leniency(self):
        rng = np.random.default_rng(0)
        s, c = np.repeat(np.arange(300), 10), rng.integers(0, 20, 3000)
        ability, easy = rng.normal(0, 0.5, 300), np.linspace(-0.5, 0.5, 20)
        found = sc.calibrate_free(s, c, ability[s] + easy[c], 300, 20)
        np.testing.assert_allclose(found - found.mean(), ability - ability.mean(), atol=1e-5)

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


class IEUniversity(unittest.TestCase):
    def test_field_share_is_one_for_constant_gaps(self):
        d = pd.DataFrame([{"field": f, "year": y, "mean": 7 + g + 0.1 * (y - 2015)}
                          for f, g in (("a", 0), ("b", 0.5), ("c", 1)) for y in (2015, 2016, 2017)])
        self.assertAlmostEqual(iu.field_share(d)["share"], 1)

    def test_top_shares_select_a_fifth_of_graduates(self):
        d = pd.DataFrame({"field": list("abc"), "year": 2020, "mean": [7, 7.5, 8], "q1": [6.5, 7, 7.5],
                          "q3": [7.5, 8, 8.5], "graduates": [100, 50, 10]})
        s = iu.top_shares(d)
        self.assertAlmostEqual((s["share"] * s["graduates"]).sum() / 160, 0.2)
        self.assertTrue(s["share"].is_monotonic_increasing)

    def test_ministry_totals_are_not_universities(self):
        d = pd.DataFrame({"univ": ["IE Universidad", "Universidades Privadas", "Universidades Públicas Presenciales"]})
        self.assertEqual(iu.real_universities(d)["univ"].tolist(), ["IE Universidad"])

    def test_prediction_ignores_test_years_and_shrinks(self):
        d = pd.DataFrame([{"univ": u, "field": f, "year": y, "mean": 7 + g * s}
                          for u, s in (("u", 1), ("v", -1)) for f, g in (("a", -0.5), ("b", 0.5)) for y in (2020, 2021, 2022)])
        p = iu.prediction(d)
        # The common pattern cancels out, so the profile is the own deviation times n / (n + 0.25), with n = 2.
        self.assertAlmostEqual(p.loc[(p["univ"] == "u") & (p["field"] == "b"), "profile"].item(), 0.5 * 2 / 2.25)
        d.loc[d["year"] == 2022, "mean"] = [5, 9, 9, 5]
        np.testing.assert_allclose(iu.prediction(d)["profile"], p["profile"])

    def test_individual_matches_one_way_anova(self):
        n, m, sd = np.array([10, 20, 30, 40]), np.array([7, 7.2, 7.5, 8]), 0.6
        half = sd * iu.IQR_TO_SD / 2
        d = pd.DataFrame({"univ": "u", "year": 2020, "field": list("abcd"), "mean": m, "q1": m - half, "q3": m + half, "graduates": n})
        rng = np.random.default_rng(0)
        x = [(lambda z: mu + sd * (z - z.mean()) / z.std(ddof=1))(rng.normal(size=k)) for k, mu in zip(n, m)]
        grand = np.concatenate(x)
        r = iu.individual(d).iloc[0]
        self.assertAlmostEqual(r["eta2"], 1 - sum(((g - g.mean()) ** 2).sum() for g in x) / ((grand - grand.mean()) ** 2).sum())
        self.assertAlmostEqual(r["p"], iu.stats.f_oneway(*x).pvalue)


class LevelBound(unittest.TestCase):
    def test_needed_difference_reproduces_the_gap(self):
        rng = np.random.default_rng(0)
        r, s, gap = 0.4, 0.8, 0.3
        z = rng.normal(size=(2, 400_000))
        z[1] -= lb.needed_difference(gap / s, r)
        y = 7 + r * s * z + s * np.sqrt(1 - r ** 2) * rng.normal(size=z.shape)
        self.assertAlmostEqual(y[0].mean() - y[1].mean(), gap, places=2)

    def test_measurement_error_raises_the_correlation(self):
        rng = np.random.default_rng(1)
        level = rng.normal(size=400_000)
        grade = 0.5 * level + np.sqrt(0.75) * rng.normal(size=level.size)
        measured = np.sqrt(0.6) * level + np.sqrt(0.4) * rng.normal(size=level.size)
        self.assertAlmostEqual(float(lb.true_correlation(np.corrcoef(grade, measured)[0, 1], 0.6)), 0.5, places=2)
        self.assertEqual(float(lb.true_correlation(0.9, 0.6)), 1)

    def test_sampling_margin_matches_simulated_small_programmes(self):
        rng = np.random.default_rng(2)
        r, n = 0.6, 20
        noise = np.sqrt(1 - r ** 2) * rng.normal(size=(100_000, n)).mean(1) / r
        self.assertAlmostEqual(1.96 * noise.std(), float(lb.sampling_margin(r, n)), places=2)

    def test_verdict_flags_answers_that_change(self):
        t = pd.DataFrame({"needed_all": [3.0, 1.0], "upv_share_all_low": [0, 0.3], "upv_share_all_high": [0, 0.4]})
        self.assertTrue(lb.verdict(t)["depends_on_assumptions"])
        self.assertFalse(lb.verdict(t.assign(upv_share_all_low=0.2, upv_share_all_high=0.3))["depends_on_assumptions"])

    def test_shortfall_is_measured_against_the_other_degrees(self):
        d = pd.DataFrame({"entry": [8.0, 10.0, 12.0]})
        np.testing.assert_allclose(lb.shortfalls(d, 2.0), [1.5, 0, -1.5])
        np.testing.assert_allclose(lb.share_at_least(lb.shortfalls(d, 2.0), [1.0, 2.0]), [1 / 3, 0])

    def test_upv_reference_agrees_with_study_3(self):
        u = lb.upv_reference()
        self.assertAlmostEqual(u["grade_sd"], 0.790, places=2)  # measured on the student records
        self.assertAlmostEqual(u["entry_sd"], 1.425, places=2)


class SpainEntryGrades(unittest.TestCase):
    def test_adjusted_gap_recovers_a_known_offset(self):
        rng = np.random.default_rng(3)
        fields = [sg.A, sg.B] + [f"field {i}" for i in range(200)]
        entry = pd.Series(rng.uniform(6, 13, len(fields)), index=fields)
        grade = 6 + 0.1 * entry
        grade[sg.A] -= 0.3
        c = sg.compare(entry, grade.drop("field 0"))  # a field missing from one table is left out
        self.assertEqual(c["fields"], len(fields) - 1)
        self.assertAlmostEqual(c["adjusted_gap"], -0.3, places=2)
        ref = stats.linregress(entry.drop("field 0"), grade.drop("field 0"))
        half = stats.t.ppf(0.975, len(fields) - 3) * ref.stderr * abs(entry[sg.A] - entry[sg.B])
        self.assertAlmostEqual(c["adjusted_high"] - c["adjusted_gap"], half)
        self.assertAlmostEqual(c["adjusted_gap"] - c["adjusted_low"], half)

    def test_shortfall_appears_only_when_the_field_is_more_demanding(self):
        entry = pd.Series({sg.A: 11.0, sg.B: 8.0, "other": 9.0})
        slope = {"slope": 0.2, "low": 0.1, "high": 0.3}
        same = sg.expected_from_upv(entry, 5 + 0.2 * entry, slope)
        self.assertAlmostEqual(same["shortfall"], 0)
        self.assertAlmostEqual(same["share_kept"], 1)
        harder = sg.expected_from_upv(entry, 5 + 0.2 * entry - pd.Series({sg.A: 0.4, sg.B: 0, "other": 0}), slope)
        self.assertAlmostEqual(harder["shortfall"], -0.4)
        self.assertAlmostEqual(harder["shortfall_low"], -0.7)
        self.assertAlmostEqual(harder["shortfall_high"], -0.1)
        self.assertEqual(harder["rank_math"], 1)

    def test_slopes_come_from_the_right_results(self):
        field = json.loads((sg.ROOT / "results" / "progress_stats.json").read_text(encoding="utf-8"))["confounders"]["within_university"]
        s = sg.field_slope()
        self.assertEqual(s["rows"], field["n_obs"])  # the SD is taken over the same rows as FIELD's fit
        self.assertAlmostEqual(s["per_point"] * s["sd_points"], field["coef_pre"]["adm_dev"])
        self.assertTrue(s["low"] < s["per_point"] < s["high"])
        self.assertAlmostEqual(sg.upv_slope()["slope"], 0.1796, places=3)  # passed grades, not all grades (0.339)

    def test_entry_marks_cover_every_field_of_the_grades(self):
        entry = sg.entry_marks()
        self.assertEqual(set(entry.index), set(sg.load()["field"]))
        self.assertFalse(entry.isna().any().any())
        self.assertEqual([entry.loc[f, 2019] for f in (sg.A, sg.B)], [11.51, 8.57])  # read in the raw file

    def test_pairs_match_the_right_courses(self):
        d = sg.load()
        grade = d[d["univ"] == sg.GROUPS["public"]].pivot(index="field", columns="year", values="mean")
        t = sg.pairs(sg.entry_marks(), grade)
        self.assertEqual(len(t), 18)
        x = t[(t["entry_year"] == 2019) & (t["lag"] == 4)].iloc[0]
        self.assertEqual([x["entry_math"], x["grade_math"], x["grade_business"]], [11.51, 7.20, 6.97])


class EntryOrDegree(unittest.TestCase):
    def setUp(self):
        limits = threadpool_limits(1)  # boosting is much slower with many threads on small tables
        self.addCleanup(limits.unregister)

    @staticmethod
    def simulated(entry_effect, degree_effect):
        rng = np.random.default_rng(4)
        degree = np.repeat(np.arange(12), 150)
        entry = 10 + rng.normal(size=len(degree)) + 0.8 * rng.normal(size=12)[degree]
        gpa = 7 + entry_effect * (entry - 10) + degree_effect * rng.normal(size=12)[degree] + 0.6 * rng.normal(size=len(degree))
        return pd.DataFrame({"student": np.arange(len(degree)), "degree": degree.astype(str), "entry": entry, "gpa": gpa})

    def test_degree_adds_nothing_when_only_preparation_matters(self):
        r, same = ed.students(self.simulated(0.5, 0.0))
        self.assertGreater(r["gpa"]["ridge summary"]["ci95"][1], -0.005)
        self.assertGreater(r["gpa"]["ridge summary"]["r2_split"]["entry"], r["gpa"]["ridge summary"]["r2_split"]["degree"])
        self.assertLess(same["p_top20"].max() - same["p_top20"].min(), 0.2)

    def test_degree_is_found_when_it_matters(self):
        r, same = ed.students(self.simulated(0.2, 0.6))
        self.assertLess(r["gpa"]["ridge summary"]["ci95"][1], 0)
        self.assertLess(r["gpa"]["boosting summary"]["ci95"][1], 0)
        self.assertGreater(same["p_top20"].max() - same["p_top20"].min(), 0.4)

    def test_a_student_with_two_degrees_is_not_in_both_samples(self):
        p = pd.DataFrame({"student": np.repeat(np.arange(200), 2), "degree": ["a", "b"] * 200})
        tr, te = ed.split(p)
        self.assertGreater(len(te), 0)
        self.assertFalse(set(tr["student"]) & set(te["student"]))

    def test_shapley_split_when_the_parts_do_not_overlap(self):
        x = ed.shapley(0.1, 0.3, 0.4)
        self.assertAlmostEqual(x["entry"], 0.1)
        self.assertAlmostEqual(x["degree"], 0.3)

    def test_field_ridge_matches_scikit_learn(self):
        rng = np.random.default_rng(0)
        x, w = rng.normal(size=(200, 3)), rng.integers(1, 4, 200).astype(float)
        y = x @ [1, 2, 3] + rng.normal(size=200)
        z = StandardScaler().fit(x, sample_weight=w).transform(x)
        np.testing.assert_allclose(ed.FieldRidge.value(ed.FieldRidge.solve(x, y, [7], w)[0], x),
                                   Ridge(alpha=7).fit(z, y, sample_weight=w).predict(z))

    @staticmethod
    def field_years(effect, slope):
        rng = np.random.default_rng(5)
        mark = pd.Series(rng.normal(size=len(effect)), index=effect.index)
        t = pd.MultiIndex.from_product([[f"u{i}" for i in range(8)], effect.index, range(2018, 2024)],
                                       names=["univ", "field", "year"]).to_frame(index=False)
        t["uf"] = t["univ"] + "|" + t["field"]
        for c in ed.ENTRY:
            t[c] = t["field"].map(mark)
        t["dev"] = t["field"].map(effect) + slope * t["field"].map(mark)
        return t

    def test_the_left_out_field_does_not_reach_the_model(self):
        effect = pd.Series(0.0, index=[f"f{i}" for i in range(10)])
        strange = effect.copy()
        strange["f0"] = 5.0  # changes f0 alone, so its predictions must stay the same
        a, b = (ed.predict_unseen(ed.entry_ridge, self.field_years(e, 0.3), "f0", ["field_mean"])[0] for e in (effect, strange))
        np.testing.assert_allclose(a, b)

    def test_known_relation_is_recovered_for_unseen_fields(self):
        d = self.field_years(pd.Series(0.0, index=[f"f{i}" for i in range(10)]), 0.3)
        p = ed.left_out(ed.entry_ridge, d, ["field_mean"])
        np.testing.assert_allclose(p, ed.centred(d).loc[p.index, "dev"], atol=0.01)

    def test_field_table_uses_the_entry_course_three_years_before(self):
        d = ed.field_table()
        self.assertEqual(d["year"].min(), 2018)
        x = d[(d["univ"] == d["univ"].iloc[0]) & (d["year"] == 2022)].set_index("field")["field_mean"]
        np.testing.assert_allclose(x, sg.entry_marks().loc[x.index, 2019])


class SameStudent(unittest.TestCase):
    @staticmethod
    def records(b, dip=0.0, seed=1):
        """Degrees whose means differ; a share b of the gap is met by the same student, the rest is who studies there."""
        rng = np.random.default_rng(seed)
        gap, rows = rng.normal(0, 0.6, 20), []

        def add(student, k, year, ability):
            for c in range(8):
                rows.append((student, f"d{k}", 7 + ability + b * gap[k] + rng.normal(0, 0.5), 9.0, f"{k}-{c}", year, np.nan))

        for k in range(20):
            for i in range(60):
                add(f"{k}-{i}", k, 2018, (1 - b) * gap[k] + rng.normal(0, 0.4))
        for i in range(200):
            k, j = rng.choice(20, 2, replace=False)
            ability = (1 - b) * (gap[k] + gap[j]) / 2 + rng.normal(0, 0.4)
            add(f"m{i}", k, 2018, ability - dip)
            add(f"m{i}", j, 2021, ability)
        return pd.DataFrame(rows, columns=["student", "degree", "grade", "entry", "course", "year", "transferred"])

    def test_recovers_how_much_of_the_gap_the_same_student_meets(self):
        for b in (0.0, 0.5, 1.0):
            m, _ = ss.moves(self.records(b))
            self.assertAlmostEqual(ss.slope(m)["b"], b, delta=0.12)

    def test_a_fall_before_moving_goes_to_the_intercept(self):
        x = ss.slope(ss.moves(self.records(0.5, dip=0.4))[0])
        self.assertAlmostEqual(x["b"], 0.5, delta=0.12)
        self.assertAlmostEqual(x["a"], 0.4, delta=0.1)

    def test_students_who_move_are_not_in_the_degree_means(self):
        d = self.records(0.5)
        changed = d.copy()
        changed.loc[changed["student"].str.startswith("m"), "grade"] -= 1.5
        pd.testing.assert_series_equal(ss.moves(d)[1], ss.moves(changed)[1])

    def test_permutation_finds_an_effect_only_when_there_is_one(self):
        p = {b: ss.permutation(*ss.moves(self.records(b)), np.random.default_rng(0), 500) for b in (0.0, 1.0)}
        self.assertLess(p[1.0], 0.01)
        self.assertGreater(p[0.0], 0.05)

    def test_verdict_follows_the_rules_fixed_before(self):
        self.assertTrue(ss.verdict({"ci95": [-0.1, 0.4]}, {"ci95": [0.1, 0.5]}, 0.01).startswith("against"))
        self.assertTrue(ss.verdict({"ci95": [0.1, 0.4]}, {"ci95": [0.1, 0.5]}, 0.01).startswith("against: most"))
        self.assertTrue(ss.verdict({"ci95": [0.1, 0.9]}, {"ci95": [-0.1, 0.9]}, 0.01).startswith("unresolved"))
        self.assertTrue(ss.verdict({"ci95": [0.6, 0.9]}, {"ci95": [0.5, 0.9]}, 0.01).startswith("for: most"))


if __name__ == "__main__":
    unittest.main()
