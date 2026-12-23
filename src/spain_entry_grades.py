"""FIELD-II, study 8: entrance marks and final grades of Mathematics and Business administration in Spain.

A description of two public Ministry tables, not a model of grading: do students who enter Mathematics with
higher marks than those of Business administration also graduate with higher marks, and is the difference what the
relation between both marks across the 29 fields would suggest?

  entry   mean entrance mark (0-14) of new students, by field, all admission routes
  grade   mean final grade (0-10) of the graduates of public universities, by field
  lag     graduation course minus entry course (3: on time in a four-year degree, entry 2019-20, graduation 2022-23)

The adjusted difference is the Mathematics minus Business difference in residuals of a straight line of grade on
entry over the 29 fields. Its interval only carries the uncertainty of the slope. Every pair of courses with a lag of
3 to 6 is used, not only the one in the headline.

A line over fields hides a difference in demand if fields with higher entry marks are more demanding in general: the line
itself becomes flatter. `expected_from_upv` therefore uses the slope inside degrees, where everybody faces the same
degree: at UPV one more entry point goes with 0.18 more grade points (study 3). The shortfall is the observed
Mathematics minus Business grade difference minus the one that this slope predicts. It assumes that the slope of one
university holds for Spain. This part was added after the first results, prompted by the size of the two differences.

Limits: marks are on different scales; the optional part of the entrance exam raises entry marks; dropout selects who
graduates; the two tables do not follow the same people. The entry table does not say which universities it covers. Its
total equals the one of the table by university, which lists only public ones and not UNED, the distance university, so
it probably covers public on-site universities. Final grades of private universities are reported apart.
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from load_data import ROOT
from ministry import load
from progress import RAMA, load_admission, load_covariates, read_table

A, B = "Mathematics & statistics", "Business administration"
HEADLINE = (2019, 2023)
LAGS = (3, 4, 5, 6)
GROUPS = {"public": "Universidades Públicas", "public on-site": "Universidades Públicas Presenciales"}
HEALTH = ["Medicine", "Nursing", "Other health", "Veterinary"]


def entry_marks() -> pd.DataFrame:
    """Mean entrance mark, fields in rows and entry years in columns."""
    d = read_table("px_estu_grado_ni_media_ambito_tot", ["adm", "field", "sex", "ind", "period", "value"])
    d = d[(d["adm"] == "Total") & (d["sex"] == "Ambos sexos") & (d["ind"] == "Nota media")].dropna(subset=["field"])
    return d.assign(year=d["period"].str[:4].astype(int)).pivot(index="field", columns="year", values="value")


def upv_slope() -> dict:
    """Grade points per entry point between students of the same UPV degree, passed grades only (study 3)."""
    s = json.loads((ROOT / "results" / "upv_entry_stats.json").read_text(encoding="utf-8"))
    s = s["passed_grades"]["decomposition"]["within_slope"]
    return {"slope": s["estimate"], "low": s["ci95"][0], "high": s["ci95"][1]}


def expected_from_upv(entry: pd.Series, grade: pd.Series, slope: dict) -> dict:
    """Mathematics minus Business grade gap predicted by the slope inside degrees, and what is missing from it."""
    gap_entry, gap_grade = entry[A] - entry[B], grade[A] - grade[B]
    left = (grade - slope["slope"] * entry).dropna().rank()
    return {"expected_gap": slope["slope"] * gap_entry, "shortfall": gap_grade - slope["slope"] * gap_entry,
            "shortfall_low": gap_grade - slope["high"] * gap_entry, "shortfall_high": gap_grade - slope["low"] * gap_entry,
            "share_kept": gap_grade / (slope["slope"] * gap_entry), "break_even_slope": gap_grade / gap_entry,
            "rank_math": left[A], "rank_business": left[B]}


def field_slope() -> dict:
    """The other slope available for Spain: FIELD's entry coefficient, turned into grade points per entry point.

    FIELD (progress.py, confounders) compares the same field between public universities, with the mean entrance mark of
    the whole branch (five in Spain) at each university, in SDs of those averages.
    """
    coef = json.loads((ROOT / "results" / "progress_stats.json").read_text(encoding="utf-8"))
    coef, p = (coef["confounders"]["within_university"][k]["adm_dev"] for k in ("coef_pre", "p_pre"))
    half = 1.96 * coef / stats.norm.isf(p / 2)  # from the p-value of FIELD's fit, with its conventional OLS errors
    dropout, graduates = load_covariates()
    marks = load_admission()[1]
    d = load().join(dropout.rename("dropout"), on=["univ", "field"])
    d = d.join(graduates.groupby(level=[0, 1]).mean().rename("graduates"), on=["univ", "field"])
    d = d.assign(branch=d["field"].map(RAMA)).join(marks, on=["univ", "branch"]).dropna(subset=["dropout", "graduates", marks.name])
    use, sd = d.groupby("field")[marks.name].mean(), d[marks.name].std()
    return {"rows": len(d), "per_sd": coef, "sd_points": sd, "per_point": coef / sd,
            "low": (coef - half) / sd, "high": (coef + half) / sd,
            "entry_gap_used_by_field": use[A] - use[B]}


def pairs(entry: pd.DataFrame, grade: pd.DataFrame) -> pd.DataFrame:
    """The comparison for every entry course and every graduation course LAGS later."""
    return pd.DataFrame([{"entry_year": y, "grade_year": y + lag, "lag": lag, **compare(entry[y], grade[y + lag]),
                          **expected_from_upv(entry[y], grade[y + lag], upv_slope())}
                         for y in entry.columns for lag in LAGS if y + lag in grade.columns])


def grade_gaps() -> dict:
    """Mathematics minus Business final grade by group of universities and graduation year, with no entrance mark."""
    d = read_table("Nota_Expediente_Grado_Univ", ["univ", "field", "sex", "ind", "period", "value"])
    d = d[(d["sex"] == "Ambos sexos") & (d["ind"] == "Nota media")].assign(year=lambda x: x["period"].str[:4].astype(int))
    out = {}
    for name, univ in {"all": "Total", **GROUPS, "private": "Universidades Privadas"}.items():
        g = d[(d["univ"] == univ) & d["field"].isin([A, B])].pivot(index="year", columns="field", values="value")
        out[name] = {str(y): round(v, 2) for y, v in (g[A] - g[B]).dropna().items()}
    return out


def compare(entry: pd.Series, grade: pd.Series) -> dict:
    """Differences A minus B, before and after a straight line of grade on entry over the fields."""
    d = pd.concat([entry, grade], axis=1, keys=["entry", "grade"]).dropna()
    fit = stats.linregress(d["entry"], d["grade"])
    res = d["grade"] - fit.intercept - fit.slope * d["entry"]
    gap_entry, gap_grade = d.loc[A, "entry"] - d.loc[B, "entry"], d.loc[A, "grade"] - d.loc[B, "grade"]
    half = stats.t.ppf(0.975, len(d) - 2) * fit.stderr
    ends = sorted((gap_grade - (fit.slope + half) * gap_entry, gap_grade - (fit.slope - half) * gap_entry))
    return {"fields": len(d), "entry_math": d.loc[A, "entry"], "entry_business": d.loc[B, "entry"], "entry_gap": gap_entry,
            "grade_math": d.loc[A, "grade"], "grade_business": d.loc[B, "grade"], "grade_gap": gap_grade,
            "slope": fit.slope, "slope_low": fit.slope - half, "slope_high": fit.slope + half, "r": fit.rvalue, "p": fit.pvalue,
            "residual_math": res[A], "residual_business": res[B], "adjusted_gap": res[A] - res[B],
            "adjusted_low": ends[0], "adjusted_high": ends[1]}


def main() -> None:
    entry, grades = entry_marks(), load()
    rows = []
    for name, univ in GROUPS.items():
        g = grades[grades["univ"] == univ].pivot(index="field", columns="year", values="mean")
        for sample, drop in (("all fields", []), ("without health", HEALTH)):
            x = pairs(entry.drop(drop), g.drop(drop))
            x.insert(0, "universities", name)
            x.insert(1, "sample", sample)
            rows.append(x)
    t = pd.concat(rows, ignore_index=True)
    t.to_csv(ROOT / "results" / "spain_entry_grades.csv", index=False, float_format="%.4f")
    main_rows = t[(t["universities"] == "public") & (t["sample"] == "all fields")]
    head = main_rows[(main_rows["entry_year"] == HEADLINE[0]) & (main_rows["grade_year"] == HEADLINE[1])].iloc[0]
    cols = ["entry_gap", "grade_gap", "slope", "r", "residual_math", "residual_business", "adjusted_gap", "expected_gap", "shortfall", "share_kept",
            "break_even_slope", "rank_math", "rank_business"]
    out = {"headline": head.to_dict(), "checks": {}, "grade_gap_by_group": grade_gaps(), "upv_slope": upv_slope(), "field_slope": field_slope()}
    out["shortfall_with_field_slope"] = head["grade_gap"] - out["field_slope"]["per_point"] * head["entry_gap"]
    same_lag = main_rows[main_rows["lag"] == 3].set_index("entry_year")
    out["change_entry_2015_to_2020_lag_3"] = {c: same_lag.loc[2020, c] - same_lag.loc[2015, c]
                                              for c in ("entry_gap", "grade_gap", "expected_gap")}
    out["shortfall_by_reliability"] = {
        str(f): head["grade_gap"] - head["expected_gap"] / f for f in (1.0, 0.8, 0.6)}
    for (u, s), x in t.groupby(["universities", "sample"]):
        out["checks"][f"{u}, {s}"] = {"pairs": len(x), **{c: [x[c].min(), x[c].max()] for c in cols},
                                      "pairs_with_interval_including_zero": int(((x["adjusted_low"] <= 0) & (x["adjusted_high"] >= 0)).sum()),
                                      "pairs_with_slope_p_below_0.05": int((x["p"] < 0.05).sum())}
    (ROOT / "results" / "spain_entry_grades.json").write_text(json.dumps(out, indent=2, default=lambda v: v.item()), encoding="utf-8")
    print(json.dumps(out, indent=1, default=lambda v: v.item()))
    print(main_rows.round(3).drop(columns=["universities", "sample", "fields"]).to_string(index=False))


if __name__ == "__main__":
    main()
