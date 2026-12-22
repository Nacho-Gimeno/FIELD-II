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
from progress import read_table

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


def pairs(entry: pd.DataFrame, grade: pd.DataFrame) -> pd.DataFrame:
    """The comparison for every entry course and every graduation course LAGS later."""
    return pd.DataFrame([{"entry_year": y, "grade_year": y + lag, "lag": lag, **compare(entry[y], grade[y + lag])}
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
    cols = ["entry_gap", "grade_gap", "slope", "r", "residual_math", "residual_business", "adjusted_gap"]
    out = {"headline": head.to_dict(), "checks": {}, "grade_gap_by_group": grade_gaps()}
    for (u, s), x in t.groupby(["universities", "sample"]):
        out["checks"][f"{u}, {s}"] = {"pairs": len(x), **{c: [x[c].min(), x[c].max()] for c in cols},
                                      "pairs_with_interval_including_zero": int(((x["adjusted_low"] <= 0) & (x["adjusted_high"] >= 0)).sum()),
                                      "pairs_with_slope_p_below_0.05": int((x["p"] < 0.05).sum())}
    (ROOT / "results" / "spain_entry_grades.json").write_text(json.dumps(out, indent=2, default=lambda v: v.item()), encoding="utf-8")
    print(json.dumps(out, indent=1, default=lambda v: v.item()))
    print(main_rows.round(3).drop(columns=["universities", "sample", "fields"]).to_string(index=False))


if __name__ == "__main__":
    main()
