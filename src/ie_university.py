"""FIELD-II, study 6: does FIELD's result hold inside IE University?

IE University is in the public Ministry tables that FIELD pooled, so the same models can be applied to it
alone and compared with every other university. Six of the 89 "universities" in FIELD are Ministry totals
("Universidades Públicas", "Universidades Privadas", ...). They are excluded here; FIELD is left as submitted.

Questions, fixed before running this script (the table of IE means had already been seen):
  Q1  Within a year, how much of the variation between IE's field means belongs to the field?
  Q2  Does FIELD's shrunk university profile, trained on 2015-2021, predict IE's differences in
      2022-2023 better than assuming that all fields are equal?
  Q3  How much of the variation between individual graduates lies between fields?
  Q4  In a single top-20% ranking by raw grade, how different are the fields' shares?
  Q5  Are IE's differences large or small compared with other universities?

FIELD's 65% refers to differences between field means, not between students. Q3 moves to the level of
students with the published quartiles (SD = IQR / 1.349, FIELD's approximation) and graduate counts.

Limits: Ministry fields group several degrees; the grade tables give no mathematics mark for IE; the marks
of many small fields are not published, which hides part of the differences (Architecture above all); grades are those of graduates; differences are associations, not proof of stricter grading.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsqr

from load_data import ROOT
from ministry import IQR_TO_SD, TOP_SHARE, load
from progress import load_covariates

IE = "IE Universidad"
LAST_TRAIN, SHRINK = 2021, 0.25  # FIELD's temporal split and tuned shrinkage
MIN_FIELDS, MIN_YEARS = 4, 5
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def real_universities(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the Ministry's totals by type of university, which FIELD counted as universities."""
    return df[~df["univ"].str.startswith("Universidades ")]


def pooled_shares(df: pd.DataFrame) -> dict:
    """FIELD's decomposition (progress.decomposition): common field, university-specific field, yearly noise."""
    d = df.assign(uy=df["univ"] + df["year"].astype(str), uf=df["univ"] + "|" + df["field"])
    y = d["mean"].to_numpy()

    def rss(cols):
        X = hstack([csr_matrix((np.ones(len(d)), (np.arange(len(d)), pd.factorize(d[c])[0]))) for c in cols]).tocsr()
        return ((y - X @ lsqr(X, y, atol=1e-10, btol=1e-10, iter_lim=4000)[0]) ** 2).sum()

    a, b, c = rss(["uy"]), rss(["uy", "field"]), rss(["uy", "uf"])
    return {"universities": d["univ"].nunique(), "common_field": (a - b) / a, "university_specific_field": (b - c) / a,
            "any_field": (a - c) / a}


def field_share(d: pd.DataFrame) -> dict:
    """Share of the within-year variation of field means explained by stable field differences."""
    y = d["mean"] - d.groupby("year")["mean"].transform("mean")
    Y, F = (pd.get_dummies(d[c], dtype=float).to_numpy() for c in ("year", "field"))
    full = np.column_stack([Y, F])
    rss = ((d["mean"] - full @ np.linalg.lstsq(full, d["mean"], rcond=None)[0]) ** 2).sum()
    tss = (y ** 2).sum()
    k = np.linalg.matrix_rank(full)
    df1, df2 = k - Y.shape[1], len(d) - k
    f = (tss - rss) / df1 / (rss / df2)
    df0 = len(d) - Y.shape[1]
    return {"share": 1 - rss / tss, "adjusted_share": 1 - (rss / df2) / (tss / df0), "F": f, "p": stats.f.sf(f, df1, df2),
            "df": [int(df1), int(df2)], "n": len(d)}


def individual(d: pd.DataFrame) -> pd.DataFrame:
    """Per university and year: share of individual variance between fields (eta squared) and its F test."""
    d = d.dropna(subset=["q1", "q3", "graduates"])
    d = d[(d["graduates"] > 1) & (d["q3"] > d["q1"])]
    rows = []
    for (u, y), g in d.groupby(["univ", "year"]):
        if len(g) < MIN_FIELDS:
            continue
        n, m, sd = g["graduates"].to_numpy(), g["mean"].to_numpy(), ((g["q3"] - g["q1"]) / IQR_TO_SD).to_numpy()
        ssb = (n * (m - np.average(m, weights=n)) ** 2).sum()
        ssw = ((n - 1) * sd ** 2).sum()
        k, N = len(g), n.sum()
        f = ssb / (k - 1) / (ssw / (N - k))
        rows.append({"univ": u, "year": y, "fields": k, "graduates": N, "eta2": ssb / (ssb + ssw),
                     "omega2": (ssb - (k - 1) * ssw / (N - k)) / (ssb + ssw + ssw / (N - k)),
                     "p": stats.f.sf(f, k - 1, N - k), "within_sd": (ssw / (N - k)) ** 0.5})
    return pd.DataFrame(rows)


def prediction(df: pd.DataFrame) -> pd.DataFrame:
    """2022-23 deviations from the university-year mean, predicted from 2015-2021."""
    d = df[df.groupby(["univ", "year"])["field"].transform("size") >= 2].copy()
    d["dev"] = d["mean"] - d.groupby(["univ", "year"])["mean"].transform("mean")
    tr, te = d[d["year"] <= LAST_TRAIN], d[d["year"] > LAST_TRAIN].copy()
    common = tr.groupby("field")["dev"].mean()
    spec = (tr["dev"] - tr["field"].map(common)).groupby([tr["univ"], tr["field"]]).agg(["mean", "size"])
    spec = (spec["mean"] * spec["size"] / (spec["size"] + SHRINK)).rename("spec")
    te = te.join(spec, on=["univ", "field"])
    te["seen"] = te["spec"].notna()
    te["equal"], te["common"] = 0.0, te["field"].map(common)
    te["profile"] = te["common"] + te["spec"].fillna(0)
    for c in ("common", "profile"):  # predictions also sum to zero over the fields taught that year
        te[c] -= te.groupby(["univ", "year"])[c].transform("mean")
    return te


def top_shares(d: pd.DataFrame) -> pd.DataFrame:
    """FIELD's selection simulation, weighted by graduates: share of each field above the common cutoff."""
    d = d.dropna(subset=["q1", "q3", "graduates"])
    d = d[(d["q3"] > d["q1"]) & (d["graduates"] > 0)]
    rows = []
    for _, g in d.groupby("year"):
        mu, sd, w = g["mean"], (g["q3"] - g["q1"]) / IQR_TO_SD, g["graduates"] / g["graduates"].sum()
        cut = brentq(lambda c: (w * stats.norm.sf(c, mu, sd)).sum() - TOP_SHARE, 0, 15)
        rows.append(g[["field", "year", "graduates"]].assign(share=stats.norm.sf(cut, mu, sd)))
    return pd.concat(rows)


def rmse(e) -> float:
    return float(np.sqrt(np.mean(np.square(e))))


def figure(ie: pd.DataFrame, sel: pd.DataFrame, comp: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for f, g in ie.groupby("field"):
        if len(g) >= 3:
            ax[0].plot(g["year"], g["mean"], marker="o", ms=3, label=f)
    ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_ylabel("Mean final grade of graduates")
    ax[0].set_xlabel("Academic year (start)")
    s = sel.sort_values("share")
    ax[1].barh(s["field"], 100 * s["share"], color="#2a6f97")
    ax[1].axvline(100 * TOP_SHARE, color="grey", ls="--", lw=0.8)
    ax[1].set_xlabel("% of the field in IE's top 20% (simulated, 2021-2023)")
    ax[2].hist(comp["sd_field_means"], bins=20, color="#c9d6df")
    ax[2].axvline(comp.loc[IE, "sd_field_means"], color="#b5532a")
    ax[2].set_xlabel("SD of field means within a year (line: IE)")
    ax[2].set_ylabel("Universities")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"ie_university.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    raw = load()
    df = real_universities(raw)
    grads = load_covariates()[1]
    d = df.join(grads, on=["univ", "field", "year"])
    ie = d[d["univ"] == IE].sort_values(["field", "year"])
    repeated = ie[ie.groupby("field")["year"].transform("size") >= 2]
    out = {"Q1_ie": field_share(repeated), "Q1_fields_left_out": sorted(set(ie["field"]) - set(repeated["field"])),
           "Q1_all_universities": pooled_shares(df), "Q1_as_in_FIELD_with_ministry_totals": pooled_shares(raw)}

    te = prediction(df)
    t = te[te["univ"] == IE]
    # One row (Architecture 2022) carries about half of the squared differences: repeat without it.
    na = prediction(df[~((df["univ"] == IE) & (df["field"] == "Architecture"))])
    na = na[na["univ"] == IE]
    out["Q2"] = {"n_ie": len(t), "n_ie_seen_in_training": int(t["seen"].sum()),
                 "architecture_share_of_squared_deviations": (t.loc[t["field"] == "Architecture", "dev"] ** 2).sum() / (t["dev"] ** 2).sum(),
                 "ie_rmse_without_architecture": {c: rmse(na["dev"] - na[c]) for c in ("equal", "common", "profile")}, "ie_rmse_without_architecture_seen_in_training": {
                     c: rmse((na["dev"] - na[c])[na["seen"]]) for c in ("equal", "common", "profile")},
                 "ie_rmse": {c: rmse(t["dev"] - t[c]) for c in ("equal", "common", "profile")},
                 "ie_rmse_fields_seen_in_training": {c: rmse((t["dev"] - t[c])[t["seen"]]) for c in ("equal", "common", "profile")},
                 "ie_correlation": {c: float(np.corrcoef(t["dev"], t[c])[0, 1]) for c in ("common", "profile")},
                 "all_rmse": {c: rmse(te["dev"] - te[c]) for c in ("equal", "common", "profile")}}

    ind = individual(d)
    i = ind[ind["univ"] == IE]
    by = ind.groupby("univ")[["eta2", "omega2"]].mean()
    out["Q3"] = {"ie_by_year": i.drop(columns="univ").to_dict("records"), "ie_mean_eta2": by.loc[IE, "eta2"],
                 "ie_mean_omega2": by.loc[IE, "omega2"], "all_median_eta2": by["eta2"].median(),
                 "all_iqr_eta2": by["eta2"].quantile([0.25, 0.75]).tolist(), "universities": len(by),
                 "share_university_years_p_below_0.001": (ind["p"] < 0.001).mean()}

    s = top_shares(ie[ie["year"] >= 2021])
    sel = s.groupby("field").apply(lambda x: pd.Series({"share": np.average(x["share"], weights=x["graduates"]),
                                   "min": x["share"].min(), "max": x["share"].max(), "years": len(x),
                                   "graduates": x["graduates"].sum()}), include_groups=False).reset_index()
    sel.to_csv(ROOT / "results" / "ie_selection_by_field.csv", index=False, float_format="%.4f")

    rows = {}
    for u, g in df.groupby("univ"):
        g = g[g.groupby("year")["field"].transform("size") >= MIN_FIELDS]
        if g["year"].nunique() >= MIN_YEARS:
            r = g.groupby("year")["mean"].agg(["std", lambda x: x.max() - x.min()])
            rows[u] = {"sd_field_means": r["std"].mean(), "range": r.iloc[:, 1].mean(),
                       "field_share": field_share(g)["adjusted_share"], "fields": g["field"].nunique()}
    comp = pd.DataFrame(rows).T
    comp.join(by).to_csv(ROOT / "results" / "ie_vs_universities.csv", float_format="%.4f")
    # Same fields only: the spread elsewhere among the fields that IE teaches.
    same = df[df["field"].isin(ie["field"].unique()) & (df["year"] >= 2021)]
    ss = same.groupby(["univ", "year"])["mean"].agg(["std", "size"])
    ss = ss[ss["size"] >= MIN_FIELDS].groupby("univ")["std"].mean()
    out["Q5"] = {"universities": len(comp), "ie_sd": comp.loc[IE, "sd_field_means"], "median_sd": comp["sd_field_means"].median(),
                 "ie_rank_from_most_unequal": int(comp["sd_field_means"].rank(ascending=False)[IE]),
                 "ie_field_share": comp.loc[IE, "field_share"], "median_field_share": comp["field_share"].median(),
                 "ie_field_share_rank": int(comp["field_share"].rank(ascending=False)[IE]),
                 "ie_sd_2022_with_and_without_architecture": [
                     ie.loc[ie["year"] == 2022, "mean"].std(),
                     ie.loc[(ie["year"] == 2022) & (ie["field"] != "Architecture"), "mean"].std()],
                 "same_fields_2021_on": {"universities": len(ss), "ie_sd": ss[IE], "median_sd": ss.median(),
                                         "ie_rank_from_most_unequal": int(ss.rank(ascending=False)[IE])}}
    (ROOT / "results" / "ie_university_stats.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    figure(ie, sel, comp)
    print(json.dumps(out, indent=1, default=lambda x: float(x)))
    print(sel.round(3).to_string())
    print(t[["field", "year", "dev", "common", "profile", "seen"]].round(3).to_string())


if __name__ == "__main__":
    main()
