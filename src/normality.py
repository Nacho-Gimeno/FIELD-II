"""FIELD-II, study 1: are within-degree GPAs normally distributed, and does it matter for selection?

Hypotheses, stated before looking at the results:
  H1  Within each degree, first-year GPA is approximately normal.
  H2  If H1 fails, a within-degree z-score rule selects different students from the
      distribution-free within-degree percentile rule.

Why it matters. A z-score standardises any distribution, normal or not. Normality is
needed only to read a z-score as a position: the claim "z > 0.84 is the top 20% of every
degree" holds for every degree only if every degree has the same shape. If shapes differ
(skewness, heavy tails, a floor), equal z cut-offs give unequal selection rates, and the
percentile rule, which needs no distributional assumption, is the correct one.

Data: UCI 697 Portuguese records, the same sample as FIELD (load_data.load_clean).
Note that GPA averages only *approved* units, so it cannot fall below 10/20: the
distribution is left-truncated by construction.

Tests per degree: skewness, excess kurtosis, Shapiro-Wilk, D'Agostino-Pearson,
Anderson-Darling. With n in the hundreds these tests reject small departures, so effect
sizes (skewness, kurtosis) and the selection consequence (H2) are reported alongside p-values.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from load_data import ROOT, load_clean

TOP_SHARE = 0.20
Z_CUT = stats.norm.isf(TOP_SHARE)  # 0.8416
SEED = 42


def per_degree(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for course, g in df.groupby("course"):
        x = g["gpa"].to_numpy()
        z = (x - x.mean()) / x.std(ddof=1)
        ad = stats.anderson(z, dist="norm", method="interpolate")
        rows.append({
            "course": course,
            "n": len(x),
            "mean": x.mean(),
            "sd": x.std(ddof=1),
            "min": x.min(),
            "skewness": stats.skew(x),
            "excess_kurtosis": stats.kurtosis(x),
            "shapiro_W": stats.shapiro(x).statistic,
            "shapiro_p": stats.shapiro(x).pvalue,
            "dagostino_p": stats.normaltest(x).pvalue,
            "anderson_stat": ad.statistic,
            "anderson_p": ad.pvalue,
            # Share of the degree above the normal top-20% z cut-off: 0.20 if the shape is normal.
            "share_above_z_cut": float((z > Z_CUT).mean()),
        })
    out = pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)
    m = len(out)
    out["shapiro_reject_bonferroni"] = out["shapiro_p"] < 0.05 / m
    return out


def selection_comparison(df: pd.DataFrame) -> dict:
    """Pooled top-20% selection under within-degree z-score vs within-degree percentile."""
    rng = np.random.default_rng(SEED)
    jitter = rng.uniform(0, 1e-9, len(df))  # deterministic tie-break
    grp = df.groupby("course")["gpa"]
    z = (df["gpa"] - grp.transform("mean")) / grp.transform("std") + jitter
    pct = grp.rank(pct=True) + jitter
    k = int(round(TOP_SHARE * len(df)))
    sel_z = set(z.nlargest(k).index)
    sel_p = set(pct.nlargest(k).index)
    rates = pd.DataFrame({
        "z_score": df.assign(s=df.index.isin(sel_z)).groupby("course")["s"].mean(),
        "percentile": df.assign(s=df.index.isin(sel_p)).groupby("course")["s"].mean(),
    })
    return {
        "k": k,
        "n_students": len(df),
        "students_selected_by_only_one_rule": len(sel_z ^ sel_p) // 2,
        "jaccard_overlap": len(sel_z & sel_p) / len(sel_z | sel_p),
        "rate_sd_z_score": float(rates["z_score"].std(ddof=0)),
        "rate_sd_percentile": float(rates["percentile"].std(ddof=0)),
        "rate_range_z_score": [float(rates["z_score"].min()), float(rates["z_score"].max())],
        "rate_range_percentile": [float(rates["percentile"].min()), float(rates["percentile"].max())],
        "rates": rates,
    }


def figure(df: pd.DataFrame, table: pd.DataFrame) -> None:
    courses = table["course"].tolist()
    ncol = 4
    nrow = int(np.ceil(len(courses) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3 * ncol, 2.6 * nrow), sharex=True, sharey=True)
    for ax, course in zip(axes.flat, courses):
        x = df.loc[df["course"] == course, "gpa"].to_numpy()
        z = np.sort((x - x.mean()) / x.std(ddof=1))
        q = stats.norm.ppf((np.arange(1, len(z) + 1) - 0.5) / len(z))
        ax.plot(q, z, ".", ms=2, color="#1f4e79")
        ax.plot([-3.5, 3.5], [-3.5, 3.5], color="grey", lw=0.8)
        ax.axhline(Z_CUT, color="#c0392b", lw=0.6, ls="--")
        ax.set_title(f"{course} (n={len(x)})", fontsize=8)
    for ax in list(axes.flat)[len(courses):]:
        ax.axis("off")
    fig.supxlabel("Normal quantile")
    fig.supylabel("Standardised first-year GPA")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"normality_qq.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    df = load_clean()
    table = per_degree(df)
    sel = selection_comparison(df)
    table = table.merge(sel.pop("rates").reset_index(), on="course")
    table.to_csv(ROOT / "results" / "normality_by_degree.csv", index=False)
    figure(df, table)
    stats_out = {
        "n_degrees": len(table),
        "n_degrees_shapiro_reject_bonferroni": int(table["shapiro_reject_bonferroni"].sum()),
        "median_skewness": float(table["skewness"].median()),
        "skewness_range": [float(table["skewness"].min()), float(table["skewness"].max())],
        "median_excess_kurtosis": float(table["excess_kurtosis"].median()),
        "share_above_z_cut_range": [float(table["share_above_z_cut"].min()), float(table["share_above_z_cut"].max())],
        "z_cut": float(Z_CUT),
        **sel,
        "limitations": [
            "One polytechnic, first-year GPA only.",
            "GPA averages approved units only, so it is bounded below at 10/20 by construction.",
            "Normality tests have high power at these sample sizes; effect sizes and the selection comparison carry the conclusion.",
        ],
    }
    (ROOT / "results" / "normality_stats.json").write_text(json.dumps(stats_out, indent=2))
    cols = ["course", "n", "skewness", "excess_kurtosis", "shapiro_p", "share_above_z_cut", "z_score", "percentile"]
    print(table[cols].round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in stats_out.items() if k != "limitations"}, indent=2))


if __name__ == "__main__":
    main()
