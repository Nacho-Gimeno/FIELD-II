"""FIELD-II, study 7: how much weaker would a programme's intake have to be to explain its lower grades?

Programme means cannot separate strict grading from student level. This study does not separate them either.
It turns the doubt into a number that can be judged: the difference in prior level, in standard deviations
(SDs), that would produce a given gap in mean grade with no difference in grading at all.

Model, inside every programme:  grade = programme effect + r * s * z + error
  s  SD of grades within a programme
  z  prior level in SDs, on one scale whatever the school system (IB, A-levels, national exams...)
  r  correlation between prior level and grade within a programme
A gap g then needs a difference in prior level of  D = share * g / (r * s),  share = 1 (all) or 0.5 (half).

Unfavourable case: school results measure level with error. If a part f (reliability) of their variance is
real level, the correlation with real level is r / sqrt(f), so the difference needed is smaller. At the
limit r = 1, D cannot be less than share * g / s. That floor needs the same slope and SD in every programme: if
the slope between programmes is steeper than inside them, or the low programme has a larger SD, D can be smaller.

Contrary result, fixed before running it: a needed difference that is ordinary between degrees. The yardstick
is UPV (study 3), one university of a different kind: the share of its degrees whose mean entrance mark is at least D
SDs below the mean of the others. If 10% or more are, the gap can be all level.
Stopping rule, also fixed before: if the answer to that question changes with the assumptions, the result depends on
them and must be reported as such. A second rule (D changing more than threefold) was dropped after review: the
ratio is 1 / r of UPV, known from study 3, so it could not come out otherwise. The ratio is still reported.
The study is exploratory. The gap is taken as exact; the mean of a small programme also carries sampling error.

What prior level does not explain is not proof of strict grading: subject difficulty, effort and type of
assessment are in it too. The model assumes one linear slope and one SD for all programmes.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from load_data import ROOT

ORDINARY = 0.10  # share of UPV degrees that makes a difference "ordinary"
GAPS = (0.25, 0.5, 0.75, 1.0, 1.5)  # generic gaps in mean grade, in within-programme SDs
RELIABILITIES = (1.0, 0.8, 0.6)
TRUE_R = (0.7, 0.8, 0.9, 1.0)  # direct assumptions about the correlation with real level
# Published correlations between school results and first-year university grades, each read in the source.
IB = {"key": "ib", "r": 0.60, "what": "School GPA of 113 IB graduates at a Dutch university college",
      "source": "Vulperhorst et al. (2018), Table 3, https://doi.org/10.1080/02602938.2017.1353586"}
# Not used in the calculation: it refers to all applicants, whose SDs are larger than those inside a programme.
A_LEVELS = {"key": "a_levels", "r": 0.809, "ci95": [0.501, 0.935],
            "what": "A-levels, UK medical students: estimated true correlation across all applicants",
            "source": "McManus et al. (2013), abstract, https://doi.org/10.1186/1741-7015-11-243"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def true_correlation(r, reliability):
    """Correlation of grades with real level, from the one with a measure of that reliability (at most 1)."""
    return np.minimum(np.asarray(r) / np.sqrt(reliability), 1.0)


def sampling_margin(r, n: int):
    """Half-width (95%) of D from the chance part of the mean of n students, given their prior level."""
    return 1.96 * np.sqrt(1 - np.asarray(r) ** 2) / (np.asarray(r) * np.sqrt(n))


def needed_difference(gap_sd, r, share=1.0):
    """Difference in prior level (SDs) that produces a share of a gap given in within-programme SDs of grades."""
    return share * np.asarray(gap_sd) / np.asarray(r)


def shortfalls(degrees: pd.DataFrame, within_sd: float, reliability: float = 1.0) -> np.ndarray:
    """How far each degree's mean entrance mark is below the mean of the other degrees, in within-degree SDs.

    With reliability f, the SD of real level is sqrt(f) times the observed one, so real differences are larger in SDs.
    """
    m = degrees["entry"].to_numpy()
    others = (m.sum() - m) / (len(m) - 1)
    return (others - m) / (within_sd * np.sqrt(reliability))


def share_at_least(short: np.ndarray, needed) -> np.ndarray:
    return (np.asarray(short)[:, None] >= np.atleast_1d(needed)[None, :]).mean(0)


def upv_reference(name: str = "passed_grades") -> dict:
    """Within-degree correlation and SDs at UPV, recovered from the published output of study 3."""
    deg = pd.read_csv(ROOT / "results" / f"upv_degrees_{name}.csv")
    stats = json.loads((ROOT / "results" / "upv_entry_stats.json").read_text(encoding="utf-8"))[name]["decomposition"]
    e = {k: v["estimate"] for k, v in stats.items()}
    between = np.average((deg["gpa"] - np.average(deg["gpa"], weights=deg["n"])) ** 2, weights=deg["n"])
    share = e["share_variance_between_degrees"]
    grade_sd = np.sqrt(between * (1 - share) / share)
    return {"r": e["within_correlation"], "grade_sd": grade_sd,
            "entry_sd": e["within_correlation"] * grade_sd / e["within_slope"], "degrees": deg}


def scenarios(r_upv: float) -> pd.DataFrame:
    """Every assumption about the correlation with prior level, from the most favourable to the least."""
    rows = []
    for key, r in (("upv", r_upv), (IB["key"], IB["r"])):
        for f in RELIABILITIES:
            rows.append({"reference": key, "reliability": f, "r": float(true_correlation(r, f))})
    rows += [{"reference": "assumed", "reliability": np.nan, "r": r} for r in TRUE_R]
    return pd.DataFrame(rows).sort_values("r", ignore_index=True)


def bound(gap_sd: float, upv: dict) -> pd.DataFrame:
    """Needed differences for one gap, and the share of UPV degrees that far below the others.

    The share is given with the entrance mark taken as exact (low) and with reliability 0.6 (high).
    """
    t = scenarios(upv["r"])
    for name, share in (("all", 1.0), ("half", 0.5)):
        t[f"needed_{name}"] = needed_difference(gap_sd, t["r"], share)
        for lab, f in (("low", 1.0), ("high", min(RELIABILITIES))):
            t[f"upv_share_{name}_{lab}"] = share_at_least(shortfalls(upv["degrees"], upv["entry_sd"], f), t[f"needed_{name}"])
    return t


def verdict(t: pd.DataFrame, name: str = "all") -> dict:
    """The rules in the docstring."""
    d, lo, hi = t[f"needed_{name}"], t[f"upv_share_{name}_low"], t[f"upv_share_{name}_high"]
    ratio = d.max() / d.min()
    flips = bool((hi >= ORDINARY).any() and (lo < ORDINARY).any())
    return {"needed_min": d.min(), "needed_max": d.max(), "ratio": ratio, "ordinary_in_some_scenario": bool((hi >= ORDINARY).any()),
            "ordinary_in_all_scenarios": bool((lo >= ORDINARY).all()), "depends_on_assumptions": flips}


def figure(upv: dict) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    r = np.linspace(0.2, 1, 200)
    for g, c in zip(GAPS, plt.cm.viridis(np.linspace(0, 0.85, len(GAPS)))):
        ax[0].plot(r, needed_difference(g, r), color=c, label=f"{g:g}")
    marks = {"UPV": upv["r"], "IB": IB["r"]}
    for lab, x in marks.items():
        ax[0].axvline(x, color="grey", lw=0.6, ls=":")
        ax[0].text(x, 5.95, lab, rotation=90, va="top", ha="right", fontsize=7, color="dimgrey")
    ax[0].set(ylim=(0, 6), xlabel="Correlation between prior level and grade within a programme",
              ylabel="Prior-level difference needed (SDs)")
    ax[0].legend(title="Gap in mean grade\n(within-programme SDs)", fontsize=7, title_fontsize=7, loc="center right")
    x = np.linspace(0, 3, 301)
    for f, ls in ((1.0, "-"), (0.6, "--")):
        ax[1].plot(x, 100 * share_at_least(shortfalls(upv["degrees"], upv["entry_sd"], f), x), ls, color="#2a6f97",
                   label=f"entrance mark with reliability {f:g}")
    ax[1].axhline(100 * ORDINARY, color="#b5532a", lw=0.8)
    ax[1].set(xlabel="Distance below the mean of the other degrees (SDs)", ylabel="% of UPV degrees at least that far below")
    ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"level_bound.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    upv = upv_reference()
    t = pd.concat([bound(g, upv).assign(gap_sd=g) for g in GAPS])
    t.to_csv(ROOT / "results" / "level_bound.csv", index=False, float_format="%.4f")
    short = shortfalls(upv["degrees"], upv["entry_sd"])
    out = {"upv": {"r": upv["r"], "grade_sd": upv["grade_sd"], "entry_sd_points_0_14": upv["entry_sd"], "degrees": len(short),
                   "share_of_degrees_below_others_by": {str(x): float(share_at_least(short, x)[0]) for x in (0.25, 0.5, 0.75, 1.0, 1.5)},
                   "largest_shortfall": short.max()},
           "published": [IB, A_LEVELS], "ordinary_share": ORDINARY,
           "by_gap": {str(g): {n: verdict(t[t["gap_sd"] == g], n) for n in ("all", "half")} for g in GAPS}}
    (ROOT / "results" / "level_bound_stats.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    figure(upv)
    print(json.dumps(out, indent=1, default=lambda x: round(float(x), 3)))
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
