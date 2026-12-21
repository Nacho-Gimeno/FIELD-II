"""FIELD-II, study 2: how do selection rules behave when the true ranking is known?

FIELD compared raw GPA with within-degree percentiles on records where true ability is unknown.
Here universities are simulated, so the students who should be selected are known. The rules are:
raw GPA; discipline factors (Spanish correction factors: x1.17 engineering/architecture, x1.11
sciences, x1.05 health); rank, GPA minus mean and z-score within the programme; the Aalto academic
index (credits x GPA / semesters); and adjusted GPA from course grades (Caulkins et al. 1996,
one step, and iterated to convergence).

Hypotheses:
  H1  Every rule reduces the gap in access between programmes relative to raw GPA.
  H2  The rules differ in how well they select the truly strongest students.
  H3  Rank-based rules lose accuracy for small programmes (10-20 students).

Design, version 2. Version 1 used programme abilities and leniencies that we chose by hand, the same
spread in every programme, and almost no variation in semesters; its results depended on those
choices. After seeing them we changed the design, so this study is exploratory:
  - each simulated university draws 11 fields at random, with the grade effects FIELD estimated for
    Spanish universities (results/spain_field_effects.csv);
  - FIELD cannot tell how much of an effect is grading and how much is ability, so four scenarios
    cover the possibilities: all grading, all ability, a random mix of both, and no effect;
  - the spread of ability differs between programmes;
  - students who fail any course need an extra semester, which gives the Aalto index something to use.
The Portuguese records (UCI 697) follow ranking_rules.py: select on first-semester grades, evaluate
on the second semester. Adjusted GPA cannot be computed there; study 4 tests it on real grades.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from load_data import ROOT
from ranking_rules import load as load_portugal

SEED = 42
TOP_SHARE = 0.20
FACTORS = {"Ingeniería y Arquitectura": 1.17, "Ciencias": 1.11, "Ciencias de la Salud": 1.05}

RULES = [  # (key, label, which proposal, data the institution needs)
    ("raw", "Raw GPA", "current rule", "GPA"),
    ("factor", "Discipline factor", "Spanish correction factors", "GPA, branch of programme"),
    ("rank", "Rank within programme r/(n+1)", "within programme", "class rank, class size"),
    ("rank_n", "Rank within programme r/n", "within programme", "class rank, class size"),
    ("minus_mean", "GPA minus programme mean", "FIELD adjusted mark", "GPA, programme mean"),
    ("zscore", "Within-programme z-score", "added", "GPA, programme mean and SD"),
    ("aalto", "Aalto academic index within programme", "Aalto University", "GPA, credits, semesters"),
    ("adj_add", "Adjusted GPA, additive (Caulkins)", "Caulkins et al. 1996", "all course grades"),
    ("adj_mult", "Adjusted GPA, multiplicative (Caulkins)", "Caulkins et al. 1996", "all course grades"),
    ("adj_iter", "Adjusted GPA, iterated (calibrated)", "Caulkins et al. 1996", "all course grades"),
]
LABEL = {k: lab for k, lab, *_ in RULES}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


# ----------------------------------------------------------------------------- rules
def within(score: pd.Series, group: pd.Series, how: str) -> pd.Series:
    g = score.groupby(group)
    if how == "rank":
        return g.rank(method="average") / (g.transform("size") + 1)
    if how == "rank_n":
        return g.rank(method="average", pct=True)
    if how == "minus_mean":
        return score - g.transform("mean")
    if how == "zscore":
        return (score - g.transform("mean")) / g.transform("std")
    raise ValueError(how)


def adjusted_gpa(grades: pd.DataFrame, gpa: pd.Series, how: str, iters: int = 200) -> pd.Series:
    """Course-difficulty adjustments. grades: student, course, grade, credits."""
    s = grades["student"].to_numpy()
    c = grades["course"].to_numpy()
    y = grades["grade"].to_numpy()
    w = grades["credits"].to_numpy()
    nc = c.max() + 1
    cnt = np.bincount(c, minlength=nc)
    g_i = gpa.to_numpy()[s]
    if how == "add":  # difficulty = average (student GPA - grade) in the course
        d = np.bincount(c, g_i - y, nc) / cnt
        adj = y + d[c]
    elif how == "mult":  # ratio = average student GPA / average grade in the course
        ratio = (np.bincount(c, g_i, nc) / cnt) / (np.bincount(c, y, nc) / cnt)
        adj = y * ratio[c]
    elif how == "iter":  # grade = ability_i + easiness_c, solved by alternating means
        ns = s.max() + 1
        beta = np.zeros(nc)
        for _ in range(iters):
            theta = np.bincount(s, w * (y - beta[c]), ns) / np.bincount(s, w, ns)
            beta = np.bincount(c, y - theta[s], nc) / cnt
            beta -= beta.mean()
        return pd.Series(theta, index=gpa.index)
    else:
        raise ValueError(how)
    num = np.bincount(s, w * adj, len(gpa))
    return pd.Series(num / np.bincount(s, w, len(gpa)), index=gpa.index)


def top_k(score: pd.Series, k: int, rng: np.random.Generator) -> np.ndarray:
    jitter = rng.random(len(score)) * 1e-9
    out = np.zeros(len(score), bool)
    out[np.argsort(-(score.to_numpy() + jitter))[:k]] = True
    return out


# ----------------------------------------------------------------------------- A. simulation
SIZES = (20, 25, 40, 50, 60, 90, 90, 110, 120, 150, 280)  # the first one is the focus programme
FIELD_EFFECTS = pd.read_csv(ROOT / "results" / "spain_field_effects.csv", index_col=0)["effect"]
BRANCH = {**dict.fromkeys(["Architecture", "Engineering", "Computer science", "Agriculture"], "Ingeniería y Arquitectura"),
          **dict.fromkeys(["Physical sciences", "Mathematics & statistics", "Life sciences"], "Ciencias"),
          **dict.fromkeys(["Medicine", "Nursing", "Other health", "Veterinary", "Psychology"], "Ciencias de la Salud")}
SCENARIOS = {
    "both": "ability and grading differ",
    "grading_only": "only grading differs",
    "ability_only": "only ability differs",
    "none": "no differences",
}


def simulate(scenario: str, rng: np.random.Generator, focus_size: int = 20, own: int = 16, shared: int = 4,
             section: int = 40, noise_sd: float = 0.75, course_sd: float = 0.25):
    """One synthetic university. Returns students (programme, branch, truth, GPA, credits, semesters) and grades."""
    names = rng.choice(FIELD_EFFECTS.index.to_numpy(), len(SIZES), replace=False)
    effect = FIELD_EFFECTS[names].to_numpy()
    ability = {"both": rng.normal(0, FIELD_EFFECTS.std(), len(SIZES)), "grading_only": 0 * effect,
               "ability_only": effect, "none": 0 * effect}[scenario]
    leniency = 0 * effect if scenario == "none" else effect - ability  # observed gap = FIELD's effect
    spread = rng.uniform(0.5, 1.0, len(SIZES))
    size = np.array((focus_size,) + SIZES[1:])
    prog = np.repeat(np.arange(len(SIZES)), size)
    stud = pd.DataFrame({"programme": prog, "branch": [BRANCH.get(names[k], "other") for k in prog],
                         "truth": 7.3 + ability[prog] + rng.normal(0, 1, len(prog)) * spread[prog]})
    n = len(stud)
    rows, ncourse = [], 0
    for k in range(len(SIZES)):
        members = np.flatnonzero(prog == k)
        for _ in range(own):
            beta = leniency[k] + rng.normal(0, course_sd)
            credits = rng.choice([3.0, 6.0], p=[0.3, 0.7])
            rows.append((members, ncourse, beta, credits))
            ncourse += 1
    for _ in range(shared):
        for members in np.array_split(rng.permutation(n), max(1, round(n / section))):
            rows.append((members, ncourse, rng.normal(0, course_sd), 3.0))
            ncourse += 1
    s = np.concatenate([m for m, *_ in rows])
    c = np.concatenate([np.full(len(m), k) for m, k, *_ in rows])
    beta = np.concatenate([np.full(len(m), b) for m, _, b, _ in rows])
    w = np.concatenate([np.full(len(m), cr) for m, _, _, cr in rows])
    y = np.clip(stud["truth"].to_numpy()[s] + beta + rng.normal(0, noise_sd, len(s)), 0, 10).round(1)
    grades = pd.DataFrame({"student": s, "course": c, "grade": y, "credits": w})
    stud["gpa"] = np.bincount(s, w * y, n) / np.bincount(s, w, n)
    passed = np.bincount(s, w * (y >= 5), n)
    failed = np.bincount(s, w * (y < 5), n)
    stud["credits"] = passed
    stud["semesters"] = 4 + (failed > 0)  # students who failed a course need an extra semester
    return stud, grades


def scores(stud: pd.DataFrame, grades: pd.DataFrame | None) -> pd.DataFrame:
    p = stud["programme"]
    out = {
        "raw": stud["gpa"],
        "factor": stud["gpa"] * stud["branch"].map(FACTORS).fillna(1.0),
        "rank": within(stud["gpa"], p, "rank"),
        "rank_n": within(stud["gpa"], p, "rank_n"),
        "minus_mean": within(stud["gpa"], p, "minus_mean"),
        "zscore": within(stud["gpa"], p, "zscore"),
        "aalto": within(stud["credits"] * stud["gpa"] / stud["semesters"], p, "rank"),
    }
    if grades is not None:
        for key, how in [("adj_add", "add"), ("adj_mult", "mult"), ("adj_iter", "iter")]:
            out[key] = adjusted_gpa(grades, stud["gpa"], how)
    return pd.DataFrame(out)


def evaluate_sim(stud, sc, rng, focus=0):
    k = int(round(TOP_SHARE * len(stud)))
    true_sel = top_k(stud["truth"], k, rng)
    p = stud["programme"].to_numpy()
    true_rate = pd.Series(true_sel).groupby(p).mean()
    size = pd.Series(p).value_counts().reindex(true_rate.index)
    rows = []
    for rule in sc.columns:
        sel = top_k(sc[rule], k, rng)
        rate = pd.Series(sel).groupby(p).mean()
        err = rate - true_rate
        rows.append({"rule": rule, "precision": (sel & true_sel).sum() / k,
                     "rate_mae": float(np.average(err.abs(), weights=size)),
                     "focus_rate_error": float(err[focus]),
                     "focus_count_error": float(err[focus] * size[focus])})
    return rows


def run_cell(args) -> list[dict]:
    """One scenario and focus-programme size; its own seed, so cells can run in parallel."""
    scen, m, reps, seed = args
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(reps):
        stud, grades = simulate(scen, rng, focus_size=m)
        extra = float((stud["semesters"] > 4).mean())
        for row in evaluate_sim(stud, scores(stud, grades), rng):
            rows.append({"scenario": scen, "focus_size": m, "rep": r, "extra_semester": extra, **row})
    return rows


def simulation_study(reps: int = 200) -> pd.DataFrame:
    cells = [(s, 20) for s in SCENARIOS] + [(s, m) for s in ("grading_only", "both") for m in (10, 40, 80)]
    jobs = [(s, m, reps, SEED + i) for i, (s, m) in enumerate(cells)]
    with ProcessPoolExecutor(max_workers=5) as ex:
        return pd.DataFrame([row for part in ex.map(run_cell, jobs) for row in part])


# ----------------------------------------------------------------------------- B. Portugal (FIELD design)
BRANCH_BY_CODE = {33: "Ingeniería y Arquitectura", 171: "Artes y Humanidades", 9003: "Ingeniería y Arquitectura",
                  9070: "Artes y Humanidades", 9085: "Ciencias de la Salud", 9119: "Ingeniería y Arquitectura",
                  9130: "Ciencias", 9500: "Ciencias de la Salud", 9556: "Ciencias de la Salud"}


def portugal_scores(df: pd.DataFrame, sem: int) -> pd.DataFrame:
    stud = pd.DataFrame({
        "programme": df["course"], "gpa": df[f"grade_{sem}"],
        "branch": df["course_code"].map(BRANCH_BY_CODE).fillna("Ciencias Sociales y Jurídicas"),
        "credits": df[f"approved_{sem}"], "semesters": 1,
    })
    return scores(stud, None)


def portugal_evaluate(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    s1, s2 = portugal_scores(df, 1), portugal_scores(df, 2)
    future_z = s2["zscore"].to_numpy()
    k = int(round(TOP_SHARE * len(df)))
    rows = {}
    for rule in s1.columns:
        sel = top_k(s1[rule], k, rng)
        rate = pd.Series(sel).groupby(df["course"].to_numpy()).mean()
        rows[rule] = {"future_raw_grade": df["grade_2"].to_numpy()[sel].mean(),
                      "future_within_degree_z": future_z[sel].mean(),
                      "entry_admission_z": df["admission_grade"].to_numpy()[sel].mean(),
                      "sd_selection_rate": rate.std(ddof=0),
                      "min_rate": rate.min(), "max_rate": rate.max()}
    return pd.DataFrame(rows).T


def portugal_study(n_boot: int = 200) -> pd.DataFrame:
    df = load_portugal()
    rng = np.random.default_rng(SEED + 2)
    point = portugal_evaluate(df, rng)
    reps = [portugal_evaluate(df.sample(len(df), replace=True, random_state=int(rng.integers(1e9)))
                              .reset_index(drop=True), rng) for _ in range(n_boot)]
    stack = pd.concat(reps, keys=range(n_boot))
    lo = stack.groupby(level=1).quantile(0.025).add_suffix("_lo")
    hi = stack.groupby(level=1).quantile(0.975).add_suffix("_hi")
    return point.join(lo).join(hi)


# ----------------------------------------------------------------------------- output
def figure(sim: pd.DataFrame, small: pd.DataFrame) -> None:
    order = [k for k, *_ in RULES]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    piv = sim.groupby(["rule", "scenario"])["precision"].mean().unstack().reindex(order)
    for scen, mk in zip(SCENARIOS, "osD^"):
        axes[0].plot(piv[scen], range(len(order)), mk, label=SCENARIOS[scen], ms=5)
    axes[0].set_yticks(range(len(order)), [LABEL[k] for k in order])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Precision: share of selected who are truly in the top 20%")
    axes[0].legend(fontsize=7, frameon=False)
    g = small[small["scenario"] == "grading_only"]
    err = g.groupby(["focus_size", "rule"])["focus_count_error"].apply(lambda e: np.sqrt((e ** 2).mean()))
    for rule in ["raw", "factor", "rank", "minus_mean", "zscore", "adj_iter"]:
        axes[1].plot(err.xs(rule, level="rule"), marker="o", ms=3, label=LABEL[rule])
    axes[1].set_title("Only grading differs", fontsize=9)
    axes[1].set_xscale("log")
    axes[1].set_xticks([10, 20, 40, 80], ["10", "20", "40", "80"])
    axes[1].xaxis.set_minor_formatter(plt.NullFormatter())
    axes[1].set_xlabel("Size of the small programme (students)")
    axes[1].set_ylabel("RMS error in its number of places")
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"selection_rules.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    allsim = simulation_study()
    sim = allsim[allsim["focus_size"] == 20]
    small = allsim[allsim["scenario"].isin(["grading_only", "both"])]
    portugal = portugal_study()
    agg = sim.groupby(["scenario", "rule"])[["precision", "rate_mae"]].agg(["mean", "sem"]).unstack("scenario")
    agg.columns = ["_".join(c) for c in agg.columns]
    agg.to_csv(ROOT / "results" / "selection_rules_simulation.csv", float_format="%.5f")
    small_agg = small.groupby(["scenario", "focus_size", "rule"])["focus_count_error"].agg(
        bias="mean", sd="std", rmse=lambda e: np.sqrt((e ** 2).mean())).unstack("focus_size")
    small_agg.to_csv(ROOT / "results" / "selection_rules_small_programme.csv")
    portugal.to_csv(ROOT / "results" / "selection_rules_portugal.csv")
    figure(sim, small)
    prec = sim.groupby(["scenario", "rule"])["precision"].mean().unstack("scenario")
    out = {
        "rules": [{"key": k, "label": lab, "source": src, "data_needed": d} for k, lab, src, d in RULES],
        "precision": prec.round(4).to_dict(),
        "worst_case_precision": prec.min(axis=1).round(4).to_dict(),
        "share_with_extra_semester": round(float(sim["extra_semester"].mean()), 3),
        "portugal_sd_selection_rate": portugal["sd_selection_rate"].round(4).to_dict(),
        "settings": {"reps": int(sim["rep"].max() + 1), "top_share": TOP_SHARE, "seed": SEED},
        "limitations": [
            "Exploratory: the design was changed after seeing the results of version 1.",
            "Precision depends on the simulated grading model (additive leniency, 4 of 20 courses shared).",
            "Holistic criteria other than the Aalto index (languages, motivation) cannot be evaluated with data.",
            "Fields are mapped to Spanish branches by us; the factor results depend on that mapping.",
        ],
    }
    (ROOT / "results" / "selection_rules_stats.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                                                 encoding="utf-8")
    pd.set_option("display.width", 200)
    print(prec.round(3).to_string(), sim.groupby(["scenario", "rule"])["precision"].sem().max())
    print(small_agg.round(2).to_string())
    print(portugal.iloc[:, :6].round(3).to_string())
    print("extra semester", out["share_with_extra_semester"])


if __name__ == "__main__":
    main()
