"""FIELD-II, study 5: if only programme means are known, when should they be subtracted from GPA?

Calibrated GPA needs courses shared between programmes. Many universities have none and know only
each student's GPA and the mean of each programme. Two simple rules are then available: raw GPA,
which attributes every difference between programme means to ability, and GPA minus programme mean,
which attributes every difference to grading. The truth is in between. Let s be the grading share:
the share of the differences between programme means that comes from grading.

Hypotheses, written before running the simulation:
  H1  The break-even point is close to s = 0.5 when programmes are large.
  H2  It is above 0.5 when programmes are small or differences are small, because the mean of a
      small programme is noisy and subtracting it adds that noise.
  H3  The cost of choosing the wrong rule grows with the size of the differences.
  H4  Subtracting half of the programme mean is never the worst of the three rules.
  H5  In the US records of study 4, s is below 0.5, which would explain why raw GPA won there. (The
      result of study 4 was known when this was written; the value of s was not computed.)

Added after seeing the results: the break-even point of subtracting half of the mean (vs raw GPA).

Simulation: 11 programmes; within-programme ability has SD 1 on average (0.7 to 1.3), so differences
between programmes are expressed in within-programme SDs; GPA adds a small error (SD 0.22, i.e.
about 20 courses). Top 20% selected; precision = share of the selected truly in the top 20%.
  proportional: ability = (1 - s) x difference, leniency = s x difference, in every programme.
  independent:  ability and leniency are unrelated, with variance shares 1 - s and s.
Every s uses the same random draws, so rules and shares are compared on the same universities.

US records: s is estimated in one half of the students (calibrated GPA, study 4) and the rule
GPA - lambda x programme mean is judged on pairs of students from the other half.
UPV records: only the part of the differences associated with entrance marks can be computed. The rest is an
upper bound for s if nothing but entrance marks measures ability, and it is not validated.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from load_data import ROOT

SEED = 42
TOP_SHARE = 0.20
GAPS = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5)
SHARES = np.round(np.arange(0, 1.01, 0.1), 1)
LAMBDAS = (0.0, 0.5, 1.0)  # raw GPA, half of the mean, GPA minus mean
SIZES = {"mixed (20-280)": (20, 25, 40, 50, 60, 90, 90, 110, 120, 150, 280), "all 20": (20,) * 11, "all 400": (400,) * 11}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def split_gap(z1, z2, gap, s, mode):
    """Programme ability and leniency for a grading share s."""
    if mode == "proportional":
        return gap * (1 - s) * z1, gap * s * z1
    return gap * (1 - s) ** 0.5 * z1, gap * s ** 0.5 * z2


def precision(truth, score, k):
    a, b = np.argpartition(-truth, k)[:k], np.argpartition(-score, k)[:k]
    return np.intersect1d(a, b, assume_unique=True).size / k


def run_cell(args) -> np.ndarray:
    """precision[rep, share, lambda] for one combination of sizes, gap and mode."""
    sizes, gap, mode, reps, seed = args
    rng = np.random.default_rng(seed)
    sizes = np.array(sizes)
    prog = np.repeat(np.arange(len(sizes)), sizes)
    k = int(round(TOP_SHARE * len(prog)))
    out = np.empty((reps, len(SHARES), len(LAMBDAS)))
    for r in range(reps):
        z1, z2 = rng.normal(size=(2, len(sizes)))
        own = rng.normal(size=len(prog)) * rng.uniform(0.7, 1.3, len(sizes))[prog]
        err = rng.normal(0, 0.22, len(prog))
        for i, s in enumerate(SHARES):
            a, l = split_gap(z1, z2, gap, s, mode)
            truth = own + a[prog]
            gpa = truth + l[prog] + err
            mean = (np.bincount(prog, gpa) / sizes)[prog]
            for j, lam in enumerate(LAMBDAS):
                out[r, i, j] = precision(truth, gpa - lam * mean, k)
    return out


def crossing(diff: np.ndarray) -> float:
    """Share at which (minus mean) - (raw) becomes positive, by linear interpolation."""
    up = np.flatnonzero(diff > 0)
    if len(up) == 0 or up[0] == 0:
        return np.nan if len(up) == 0 else 0.0
    i = up[0]
    return SHARES[i - 1] + (SHARES[i] - SHARES[i - 1]) * -diff[i - 1] / (diff[i] - diff[i - 1])


def simulation(reps: int = 300) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = [(n, g, m) for n in SIZES for g in GAPS for m in ("proportional", "independent")]
    jobs = [(SIZES[n], g, m, reps, SEED + i) for i, (n, g, m) in enumerate(keys)]
    with ProcessPoolExecutor(max_workers=5) as ex:
        res = list(ex.map(run_cell, jobs))
    rng, rows, even = np.random.default_rng(SEED), [], []
    for (n, g, m), p in zip(keys, res):
        d = p[:, :, 2] - p[:, :, 0]
        boot = np.array([crossing(d[rng.integers(0, reps, reps)].mean(0)) for _ in range(500)])
        base = {"sizes": n, "gap_sd": g, "mode": m}
        ok = not np.isnan(boot).any()  # no interval if the rules do not tie in every resample
        lo, hi = np.percentile(boot, [2.5, 97.5]) if ok else (np.nan, np.nan)
        even.append(base | {"break_even": crossing(d.mean(0)), "lo": lo, "hi": hi, "no_crossing": np.isnan(boot).mean(),
                            "break_even_half_vs_raw": crossing((p[:, :, 1] - p[:, :, 0]).mean(0))})
        mean, sem = p.mean(0), d.std(0, ddof=1) / reps ** 0.5
        rows += [base | {"share": s, "raw": mean[i, 0], "half": mean[i, 1], "minus_mean": mean[i, 2], "sem_difference": sem[i]}
                 for i, s in enumerate(SHARES)]
    return pd.DataFrame(rows), pd.DataFrame(even)


def grading_share(raw, ability, n) -> float:
    """Share of the between-programme covariance of mean GPA that is not carried by ability."""
    w = np.asarray(n) / np.sum(n)
    r, a = raw - np.sum(w * raw), ability - np.sum(w * ability)
    return 1 - np.sum(w * r * a) / np.sum(w * r * r)


def us_records() -> dict:
    import shared_courses as sc
    rng = np.random.default_rng(SEED)
    g, stud = sc.load()
    half = rng.random(len(stud)) < 0.5
    hidden = (rng.random(g["sec"].max() + 1) < 0.2)[g["sec"].to_numpy()] & (g["sec"] >= 0).to_numpy()
    u, _, _ = sc.student_scores(g[~hidden], stud, half, 10)
    A = u[~u["half"]]

    def share(x):
        m = x.groupby(["inst", "major"]).agg(raw=("raw", "mean"), cal=("calibrated", "mean"), n=("raw", "size")).reset_index()
        for c in ("raw", "cal"):
            m[c] -= (m[c] * m["n"]).groupby(m["inst"]).transform("sum") / m["n"].groupby(m["inst"]).transform("sum")
        within = (x["raw"] - x.groupby("major")["raw"].transform("mean")).std()
        return grading_share(m["raw"].to_numpy(), m["cal"].to_numpy(), m["n"]), np.sqrt(np.average(m["raw"] ** 2, weights=m["n"])) / within

    s, gap = share(A)
    t = g[~hidden]
    free = sc.calibrate_free(t["s"].to_numpy(), t["ct"].to_numpy(), t["g"].to_numpy(), len(stud), t["ct"].max() + 1)
    s_free = share(A.assign(calibrated=free[A.index]))[0]
    parts = [x for _, x in A.groupby("major")]
    boot = [share(pd.concat([(p := parts[i]).assign(major=f"{j}") for j, i in enumerate(rng.integers(0, len(parts), len(parts)))]))[0]
            for _ in range(200)]
    B = u[u["half"]].copy()
    lam = np.round(np.arange(0, 1.01, 0.1), 1)
    major_mean = A.groupby("major")["raw"].mean()
    mean = B["major"].map(major_mean)
    B = B[mean.notna()]
    # Reuse the paired test of study 4 with one column per lambda.
    keep, sc.RULES = sc.RULES, {f"lambda_{x}": "" for x in lam}
    try:
        for x in lam:
            B[f"lambda_{x}"] = B["raw"] - x * mean
        acc = sc.accuracy(sc.pairs(g[hidden], B, None, rng), rng)
    finally:
        sc.RULES = keep
    return {"grading_share": s, "grading_share_no_penalty": s_free, "grading_share_ci95": np.percentile(boot, [2.5, 97.5]).tolist(), "gap_sd": gap,
            "accuracy_by_lambda": acc}


def upv_records() -> dict:
    import upv_entry as ue
    p = ue.students(ue.load(), True)
    g = p.groupby("degree")
    dg, de = p["gpa"] - g["gpa"].transform("mean"), p["entry"] - g["entry"].transform("mean")
    slope = (dg * de).sum() / (de ** 2).sum()
    m = g.agg(gpa=("gpa", "mean"), entry=("entry", "mean"), n=("gpa", "size"))
    out = {f"not_associated_with_entry_reliability_{r}": grading_share(m["gpa"].to_numpy(), slope / r * m["entry"].to_numpy(), m["n"])
           for r in (1.0, 0.8, 0.6)}
    return out | {"gap_sd": np.sqrt(ue.wvar(m["gpa"], m["n"])) / dg.std()}


def figure(sim: pd.DataFrame, even: pd.DataFrame, us: dict) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    q = sim[(sim["sizes"] == "mixed (20-280)") & (sim["gap_sd"] == 1.0) & (sim["mode"] == "proportional")]
    for c, lab in (("raw", "Raw GPA"), ("half", "GPA minus half the mean"), ("minus_mean", "GPA minus mean")):
        ax[0].plot(q["share"], q[c], marker="o", ms=3, label=lab)
    ax[0].set_xlabel("Grading share s")
    ax[0].set_ylabel("Precision of the selection")
    ax[0].set_title("Differences of 1 within-programme SD", fontsize=9)
    ax[0].legend(frameon=False, fontsize=8)
    for n, e in even[even["mode"] == "proportional"].groupby("sizes", sort=False):
        ax[1].errorbar(e["gap_sd"], e["break_even"], yerr=[e["break_even"] - e["lo"], e["hi"] - e["break_even"]],
                       marker="o", ms=3, capsize=2, label=f"programme size: {n}")
    ax[1].axhline(0.5, color="grey", lw=0.8, ls="--")
    ax[1].set_ylim(0, 1)
    ax[1].set_xlabel("Differences between programmes (within-programme SDs)")
    ax[1].set_ylabel("Grading share at which the rules tie")
    ax[1].legend(frameon=False, fontsize=8)
    r = us["accuracy_by_lambda"]["rules"]
    x = [float(k.split("_")[1]) for k in r]
    y = np.array([100 * v["gain_vs_raw"] for v in r.values()])
    ci = np.array([[100 * b for b in v["gain_ci95"]] for v in r.values()])
    ax[2].fill_between(x, ci[:, 0], ci[:, 1], alpha=0.25)
    ax[2].plot(x, y, marker="o", ms=3)
    ax[2].axvline(us["grading_share"], color="grey", lw=0.8, ls="--")
    ax[2].axhline(0, color="grey", lw=0.5)
    ax[2].set_xlabel("Share of the major mean subtracted\n(dashed: estimated grading share)")
    ax[2].set_ylabel("Accuracy gain over raw GPA (points)")
    ax[2].set_title("US records", fontsize=9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"means_only.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    sim, even = simulation()
    us, upv = us_records(), upv_records()
    sim.to_csv(ROOT / "results" / "means_only_simulation.csv", index=False, float_format="%.5f")
    even.to_csv(ROOT / "results" / "means_only_break_even.csv", index=False, float_format="%.4f")
    v = sim[["raw", "half", "minus_mean"]]
    regret = v.rsub(v.max(axis=1), axis=0).assign(gap_sd=sim["gap_sd"]).groupby("gap_sd").max()
    out = {"us": us, "upv": upv, "max_regret_by_gap": regret.round(4).to_dict(),
           "cells_where_half_is_worst": int((v["half"] < v[["raw", "minus_mean"]].min(axis=1)).sum()), "cells": len(sim)}
    (ROOT / "results" / "means_only_stats.json").write_text(json.dumps(out, indent=2, default=float))
    figure(sim, even, us)
    print(even.round(3).to_string())
    print(sim[(sim["sizes"] == "mixed (20-280)") & sim["gap_sd"].isin([0.25, 1.0]) & sim["share"].isin([0, 0.3, 0.5, 0.7, 1])].round(3).to_string())
    print(regret.round(3).to_string(), out["cells_where_half_is_worst"], "of", len(sim))
    print("US", {k: us[k] for k in ("grading_share", "grading_share_no_penalty", "grading_share_ci95", "gap_sd")}, us["accuracy_by_lambda"]["pairs"])
    print({k: (round(100 * r["gain_vs_raw"], 2), np.round(100 * np.array(r["gain_ci95"]), 2).tolist()) for k, r in us["accuracy_by_lambda"]["rules"].items()})
    print("UPV", upv)


if __name__ == "__main__":
    main()
