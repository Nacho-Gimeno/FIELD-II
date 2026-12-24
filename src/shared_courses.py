"""FIELD-II, study 4: which GPA rule best predicts who does better in the same class?

When students of different majors sit the same class, they receive grades from the same grader for
the same work. That gives a test of a ranking rule on real data: hide some classes, rank students
with the rest, and count how often the rule names the student who got the higher grade in the
hidden class. Pairs always come from different majors.

Hypotheses:
  H1  Majors differ in grading leniency once the same students are compared across courses.
  H2  A GPA calibrated on shared courses predicts better than raw GPA.
  H3  Rules that only look inside a major (percentile, z-score, GPA minus mean) predict better than
      raw GPA.
  H4  A simple rule, GPA plus one published number per major, keeps most of the gain of H2.

A pilot on the same data tested H1-H3 before this script; H4, the student split, the neutral-class
and forward checks and the intervals by student group were added afterwards. Exploratory results.

Data: midfielddata (https://github.com/MIDFIELDR/midfielddata, CC0), 97,555 undergraduates of three
US institutions, 1988-2018. ITS AUTHORS STATE THAT IT IS A SAMPLE FOR PRACTICE, NOT FOR RESEARCH
ABOUT PROGRAMMES OR STUDENTS. We use it to compare methods; the leniency estimates by field are
reported as an illustration and need the full MIDFIELD database to be confirmed.

Calibration: grade = student + course-term + error, by alternating ridge regressions (Rasch-like
additive model). Offsets: students are split into halves A and B. The offset of a major is its
mean calibrated GPA minus its mean raw GPA in half A; every rule is judged on pairs from half B.
The calibration has a small penalty (one extra grade of zero effect for each student and course), which also shrinks the
differences between fields. `leniency_no_penalty` repeats the field estimates without it (added after an audit).
Institution J does not record class sections, so it enters the calibration and the leniency
estimates but not the paired test.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, diags, hstack
from scipy.sparse.linalg import lsqr

from load_data import ROOT

SEED = 42
RAW = ROOT / "data" / "raw" / "midfield"
CACHE = ROOT / "data" / "processed" / "midfield_grades.pkl"
POINTS = {"A+": 4, "A": 4, "A-": 3.7, "B+": 3.3, "B": 3, "B-": 2.7, "C+": 2.3, "C": 2, "C-": 1.7,
          "D+": 1.3, "D": 1, "D-": 0.7, "F": 0}
CIP = {"03": "Natural resources", "04": "Architecture", "09": "Communication", "11": "Computer science",
       "13": "Education", "14": "Engineering", "16": "Languages", "19": "Family & consumer sci.",
       "23": "English", "26": "Biology", "27": "Mathematics", "31": "Sports & leisure",
       "40": "Physical sciences", "42": "Psychology", "45": "Social sciences & economics",
       "50": "Arts", "52": "Business", "54": "History", "01": "Agriculture"}
RULES = {"raw": "Raw GPA", "percentile": "Percentile within major", "zscore": "z-score within major",
         "minus_mean": "GPA minus major mean", "entry_offset": "GPA + offset from averages (mean GPA, mean SAT)",
         "offset": "GPA + offset from shared courses", "calibrated": "Calibrated GPA (all grades)"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Grades (s, ct, sec, crs, term, g) and students (inst, major, sat), both with integer codes."""
    if CACHE.exists():
        return pd.read_pickle(CACHE)
    import pyreadr
    if not (RAW / "course.rda").exists():
        raise SystemExit(f"Missing {RAW}/course.rda: see README, study 4")
    c, t, s = (next(iter(pyreadr.read_r(str(RAW / f"{f}.rda")).values())) for f in ("course", "term", "student"))
    c["g"] = c["grade"].map(POINTS).astype(float)
    c = c.dropna(subset=["g"])
    major = (t.dropna(subset=["cip6"]).groupby(["mcid", "cip6"]).size().reset_index(name="k")
             .sort_values(["k", "cip6"]).drop_duplicates("mcid", keep="last").set_index("mcid")["cip6"])
    crs = c["institution"].astype(str) + "|" + c["abbrev"].astype(str) + "|" + c["number"].astype(str)
    ct = crs + "|" + c["term_course"].astype(str)
    code, ids = pd.factorize(c["mcid"])
    g = pd.DataFrame({"s": code, "crs": pd.factorize(crs)[0], "ct": pd.factorize(ct)[0],
                      "sec": np.where(c["section"].notna(), pd.factorize(ct + "|" + c["section"].astype(object).fillna("").astype(str))[0], -1),
                      "term": c["term_course"].astype(int).to_numpy(), "g": c["g"].to_numpy()})
    s = s.set_index("mcid").reindex(ids)
    stud = pd.DataFrame({"inst": s["institution"].astype(str).to_numpy(), "cip6": major.reindex(ids).to_numpy(),
                         "sat": (s["sat_math"] + s["sat_verbal"]).to_numpy()})
    CACHE.parent.mkdir(exist_ok=True)
    pd.to_pickle((g, stud), CACHE)
    return g, stud


def calibrate(s, c, y, ns, nc, iters=200, tol=1e-4):
    cs, cc, mu, a = np.bincount(s, minlength=ns), np.bincount(c, minlength=nc), y.mean(), np.zeros(ns)
    for _ in range(iters):
        b = np.bincount(c, y - mu - a[s], nc) / (cc + 1)
        new = np.bincount(s, y - mu - b[c], ns) / (cs + 1)
        done = np.abs(new - a).max() < tol
        a = new
        if done:
            return a
    raise RuntimeError("calibration did not converge")


def calibrate_free(s, c, y, ns, nc) -> np.ndarray:
    """The same model with no penalty, by sparse least squares with scaled columns."""
    rows, one = np.arange(len(y)), np.ones(len(y))
    x = hstack([csr_matrix((one, (rows, s)), shape=(len(y), ns)), csr_matrix((one, (rows, c)), shape=(len(y), nc))]).tocsr()
    size = np.sqrt(np.maximum(np.concatenate([np.bincount(s, minlength=ns), np.bincount(c, minlength=nc)]), 1))
    fit = lsqr(x @ diags(1 / size), y - y.mean(), atol=1e-8, btol=1e-8, iter_lim=2000)
    if fit[1] == 7:
        raise RuntimeError("calibration without penalty did not converge")
    return (fit[0] / size)[:ns]


def student_scores(train: pd.DataFrame, stud: pd.DataFrame, half: np.ndarray, min_grades: int) -> tuple:
    ns = len(stud)
    s, y = train["s"].to_numpy(), train["g"].to_numpy()
    n = np.bincount(s, minlength=ns)
    u = stud.copy()
    u["raw"] = np.bincount(s, y, ns) / np.maximum(n, 1)
    u["calibrated"] = calibrate(s, train["ct"].to_numpy(), y, ns, train["ct"].max() + 1)
    u["half"] = half
    u = u[(n >= min_grades) & u["cip6"].notna()]
    u["major"] = u["inst"] + "|" + u["cip6"].astype(str)
    u = u[u.groupby("major")["raw"].transform("size") >= 50]
    q = u.groupby("major")["raw"]
    u["percentile"] = q.rank() / (q.transform("size") + 1)
    u["minus_mean"] = u["raw"] - q.transform("mean")
    u["zscore"] = u["minus_mean"] / q.transform("std")
    A = u[~u["half"]]
    m = A.groupby("major").agg(raw=("raw", "mean"), cal=("calibrated", "mean"), sat=("sat", "mean"),
                               n=("raw", "size"), inst=("inst", "first"))
    m["offset"] = m["cal"] - m["raw"]
    m["offset"] -= m.groupby("inst")["offset"].transform("mean")
    # Averages only: expected mean GPA given the major's mean SAT, minus its actual mean GPA.
    w = A.dropna(subset=["sat"])
    dg, ds = (w[c] - w.groupby("major")[c].transform("mean") for c in ("raw", "sat"))
    slope = (dg * ds).sum() / (ds ** 2).sum()
    dev = m[["raw", "sat"]] - m.groupby("inst")[["raw", "sat"]].transform("mean")
    m["entry_offset"] = slope * dev["sat"].fillna(0) - dev["raw"]
    u["offset"] = u["raw"] + u["major"].map(m["offset"])
    u["entry_offset"] = u["raw"] + u["major"].map(m["entry_offset"])
    return u, m, slope


def pairs(test: pd.DataFrame, u: pd.DataFrame, neutral_share: float | None, rng, reps=4) -> pd.DataFrame:
    cols = list(RULES)
    t = test[test["s"].isin(u.index) & (test["sec"] >= 0)].copy()  # -1 = class section not recorded
    t["m"] = pd.factorize(u["major"].reindex(t["s"]))[0]
    if neutral_share is not None:  # drop grades in courses where the student's own major is a large group
        size = t.groupby("crs")["s"].transform("size")
        t = t[t.groupby(["crs", "m"])["s"].transform("size") / size <= neutral_share]
    V, out = u[cols], []
    for _ in range(reps):
        o = t.iloc[rng.permutation(len(t))].sort_values("sec", kind="stable")
        i = np.flatnonzero(o.groupby("sec").cumcount().to_numpy() % 2 == 0)
        i = i[i + 1 < len(o)]
        P, Q = o.iloc[i], o.iloc[i + 1]
        ok = ((P["sec"].to_numpy() == Q["sec"].to_numpy()) & (P["m"].to_numpy() != Q["m"].to_numpy())
              & (P["g"].to_numpy() != Q["g"].to_numpy()))
        P, Q = P[ok], Q[ok]
        diff = V.loc[P["s"]].to_numpy() - V.loc[Q["s"]].to_numpy()
        win = (P["g"].to_numpy() > Q["g"].to_numpy())[:, None]
        hit = np.where(diff == 0, 0.5, (diff > 0) == win)
        out.append(pd.DataFrame(hit, columns=cols).assign(sec=P["sec"].to_numpy()))
    return pd.concat(out, ignore_index=True)


def accuracy(r: pd.DataFrame, rng, n_boot=500) -> dict:
    g = r.groupby("sec")
    hits, n = g[list(RULES)].sum().to_numpy(), g.size().to_numpy()
    boot = np.empty((n_boot, len(RULES)))
    for b in range(n_boot):  # resample classes
        w = np.bincount(rng.integers(0, len(n), len(n)), minlength=len(n))
        boot[b] = w @ hits / (w @ n)
    acc, gap = hits.sum(0) / n.sum(), boot - boot[:, [0]]
    return {"pairs": int(n.sum()), "classes": len(n),
            "rules": {k: {"accuracy": acc[j], "gain_vs_raw": acc[j] - acc[0],
                          "gain_ci95": np.percentile(gap[:, j], [2.5, 97.5]).tolist()} for j, k in enumerate(RULES)}}


def fields(u: pd.DataFrame, rng, n_boot=500) -> pd.DataFrame:
    """Leniency by field: mean raw minus mean calibrated GPA, relative to the student's institution."""
    x = (u["raw"] - u["calibrated"]).to_numpy()
    x = x - pd.Series(x).groupby(u["inst"].to_numpy()).transform("mean").to_numpy()
    d = pd.DataFrame({"field": u["cip6"].astype(str).str[:2].map(CIP).to_numpy(), "inst": u["inst"].to_numpy(),
                      "leniency": x, "sat": (u["sat"] - u.groupby("inst")["sat"].transform("mean")).to_numpy()})
    d = d.dropna(subset=["field"])
    rows = []
    for f, h in d.groupby("field"):
        if len(h) < 500:
            continue
        v = h["leniency"].to_numpy()
        se = v.std(ddof=1) / len(v) ** 0.5
        row = {"field": f, "n": len(h), "leniency": v.mean(), "lo": v.mean() - 1.96 * se, "hi": v.mean() + 1.96 * se,
               "sat_vs_institution": h["sat"].mean()}
        rows.append(row | {i: k["leniency"].mean() for i, k in h.groupby("inst") if len(k) >= 50})
    return pd.DataFrame(rows).sort_values("leniency").reset_index(drop=True)


def selection(u: pd.DataFrame) -> dict:
    """Top 20% per institution: share selected by field, and overlap with the calibrated selection."""
    f = u["cip6"].astype(str).str[:2].map(CIP)
    top = {r: u.groupby("inst")[r].rank(ascending=False, method="first") <= 0.2 * u.groupby("inst")[r].transform("size")
           for r in RULES}
    keep = ["Engineering", "Mathematics", "Business", "Arts"]
    return {r: {"overlap_with_calibrated": (t & top["calibrated"]).sum() / t.sum(),
                "sd_rate_by_major": t.groupby(u["major"]).mean().std(ddof=0),
                "rate": {k: t[f == k].mean() for k in keep}} for r, t in top.items()}


def figure(acc: dict, fl: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    order = sorted(RULES, key=lambda k: acc["rules"][k]["accuracy"])
    for i, k in enumerate(order):
        r = acc["rules"][k]
        lo, hi = r["gain_ci95"]
        ax[0].plot([100 * lo, 100 * hi], [i, i], color="#2a6f97")
        ax[0].plot(100 * r["gain_vs_raw"], i, "o", color="#2a6f97")
    ax[0].axvline(0, color="grey", lw=0.8, ls="--")
    ax[0].set_yticks(range(len(order)), [RULES[k] for k in order])
    ax[0].set_xlabel("Accuracy gain over raw GPA (percentage points)")
    ax[1].errorbar(fl["leniency"], range(len(fl)), xerr=[fl["leniency"] - fl["lo"], fl["hi"] - fl["leniency"]],
                   fmt="o", ms=4, color="#b5532a")
    ax[1].axvline(0, color="grey", lw=0.8, ls="--")
    ax[1].set_yticks(range(len(fl)), fl["field"])
    ax[1].set_xlabel("Leniency in GPA points (negative = stricter)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"shared_courses.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    rng = np.random.default_rng(SEED)
    g, stud = load()
    half = rng.random(len(stud)) < 0.5  # True = half B, used for the evaluation
    hidden = (rng.random(g["sec"].max() + 1) < 0.2)[g["sec"].to_numpy()] & (g["sec"] >= 0).to_numpy()
    order = g.groupby("s")["term"].rank(method="dense").to_numpy()
    res = {}
    u, m, slope = student_scores(g[~hidden], stud, half, 10)
    B = u[u["half"]]
    res["hidden_classes"] = accuracy(pairs(g[hidden], B, None, rng), rng)
    res["hidden_classes_neutral"] = accuracy(pairs(g[hidden], B, 0.2, rng), rng)
    res["by_institution"] = {i: accuracy(pairs(g[hidden], B[B["inst"] == i], None, rng), rng, 200)
                             for i in sorted(B["inst"].unique()) if (g["sec"][g["s"].isin(B.index[B["inst"] == i])] >= 0).any()}
    # Forward: rank on each student's first four terms, judge on later classes (as an exchange office would).
    v, _, _ = student_scores(g[order <= 4], stud, half, 10)
    res["forward"] = accuracy(pairs(g[order > 4], v[v["half"]], None, rng), rng)
    w = m[m["n"] >= 25]
    dev = w[["raw", "cal", "sat"]] - w.groupby("inst")[["raw", "cal", "sat"]].transform("mean")
    res["major_means_correlation_with_sat"] = {"raw": dev["raw"].corr(dev["sat"]), "calibrated": dev["cal"].corr(dev["sat"]),
                                               "majors": int(dev["sat"].notna().sum())}
    res["selection_top20"] = selection(B)
    res["sat_slope_per_100_points"] = 100 * slope
    res["students"], res["majors"] = len(u), int(u["major"].nunique())
    fl = fields(u, rng)
    t = g[~hidden]
    free = calibrate_free(t["s"].to_numpy(), t["ct"].to_numpy(), t["g"].to_numpy(), len(stud), t["ct"].max() + 1)
    other = fields(u.assign(calibrated=free[u.index]), rng).set_index("field")["leniency"]
    fl.insert(5, "leniency_no_penalty", fl["field"].map(other))
    fl.to_csv(ROOT / "results" / "shared_courses_fields.csv", index=False, float_format="%.4f")
    figure(res["hidden_classes"], fl)
    (ROOT / "results" / "shared_courses_stats.json").write_text(json.dumps(res, indent=2, default=float))
    for k in ("hidden_classes", "hidden_classes_neutral", "forward"):
        print(k, res[k]["pairs"], pd.DataFrame(res[k]["rules"]).T.to_string(), sep="\n")
    print({i: {r: round(x["gain_vs_raw"], 4) for r, x in a["rules"].items()} for i, a in res["by_institution"].items()})
    print(json.dumps({k: res[k] for k in ("major_means_correlation_with_sat", "selection_top20", "students", "majors")},
                     default=lambda x: round(float(x), 3), indent=1))
    print(fl.round(3).to_string())


if __name__ == "__main__":
    main()
