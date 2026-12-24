"""FIELD-II, study 3: how much of the grade gap between degrees does prior preparation explain?

FIELD left one question open: a degree may have low grades because it grades strictly or because
its students arrive less prepared. UPV records contain a common yardstick, the Spanish university
entrance mark (EvAU), so the two can be partly separated.

Hypotheses:
  H1  Prior preparation explains most of the differences in mean GPA between degrees.
  H2  Among degrees whose students enter with similar marks, access under raw GPA is similar.
Both would have to hold for a raw GPA ranking to treat degrees evenly.

An exploratory pilot on the same data preceded this script (degree means before and after a linear
entry-mark adjustment, selection rates of four rules). The bounds, the reliability sensitivity and
the bootstrap were added afterwards. The results are therefore exploratory, not confirmatory.

Data: "StudentDropoutDataset", Universitat Politecnica de Valencia, 2018, 2021 and 2022,
https://doi.org/10.5281/zenodo.17239943 (CC BY 4.0). Degrees are anonymous. Published marks fit
the original marks multiplied by 0.97; we divide by 0.97, which leaves every ranking unchanged.

How the preparation share is bounded:
  - within: the entry-mark slope is estimated inside degrees, then applied to degree means. It
    is attenuated because the entry mark measures preparation with error, so we also divide it by
    assumed reliabilities of 0.8 and 0.6.
  - between: degree mean GPA is regressed directly on degree mean entry mark. This credits to
    preparation everything that varies linearly with it, including grading differences that
    happen to be correlated with entry marks.
What remains is NOT a pure measure of grading strictness: motivation, subject-specific preparation
and course design also remain in it.
"""
import json
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from load_data import ROOT

SEED = 42
TOP_SHARE = 0.20
SCALE = 0.97
MIN_COURSES, MIN_STUDENTS = 5, 30
RAW = ROOT / "data" / "raw" / "upv"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def load(extra: dict | None = None) -> pd.DataFrame:
    """One row per student and course. `extra` maps other columns of the source to names (study 10)."""
    cols = {"dni_hash": "student", "tit_hash": "degree", "nota_asig_hash": "grade", "nota14_hash": "entry"} | (extra or {})
    frames = []
    for year in (2018, 2021, 2022):
        path = RAW / f"dataset_{year}_hash.zip"
        if not path.exists():
            raise SystemExit(f"Missing {path}: download it from https://doi.org/10.5281/zenodo.17239943")
        with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
            frames.append(pd.read_csv(f, sep=";", decimal=",", usecols=list(cols)).rename(columns=cols))
    d = pd.concat(frames, ignore_index=True)
    for c in ("grade", "entry"):
        d[c] = pd.to_numeric(d[c], errors="raise") / SCALE
    return d


def students(d: pd.DataFrame, passed_only: bool) -> pd.DataFrame:
    d = d.dropna(subset=["grade", "entry"])
    if passed_only:
        d = d[d["grade"] >= 4.8 / SCALE]  # 5.0 x 0.97 is published as 4.8 or 4.9
    p = d.groupby(["degree", "student"]).agg(gpa=("grade", "mean"), n=("grade", "size"),
                                             entry=("entry", "first")).reset_index()
    p = p[p["n"] >= MIN_COURSES]
    p = p[p.groupby("degree")["student"].transform("size") >= MIN_STUDENTS].reset_index(drop=True)
    p["code"] = pd.factorize(p["degree"])[0]
    return p


def wvar(x, w):
    return np.average((x - np.average(x, weights=w)) ** 2, weights=w)


def decompose(code, gpa, entry) -> dict:
    n = np.bincount(code).astype(float)
    keep = n > 0
    mg = np.bincount(code, gpa)[keep] / n[keep]
    me = np.bincount(code, entry)[keep] / n[keep]
    idx = np.cumsum(keep) - 1
    dg, de, w = gpa - mg[idx[code]], entry - me[idx[code]], n[keep]
    slope = (dg * de).sum() / (de ** 2).sum()
    vb = wvar(mg, w)
    out = {"share_variance_between_degrees": vb / (vb + (dg ** 2).mean()), "within_slope": slope,
           "within_correlation": np.corrcoef(dg, de)[0, 1]}
    for rel in (1.0, 0.8, 0.6):
        out[f"left_within_reliability_{rel}"] = wvar(mg - slope / rel * me, w) / vb
    r = np.cov(mg, me, aweights=w)
    out["left_between"] = 1 - r[0, 1] ** 2 / (r[0, 0] * r[1, 1])
    return out


def rules(p: pd.DataFrame) -> pd.DataFrame:
    g = p.groupby("degree")["gpa"]
    dev = p["gpa"] - g.transform("mean")
    return pd.DataFrame({"raw": p["gpa"], "percentile": g.rank() / (g.transform("size") + 1),
                         "minus_mean": dev, "zscore": dev / g.transform("std")})


def analyse(p: pd.DataFrame, n_boot: int, rng) -> tuple[dict, pd.DataFrame]:
    code, gpa, entry = p["code"].to_numpy(), p["gpa"].to_numpy(), p["entry"].to_numpy()
    point = decompose(code, gpa, entry)
    groups = [np.flatnonzero(code == k) for k in range(code.max() + 1)]
    boot = []
    for _ in range(n_boot):  # resample degrees, then students inside them
        pick = rng.integers(0, len(groups), len(groups))
        parts = [rng.choice(groups[k], len(groups[k])) for k in pick]
        i = np.concatenate(parts)
        boot.append(decompose(np.repeat(np.arange(len(parts)), [len(x) for x in parts]), gpa[i], entry[i]))
    b = pd.DataFrame(boot)
    k = int(round(TOP_SHARE * len(p)))
    deg = p.groupby("degree").agg(n=("gpa", "size"), gpa=("gpa", "mean"), entry=("entry", "mean"))
    selection = {}
    for rule, s in rules(p).items():
        top = s.nlargest(k).index
        rate = p.loc[top].groupby("degree").size().reindex(deg.index, fill_value=0) / deg["n"]
        deg[f"rate_{rule}"] = rate
        selection[rule] = {"sd_rate": rate.std(ddof=0), "min_rate": rate.min(), "max_rate": rate.max(),
                           "mean_entry_of_selected": p.loc[top, "entry"].mean()}
    high = deg[deg["entry"] >= deg["entry"].quantile(2 / 3)]
    out = {"students": len(p), "degrees": len(deg),
           "decomposition": {c: {"estimate": point[c], "ci95": np.percentile(b[c], [2.5, 97.5]).tolist()} for c in point},
           "selection": selection,
           "raw_rate_in_top_third_entry_degrees": {"degrees": len(high), "min": high["rate_raw"].min(),
                                                   "max": high["rate_raw"].max()}}
    return out, deg.sort_values("entry").reset_index(drop=True)


def figure(deg: pd.DataFrame, res: dict) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, col, lab in ((ax[0], "gpa", "Mean GPA of the degree (0-10)"),
                        (ax[1], "rate_raw", "Share selected by raw GPA (top 20% overall)")):
        a.scatter(deg["entry"], deg[col], s=deg["n"] / 12, alpha=0.6, color="#2a6f97", edgecolor="white")
        a.set_xlabel("Mean entrance mark of the degree (0-14)")
        a.set_ylabel(lab)
    ax[1].axhline(TOP_SHARE, color="grey", lw=0.8, ls="--")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"upv_entry.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    rng = np.random.default_rng(SEED)
    d = load()
    res = {}
    for name, passed in (("passed_grades", True), ("all_grades", False)):
        res[name], deg = analyse(students(d, passed), 1000, rng)
        deg.to_csv(ROOT / "results" / f"upv_degrees_{name}.csv", float_format="%.4f")
        if passed:
            figure(deg, res[name])
    (ROOT / "results" / "upv_entry_stats.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=1, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main()
