"""FIELD-II, study 10: when the same student changes degree, does the grade follow the degree?

Every earlier study compares different students, so a low mean can always come from weaker students. Some UPV students
appear in two degrees. Comparing each of them with themselves removes everything about the student that does not change:
ability, school, family, general motivation. The question is how much of the gap between the means of two degrees the
same student meets when moving from one to the other.

Model:  GPA in the second degree - GPA in the first = a + b x (mean of the second degree - mean of the first) + error
  b = 1   the gap goes with the degree: the same student gains or loses all of it
  b = 0   the gap goes with the students: the same student gets the same grades in both
  a       what changes for everybody who moves (one more year at university, a better fit)
Degree means come from students of study 3 who did not move, so no student is in both sides of the equation.

Rules fixed before looking at any grade of these students (only their number had been counted):
  sample      degrees of study 3; at least 3 passed courses in each of two degrees; students marked as transferred from an
              old curriculum are left out, because they may be in two versions of one degree
  for         the 95% interval of b is above 0 and the permutation test gives p < 0.05. If it is also above 0.5, most
              of the gap goes with the degree
  against     the interval includes 0, or it is below 0.5 (most of the gap goes with the students)
  unresolved  b is above 0, but not when upward and downward moves have their own intercepts. Students leave after bad
              grades, and if that fall is larger in low-mean degrees it would look like an effect of the degree
Interval: mixed model with a random shock for each degree, as in mixed_model.py, since students who share a degree are not
independent. It was chosen with simulated grades on the real moves, before seeing the real grades: it covers the true value
about 95% of the time, and dyadic-robust errors, the first choice, only 84%. Permutation test: the degree means are shuffled
among degrees. Checks: 1 and 5 courses, failed grades included, the means of the courses taken instead of
those of the degree, transferred students included, and each degree left out.

Prediction, as in FIELD: the GPA in the second degree is predicted from the first one with the degree means ignored, half
applied or fully applied, and with a ridge that weighs them freely. Pairs of degrees are left out in turn.

Added after seeing the results, and reported as such: b with the entrance marks of the two degrees held fixed, b with the
position of the courses taken inside each degree held fixed, and the intervals when each degree is left out.

What b measures is not strict grading alone. Subject difficulty, type of assessment and how well the student fits the degree
are also in it. Students who move are few and not typical, and the degrees are anonymous.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import upv_entry
from load_data import ROOT

SEED, MIN_PASSED, N_PERM = 42, 3, 5000
PASS = 4.8 / upv_entry.SCALE
EXTRA = {"asi_hash": "course", "caca": "year", "es_adaptado": "transferred"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def moves(d: pd.DataFrame, minimum: int = MIN_PASSED, passed_only: bool = True, transferred: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """One row per student with grades in two degrees, and the mean GPA of each degree among those who did not move.

    With more than two degrees, the first and the last are used.
    """
    base = upv_entry.students(d, passed_only)
    x = d.dropna(subset=["grade"])
    x = x[x["degree"].isin(base["degree"]) & ((x["grade"] >= PASS) | (not passed_only))]
    g = x.groupby(["student", "degree"]).agg(gpa=("grade", "mean"), n=("grade", "size"), start=("year", "min"),
                                             transferred=("transferred", "max")).reset_index()
    movers = g.loc[g["student"].duplicated(), "student"].unique()  # anyone with a grade in two degrees is kept out of the means
    stay = x[~x["student"].isin(movers)]
    means = base[~base["student"].isin(movers)].groupby("degree")[["gpa", "entry"]].mean()
    mean = means["gpa"]
    course = stay.groupby("course")["grade"].agg(["mean", "size"])
    x = x.join(course[course["size"] >= 10]["mean"].rename("course_mean"), on="course")
    g = g.merge(x.groupby(["student", "degree"])["course_mean"].mean().reset_index(), on=["student", "degree"])
    g = g[g["n"] >= minimum]
    if not transferred:
        g = g[~g["student"].isin(g.loc[g["transferred"].notna(), "student"])]
    g = g[g["student"].duplicated(keep=False)].sort_values(["student", "start"], kind="stable")
    a, b = g.groupby("student").first(), g.groupby("student").last()
    m = pd.DataFrame({"first": a["degree"], "second": b["degree"], "gpa_first": a["gpa"], "gpa_second": b["gpa"],
                      "course_change": b["course_mean"] - a["course_mean"]})
    m = m[b["start"] > a["start"]]
    m["mean_first"], m["mean_second"] = m["first"].map(mean), m["second"].map(mean)
    m["change"], m["mean_change"] = m["gpa_second"] - m["gpa_first"], m["mean_second"] - m["mean_first"]
    m["entry_change"] = m["second"].map(means["entry"]) - m["first"].map(means["entry"])
    m["pair"] = ["|".join(sorted(p)) for p in zip(m["first"], m["second"])]
    return m.reset_index(drop=True), mean


def mixed(m: pd.DataFrame, x: np.ndarray, y: np.ndarray) -> dict:
    """y = x b + shock of the second degree - shock of the first + error, by REML. x includes the constant."""
    names = sorted(set(m["first"]) | set(m["second"]))
    z = (m["second"].to_numpy()[:, None] == names).astype(float) - (m["first"].to_numpy()[:, None] == names)
    n, k = x.shape
    values, vectors = np.linalg.eigh(z @ z.T)
    xr, yr = vectors.T @ x, vectors.T @ y

    def fit(ratio):  # ratio: variance of the degree shocks over variance of the error
        w = 1 / (1 + ratio * np.maximum(values, 0))
        info = xr.T @ (w[:, None] * xr)
        coef = np.linalg.solve(info, xr.T @ (w * yr))
        s2 = (w * (yr - xr @ coef) ** 2).sum() / (n - k)
        loss = (n - k) * np.log(s2) - np.log(w).sum() + np.linalg.slogdet(info)[1]
        return loss, coef, s2, info

    ratio = float(np.exp(minimize_scalar(lambda r: fit(np.exp(r))[0], bounds=(-9, 4), method="bounded").x))
    _, coef, s2, info = fit(ratio)
    se = float(np.sqrt(s2 * np.linalg.inv(info)[-1, -1]))
    half = stats.t.ppf(0.975, len(names) - k) * se
    return {"b": float(coef[-1]), "se": se, "ci95": [float(coef[-1] - half), float(coef[-1] + half)], "students": n, "degrees": len(names),
            "a": float(coef[0]), "sd_degree_shock": float(np.sqrt(ratio * s2)), "sd_error": float(np.sqrt(s2))}


def slope(m: pd.DataFrame, by: str = "mean_change", direction: bool = False, fixed: pd.Series | None = None) -> dict:
    """b, with one intercept or with one for upward and one for downward moves, and with another variable held fixed."""
    m = m.dropna(subset=[by] if fixed is None else [by, "course_change"])
    up = (m[by] > 0).to_numpy(float)
    const = np.column_stack([up, 1 - up]) if direction else np.ones((len(m), 1))
    if fixed is not None:
        const = np.column_stack([const, fixed[m.index]])
    out = mixed(m, np.column_stack([const, m[by]]), m["change"].to_numpy())
    if direction:
        del out["a"]
    return out


def permutation(m: pd.DataFrame, mean: pd.Series, rng, n: int = N_PERM) -> float:
    """p-value of b when the means are shuffled among the degrees."""
    names = sorted(set(m["first"]) | set(m["second"]))
    i, j = (m[c].map({k: q for q, k in enumerate(names)}).to_numpy() for c in ("first", "second"))
    v, y = mean[names].to_numpy(), (m["change"] - m["change"].mean()).to_numpy()

    def b(values):
        x = values[j] - values[i]
        x = x - x.mean()
        return x @ y / (x @ x)

    real = abs(b(v))
    return (1 + sum(abs(b(rng.permutation(v))) >= real for _ in range(n))) / (n + 1)


def prediction(m: pd.DataFrame, rng, n_boot: int = 1000) -> dict:
    """Error for the GPA in the second degree, with every pair of degrees left out in turn."""
    y, g = m["gpa_second"].to_numpy(), m["pair"].to_numpy()
    err = {}
    for name, part in (("degree means ignored", 0.0), ("half of the gap applied", 0.5), ("whole gap applied", 1.0)):
        e = np.empty(len(y))
        for tr, te in LeaveOneGroupOut().split(y, groups=g):
            base = m["gpa_first"] + part * m["mean_change"]
            e[te] = y[te] - base.iloc[te] - (y[tr] - base.iloc[tr]).mean()
        err[name] = e
    for name, cols in (("ridge, first GPA", ["gpa_first"]), ("ridge, first GPA and both means", ["gpa_first", "mean_first", "mean_second"])):
        e = np.empty(len(y))
        for tr, te in LeaveOneGroupOut().split(y, groups=g):
            fit = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-3, 3, 25))).fit(m.iloc[tr][cols], y[tr])
            e[te] = y[te] - fit.predict(m.iloc[te][cols])
        err[name] = e
    rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))
    rows = [np.flatnonzero(g == p) for p in np.unique(g)]
    draws = [np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))]) for _ in range(n_boot)]
    out = {k: {"rmse": rmse(e)} for k, e in err.items()}
    for new, old in (("half of the gap applied", "degree means ignored"), ("whole gap applied", "degree means ignored"),
                     ("ridge, first GPA and both means", "ridge, first GPA")):
        out[new]["change"] = out[new]["rmse"] - out[old]["rmse"]
        out[new]["change_ci95"] = np.percentile([rmse(err[new][i]) - rmse(err[old][i]) for i in draws], [2.5, 97.5]).tolist()
    return out


def verdict(main: dict, direction: dict, p: float) -> str:
    """The rules in the docstring."""
    low, high = main["ci95"]
    if low <= 0 or p >= 0.05:
        return "against: no reliable effect of the degree"
    if direction["ci95"][0] <= 0:
        return "unresolved: not above 0 with an intercept for each direction"
    if low > 0.5:
        return "for: most of the gap goes with the degree"
    return "against: most of the gap goes with the students" if high < 0.5 else "for: part of the gap goes with the degree, its size is uncertain"


def groups(m: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Mean change by fifths of the gap between degrees (no individual records are published)."""
    q = pd.qcut(m["mean_change"], k, labels=False)
    t = m.groupby(q).agg(students=("change", "size"), mean_gap=("mean_change", "mean"), mean_change=("change", "mean"), sd=("change", "std"))
    return t.assign(se=t["sd"] / t["students"] ** 0.5).rename_axis("fifth").reset_index()


def figure(m: pd.DataFrame, t: pd.DataFrame, main: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.scatter(m["mean_change"], m["change"], s=9, color="#9fb8c8", alpha=0.7, linewidth=0, label="one student")
    ax.errorbar(t["mean_gap"], t["mean_change"], yerr=1.96 * t["se"], fmt="o", color="#b5532a", capsize=3, label="mean of a fifth of the students (95% CI)")
    x = np.array([m["mean_change"].min(), m["mean_change"].max()])
    ax.plot(x, main["a"] + main["b"] * x, color="#1f4e79", label=f"fitted line, b = {main['b']:.2f}")
    ax.plot(x, main["a"] + x, color="grey", lw=0.8, ls="--", label="b = 1: the gap goes with the degree")
    ax.axhline(main["a"], color="grey", lw=0.8, ls=":", label="b = 0: the gap goes with the students")
    ax.set_xlabel("Mean grade of the second degree minus the first (students who did not move)")
    ax.set_ylabel("Same student: GPA in the second degree minus the first")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"same_student.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    rng = np.random.default_rng(SEED)
    d = upv_entry.load(EXTRA)
    m, mean = moves(d)
    res = {"main": slope(m), "sd_of_mean_gap": float(m["mean_change"].std()), "pairs_of_degrees": int(m["pair"].nunique()),
           "upward_moves": int((m["mean_change"] > 0).sum()),
           "first_gpa_minus_degree_mean": float((m["gpa_first"] - m["mean_first"]).mean()),
           "second_gpa_minus_degree_mean": float((m["gpa_second"] - m["mean_second"]).mean())}
    res["permutation_p"] = permutation(m, mean, rng)
    checks = {"own intercept for each direction": slope(m, direction=True), "means of the courses taken": slope(m, "course_change"),
              "1 passed course": slope(moves(d, 1)[0]), "5 passed courses": slope(moves(d, 5)[0]),
              "failed grades included, 5 courses": slope(moves(d, 5, passed_only=False)[0]),
              "transferred students included": slope(moves(d, transferred=True)[0])}
    left = [slope(m[(m["first"] != k) & (m["second"] != k)]) for k in sorted(set(m["first"]) | set(m["second"]))]
    b = [x["b"] for x in left]
    res["checks"] = checks
    res["leaving_out_each_degree"] = {"b_min": min(b), "b_max": max(b), "degrees": len(left),
                                      "intervals_including_0": sum(x["ci95"][0] <= 0 for x in left)}
    res["added_afterwards"] = {"entrance marks of the degrees held fixed": slope(m, fixed=m["entry_change"]),
                               "position of the courses taken held fixed": slope(m, fixed=m["course_change"] - m["mean_change"])}
    res["verdict"] = verdict(res["main"], checks["own intercept for each direction"], res["permutation_p"])
    res["prediction"] = prediction(m, rng)
    t = groups(m)
    t.to_csv(ROOT / "results" / "same_student_groups.csv", index=False, float_format="%.4f")
    (ROOT / "results" / "same_student_stats.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    figure(m, t, res["main"])
    print(json.dumps(res, indent=1, default=lambda v: round(float(v), 4)))
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
