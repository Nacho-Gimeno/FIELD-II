"""FIELD-II, study 9: does the degree still predict grades once a model knows the students' entry level?

FIELD's models predict with the name of the field, and only model_eval.py (Portuguese records) compared entry grades with
the degree. This study repeats that comparison with Spanish data: the same held-out tests, with models that know the entry
level, the degree, or both.

A. Students (UPV, study 3's sample). Targets: GPA of passed courses, and being in the top 20% by raw GPA. Test set: 20%
   of the students. Models: ridge and gradient boosting (tuned by 5-fold cross-validation inside the training set), and
   logistic regression for the top 20%, as in progress.py.
B. Fields (Ministry, public universities with entrance marks). Target: FIELD's deviation of a field from its
   university-year mean. Training: graduates of 2018-2021; test: 2022-2023. Entry level: national entrance marks of the
   field and entrance mark of the branch at the university, both three courses before graduation, relative to the
   other fields of the same university and year. Each field has its own entrance mark, so a flexible model could
   recognise the field by it. The entry models are therefore always tested on a field left out of training.

Rules fixed before running:
  for      adding the degree to a model that knows the entry level lowers the test error (95% interval of the
           difference below zero), and the degree adds more explained variance than the entry level
  against  the entry level is enough, or Mathematics is not further below its predicted grades than Business
Results of studies 3 and 8 on the same data were known, so the study is exploratory. In particular, study 3 had found that most
differences between degrees remain after a linear adjustment, and the line of study 8 had put Business below Mathematics.

Changed after the first run and its review: the left-out field is now also left out of the university-year means, ridge is
tuned with whole fields left out, and `ridge_by_inputs` and `gap_over_fields` were added, because the ridge of part B put
Mathematics far below Business and boosting did not.

What the degree adds is not a measure of strict grading: it contains everything that differs between degrees and the
entrance mark does not measure, such as motivation, subject-specific preparation and course design.
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import upv_entry
from load_data import ROOT
from ministry import load as load_spain
from model_selection import fit_predict
from progress import RAMA, read_table, specific_deviation
from spain_entry_grades import HEALTH

SEED, TOP_SHARE, N_BOOT = 42, 0.20, 1000
ALPHAS = np.logspace(-3, 3, 25)
GRID = {"histgradientboostingregressor__max_depth": [2, 4], "histgradientboostingregressor__max_iter": [100, 300]}
LAG, TRAIN_FROM, TEST_FROM = 3, 2018, 2022
SHRINKAGE = 0.25  # tuned by model_selection.py
MATH, BUSINESS = "Mathematics & statistics", "Business administration"
ENTRY = ["field_mean", "field_q1", "field_q3", "branch_mean"]


def features(num: list[str], cat: list[str]) -> ColumnTransformer:
    return ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])


def ridge(num, cat):
    return make_pipeline(features(num, cat), RidgeCV(alphas=ALPHAS))


def boosting(num, cat, cv):
    m = make_pipeline(features(num, cat), HistGradientBoostingRegressor(learning_rate=0.1, random_state=SEED))
    return GridSearchCV(m, GRID, cv=cv, scoring="neg_root_mean_squared_error")


def rmse(e) -> float:
    return float(np.sqrt(np.mean(np.asarray(e) ** 2)))


def cluster_draws(groups: np.ndarray, rng, n: int = N_BOOT) -> list[np.ndarray]:
    """Row positions of n bootstrap samples that resample whole groups."""
    pos = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    return [np.concatenate([pos[k] for k in rng.integers(0, len(pos), len(pos))]) for _ in range(n)]


def interval(values) -> list[float]:
    return np.percentile(values, [2.5, 97.5]).tolist()


def shapley(entry: float, degree: float, both: float) -> dict:
    """Split of the variance explained by both, averaging the two orders in which they can enter."""
    return {"entry": (entry + both - degree) / 2, "degree": (degree + both - entry) / 2}


# ---------------------------------------------------------------- A. students
def split(p: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training and test records; a student in two degrees is only in one of them."""
    tr_i, te_i = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(p, groups=p["student"]))
    tr, te = p.iloc[tr_i], p.iloc[te_i]
    return tr, te[te["degree"].isin(tr["degree"])]


def students(p: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    tr, te = split(p)
    draws = cluster_draws(te["degree"].to_numpy(), rng)
    sets = {"entry": (["entry"], []), "degree": ([], ["degree"]), "both": (["entry"], ["degree"])}
    y = te["gpa"].to_numpy()
    err = {"baseline": y - tr["gpa"].mean()}
    for name, (num, cat) in sets.items():
        err[f"ridge {name}"] = y - ridge(num, cat).fit(tr, tr["gpa"]).predict(te)
        err[f"boosting {name}"] = y - boosting(num, cat, KFold(5, shuffle=True, random_state=SEED)).fit(tr, tr["gpa"]).predict(te)
    out = {"n_train": len(tr), "n_test": len(te), "degrees": int(te["degree"].nunique()), "gpa": {}}
    for name, e in err.items():
        out["gpa"][name] = {"rmse": rmse(e), "r2": float(1 - np.sum(e ** 2) / np.sum(err["baseline"] ** 2))}
    for kind in ("ridge", "boosting"):
        a, b = err[f"{kind} entry"], err[f"{kind} both"]
        r2 = {s: out["gpa"][f"{kind} {s}"]["r2"] for s in sets}
        parts = [shapley(*(1 - np.sum(err[f"{kind} {s}"][i] ** 2) / np.sum(err["baseline"][i] ** 2) for s in sets)) for i in draws]
        out["gpa"][f"{kind} summary"] = {
            "rmse_change_when_degree_is_added": rmse(b) - rmse(a),
            "ci95": interval([rmse(b[i]) - rmse(a[i]) for i in draws]),
            "r2_split": shapley(*(r2[s] for s in sets)),
            "r2_degree_minus_entry_ci95": interval([s["degree"] - s["entry"] for s in parts])}
    cut = tr["gpa"].quantile(1 - TOP_SHARE)
    t_tr, t_te = (tr["gpa"] >= cut).astype(int), (te["gpa"] >= cut).astype(int).to_numpy()
    prob, out["top20"] = {}, {}
    for name, (num, cat) in sets.items():
        m = make_pipeline(features(num, cat), LogisticRegression(max_iter=2000)).fit(tr, t_tr)
        prob[name] = m.predict_proba(te)[:, 1]
        out["top20"][name] = {"auc": roc_auc_score(t_te, prob[name]), "log_loss": log_loss(t_te, prob[name])}
    gain = [roc_auc_score(t_te[i], prob["both"][i]) - roc_auc_score(t_te[i], prob["entry"][i]) for i in draws]
    out["top20"]["auc_gain_when_degree_is_added_ci95"] = interval(gain)
    # the last model knows both: same entrance mark, every degree
    size = tr["degree"].value_counts()
    typical = float(tr["entry"].median())
    same = pd.DataFrame({"degree": size.index, "entry": typical, "students": size.to_numpy()})
    same["p_top20"] = m.predict_proba(same)[:, 1]
    strong = m.predict_proba(same.assign(entry=typical + tr["entry"].std()))[:, 1]
    out["same_entry_mark"] = {"entry_mark": typical, "p_min": same["p_top20"].min(), "p_max": same["p_top20"].max(),
                              "p_q1": same["p_top20"].quantile(0.25), "p_median": same["p_top20"].median(),
                              "p_q3": same["p_top20"].quantile(0.75),
                              "median_ratio_of_one_sd_more_entry": float(np.median(strong / same["p_top20"]))}
    return out, same.sort_values("p_top20").reset_index(drop=True)


# ---------------------------------------------------------------- B. fields
def field_table() -> pd.DataFrame:
    """Field deviations with the entrance marks of LAG courses before (the same cohort only in four-year degrees)."""
    names = {"Nota media": "field_mean", "1º Cuartil": "field_q1", "3º Cuartil": "field_q3"}
    f = read_table("px_estu_grado_ni_media_ambito_tot", ["adm", "field", "sex", "ind", "period", "value"])
    f = f[(f["adm"] == "Total") & (f["sex"] == "Ambos sexos") & f["ind"].isin(names)].dropna(subset=["field"])
    f = f.assign(year=f["period"].str[:4].astype(int) + LAG, ind=f["ind"].map(names))
    f = f.pivot(index=["field", "year"], columns="ind", values="value")
    b = read_table("px_estu_grado_ni_media_rama_univ", ["univ", "adm", "branch", "sex", "ind", "period", "value"])
    b = b[(b["adm"] == "Total") & (b["sex"] == "Ambos sexos") & (b["ind"] == "Nota media") & (b["univ"] != "Total")]
    b = b.assign(year=b["period"].str[:4].astype(int) + LAG).set_index(["univ", "branch", "year"])["value"].rename("branch_mean")
    d = specific_deviation(load_spain())[["univ", "field", "year", "dev"]].assign(branch=lambda x: x["field"].map(RAMA))
    d = d.join(f, on=["field", "year"]).join(b, on=["univ", "branch", "year"]).dropna()
    d["uf"] = d["univ"] + "|" + d["field"]
    return d[d.groupby(["univ", "year"])["dev"].transform("size") > 1].reset_index(drop=True)


def centred(d: pd.DataFrame) -> pd.DataFrame:
    """Deviations and entry marks relative to all the fields of the same university and year."""
    c = ["dev"] + ENTRY
    return d.assign(**(d[c] - d.groupby(["univ", "year"])[c].transform("mean")))


def without(d: pd.DataFrame, f: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The other fields, and field f, both relative to the other fields only.

    Centring with f inside would give the other fields part of its deviation with the opposite sign.
    """
    c, key = ["dev"] + ENTRY, ["univ", "year"]
    rest, own = d[d["field"] != f], d[d["field"] == f]
    mean = rest.groupby(key)[c].mean()
    size = d.groupby(key).size().rename("n")
    own = own[["field", "uf"] + key].join(own[c] - mean.reindex(pd.MultiIndex.from_frame(own[key])).to_numpy()).join(size, on=key)
    return rest.assign(**(rest[c] - rest.groupby(key)[c].transform("mean"))), own


class FieldRidge:
    """Ridge on standardised inputs, with the penalty tuned by leaving out whole fields. Solved directly: few inputs, many fits."""
    alphas = np.logspace(-3, 5, 25)

    @staticmethod
    def solve(x, y, alphas, w=None):
        w = np.ones(len(y)) if w is None else w
        mx, my = np.average(x, axis=0, weights=w), np.average(y, weights=w)
        sd = np.sqrt(np.average((x - mx) ** 2, axis=0, weights=w))
        z = (x - mx) / sd
        a, b = z.T @ (w[:, None] * z), z.T @ (w * (y - my))
        return [(np.linalg.solve(a + k * np.eye(len(a)), b), mx, sd, my) for k in alphas]

    @staticmethod
    def value(fit, x):
        coef, mx, sd, my = fit
        return my + (np.asarray(x, float) - mx) / sd @ coef

    def fit(self, x, y, groups):
        x, y = np.asarray(x, float), np.asarray(y, float)
        errors = [[rmse(y[v] - self.value(f, x[v])) for f in self.solve(x[t], y[t], self.alphas)]
                  for t, v in GroupKFold(4).split(x, y, groups)]
        self.best_params_ = {"alpha": float(self.alphas[np.argmin(np.mean(errors, axis=0))])}
        self.fit_ = self.solve(x, y, [self.best_params_["alpha"]])[0]
        return self

    def predict(self, x):
        return self.value(self.fit_, x)


def entry_ridge(inputs):
    return FieldRidge()


def entry_boosting(inputs):
    return boosting(inputs, [], GroupKFold(4))


def predict_unseen(make, d: pd.DataFrame, f: str, inputs: list[str]) -> tuple[pd.Series, dict]:
    """Test-year predictions for field f, relative to all fields, by a model that never saw it."""
    rest, own = without(d, f)
    rest = rest[rest["year"].between(TRAIN_FROM, TEST_FROM - 1)]
    own = own[own["year"] >= TEST_FROM]
    if make is None:  # no information at all: the reference for the models below
        return pd.Series(0.0, index=own.index), {}
    m = make(inputs).fit(rest[inputs], rest["dev"], groups=rest["field"])
    return pd.Series(m.predict(own[inputs]) * (own["n"] - 1) / own["n"], index=own.index), m.best_params_


def left_out(make, d: pd.DataFrame, inputs: list[str] = ENTRY) -> pd.Series:
    jobs = Parallel(n_jobs=4 if make is entry_boosting else 1)(delayed(predict_unseen)(make, d, f, inputs) for f in sorted(d["field"].unique()))
    return pd.concat([x for x, _ in jobs])


def gap_over_fields(d: pd.DataFrame, inputs: list[str], n: int = 300) -> list[float]:
    """95% interval of the Mathematics minus Business residual when the training fields are resampled (ridge, tuned alpha)."""
    rng, parts = np.random.default_rng(SEED), {}
    for f in (MATH, BUSINESS):
        rest, own = without(d, f)
        rest = rest[rest["year"].between(TRAIN_FROM, TEST_FROM - 1)]
        parts[f] = (rest, own[own["year"] >= TEST_FROM], predict_unseen(entry_ridge, d, f, inputs)[1]["alpha"])
    draws = []
    names = np.array(sorted(set(d["field"]) - {MATH, BUSINESS}))
    for _ in range(n):
        weight = pd.Series(rng.multinomial(len(names), np.full(len(names), 1 / len(names))), index=names)
        res = {}
        for f, (rest, own, alpha) in parts.items():
            w = rest["field"].map(weight).fillna(1.0).to_numpy(float)  # the other one of the pair is always kept
            fit = FieldRidge.solve(rest[inputs].to_numpy(), rest["dev"].to_numpy(), [alpha], w)[0]
            res[f] = ((own["dev"] - FieldRidge.value(fit, own[inputs])) * (own["n"] - 1) / own["n"]).mean()
        draws.append(res[MATH] - res[BUSINESS])
    return interval(draws)


def fields(d: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    c = centred(d)
    tr, te = c[c["year"].between(TRAIN_FROM, TEST_FROM - 1)], c[c["year"] >= TEST_FROM]
    te = te[te["uf"].isin(tr["uf"])]
    ridge_name, boosting_name = "entry (ridge, field unseen)", "entry (boosting, field unseen)"
    pred = {"baseline": np.zeros(len(te)), ridge_name: left_out(entry_ridge, d).loc[te.index].to_numpy(),
            boosting_name: left_out(entry_boosting, d).loc[te.index].to_numpy(),
            "field (FIELD's common effect)": fit_predict("common_field", None, tr, te),
            "field and entry (ridge)": ridge(ENTRY, ["field"]).fit(tr, tr["dev"]).predict(te),
            "university-field profile (FIELD's shrunk profile)": fit_predict("shrunk_profile", SHRINKAGE, tr, te)}
    y, f = te["dev"].to_numpy(), te["field"].to_numpy()
    by_univ, by_field = cluster_draws(te["univ"].to_numpy(), rng), cluster_draws(f, rng)
    out = {"n_train": len(tr), "n_test": len(te), "universities": int(te["univ"].nunique()), "fields": int(te["field"].nunique()), "models": {}}
    for name, p in pred.items():
        e = y - p
        out["models"][name] = {"rmse": rmse(e), "r2": float(1 - np.sum(e ** 2) / np.sum(y ** 2)),
                               "rmse_minus_baseline_ci95_fields": interval([rmse(e[i]) - rmse(y[i]) for i in by_field])}
    a, b = y - pred["field (FIELD's common effect)"], y - pred["field and entry (ridge)"]
    out["rmse_change_when_entry_is_added_to_field"] = {"estimate": rmse(b) - rmse(a), "ci95": interval([rmse(b[i]) - rmse(a[i]) for i in by_univ])}
    gap = lambda e, g: e[g == MATH].mean() - e[g == BUSINESS].mean()
    out["observed_minus_predicted"], rows = {}, te[["field", "dev"]].copy()
    for name in (ridge_name, boosting_name):
        rows[name] = e = y - pred[name]
        rank = rows.groupby("field")[name].mean().rank()
        out["observed_minus_predicted"][name] = {
            "math": e[f == MATH].mean(), "business": e[f == BUSINESS].mean(), "math_minus_business": gap(e, f),
            "ci95_universities": interval([gap(e[i], f[i]) for i in by_univ]), "rank_math": rank[MATH], "rank_business": rank[BUSINESS]}
    out["ridge_by_inputs"] = {}
    for sample, t in (("all fields", d), ("without health", d[~d["field"].isin(HEALTH)])):
        for inputs in (["field_mean"], ["branch_mean"], ["field_mean", "branch_mean"], ["field_q1", "field_q3"],
                       ["field_mean", "field_q1", "field_q3"], ENTRY):
            k = centred(t).loc[lambda x: x["year"] >= TEST_FROM]
            e, g = (k["dev"] - left_out(entry_ridge, t, inputs).loc[k.index]).to_numpy(), k["field"].to_numpy()
            out["ridge_by_inputs"][f"{sample}: " + " + ".join(inputs)] = {
                "rmse": rmse(e), "rmse_if_all_fields_equal": rmse(k["dev"]), "math_minus_business": gap(e, g),
                "ci95_training_fields": gap_over_fields(t, inputs)}
    return out, rows.groupby("field").mean().sort_values(ridge_name)


def figure(same: pd.DataFrame, res: dict) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    r = res["students"]["gpa"]
    x = np.arange(3)
    for k, (kind, color) in enumerate((("ridge", "#2a6f97"), ("boosting", "#c0562b"))):
        ax[0].bar(x + 0.38 * k - 0.19, [100 * r[f"{kind} {s}"]["r2"] for s in ("entry", "degree", "both")], 0.36, color=color, label=kind.capitalize())
    ax[0].set_xticks(x, ["Entrance mark", "Degree", "Both"])
    ax[0].set_ylabel("GPA variance explained, new students (%)")
    ax[0].legend(frameon=False)
    ax[1].bar(np.arange(len(same)), 100 * same["p_top20"], color="#2a6f97")
    ax[1].axhline(100 * TOP_SHARE, color="grey", lw=0.8, ls="--")
    ax[1].set_xlabel(f"UPV degrees, with the entrance mark fixed ({res['students']['same_entry_mark']['entry_mark']:.1f})")
    ax[1].set_ylabel("Predicted chance of the top 20% (%)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"entry_or_degree.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    res = {}
    res["students"], same = students(upv_entry.students(upv_entry.load(), True))
    res["fields"], by_field = fields(field_table())
    same.round(4).to_csv(ROOT / "results" / "entry_or_degree_same_student.csv", index=False)
    by_field.round(4).to_csv(ROOT / "results" / "entry_or_degree_fields.csv")
    text = json.dumps(res, indent=2, default=float)
    (ROOT / "results" / "entry_or_degree_stats.json").write_text(text, encoding="utf-8")
    figure(same, res)
    print(text)
    print(by_field.round(3).to_string())


if __name__ == "__main__":
    main()
