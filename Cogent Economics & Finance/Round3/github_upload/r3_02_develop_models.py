"""Round 3, step 02: tune, compare and select models.

Usage:  python r3_02_develop_models.py          (add --quick for a short trial run)

Reads r3_outputs/cohort.pkl. Only the "train" and "select" periods are used; the
calibrate, threshold and test loans are dropped as soon as the file is loaded.

RULES FIXED BEFORE ANY MODEL IS FITTED
  Tuning     mean ROC-AUC over four expanding-window folds inside the train
             period; every fold is trained on earlier months than it is scored on.
  Selection  highest ROC-AUC on Jan-Mar 2015. If the paired bootstrap 95%
             interval for its lead over logistic regression includes zero,
             logistic regression is selected as the simpler model.
  Always     logistic and HistGB are both carried forward to recalibration.
  Fitting    all preprocessing is fitted on the training rows of that fit only.
"""
import argparse
import importlib.metadata as md
import json
import platform
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

OUT = Path("r3_outputs")
LOG_VARS = ["annual_inc", "revol_bal"]
FOLDS = [("2013-03", "2013-05"), ("2013-06", "2013-08"),
         ("2013-09", "2013-11"), ("2013-12", "2014-02")]
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
LEAVES = [8, 15, 31]
MLP_GRID = [((32,), 1e-4), ((32,), 1e-2), ((64, 32), 1e-4), ((64, 32), 1e-2)]
SIZES = [0.10, 0.20, 0.40, 0.80]
SEED = 42


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


class Scorecard(TransformerMixin, BaseEstimator):
    """Weight-of-evidence bins: quintiles for numbers, levels for categories."""

    def __init__(self, num, cat):
        self.num, self.cat = num, cat

    def _bin(self, X, v):
        if v in self.cat:
            return X[v].astype(str)
        b = np.searchsorted(self.edges_[v], X[v].to_numpy(float), side="left").astype(str)
        return pd.Series(np.where(X[v].isna(), "missing", b), index=X.index)

    def fit(self, X, y):
        y = np.asarray(y)
        self.edges_ = {v: np.unique(np.nanquantile(X[v], [.2, .4, .6, .8])) for v in self.num}
        self.woe_ = {}
        for v in self.num + self.cat:
            t = pd.crosstab(self._bin(X, v), y).reindex(columns=[0, 1], fill_value=0) + 0.5
            self.woe_[v] = np.log((t[0] / t[0].sum()) / (t[1] / t[1].sum()))
        return self

    def transform(self, X):
        return np.column_stack([self._bin(X, v).map(self.woe_[v]).fillna(0).to_numpy(float)
                                for v in self.num + self.cat])


def prep(num, cat):
    logs = [v for v in num if v in LOG_VARS]
    rest = [v for v in num if v not in LOG_VARS]
    parts = [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                   min_frequency=50), cat)]
    if rest:
        parts.append(("num", make_pipeline(SimpleImputer(strategy="median"),
                                           StandardScaler()), rest))
    if logs:
        parts.append(("log", make_pipeline(SimpleImputer(strategy="median"),
                                           FunctionTransformer(signed_log),
                                           StandardScaler()), logs))
    return ColumnTransformer(parts)


def estimator(family, p, seed=SEED):
    if family == "logistic":
        return LogisticRegression(C=p["C"], max_iter=2000)
    if family == "histgb":
        return HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=p["iters"], max_leaf_nodes=p["leaves"],
            min_samples_leaf=200, l2_regularization=1.0, early_stopping=False,
            random_state=seed)
    return MLPClassifier(hidden_layer_sizes=tuple(p["layers"]), alpha=p["alpha"],
                         batch_size=512, learning_rate_init=1e-3, max_iter=MAX_EPOCHS,
                         early_stopping=True, n_iter_no_change=5, random_state=seed)


def fit(family, p, X, y, num, cat, seed=SEED):
    """Return the fitted pipeline and whether the optimiser converged."""
    m = make_pipeline(prep(num, cat), estimator(family, p, seed))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        m.fit(X, y)
    return m, not any(issubclass(x.category, ConvergenceWarning) for x in w)


def tune(family, d, num, cat, folds):
    """Time-ordered cross-validation. Returns the best settings and all scores."""
    rows = []
    for k, (a, b) in enumerate(folds):
        tr, va = d[d["issue_month"] < a], d[d["issue_month"].between(a, b)]
        pre = prep(num, cat).fit(tr)
        Xt, Xv = pre.transform(tr), pre.transform(va)
        yt, yv = tr["y"].to_numpy(), va["y"].to_numpy()
        if family == "histgb":
            for lv in LEAVES:
                m = estimator(family, {"iters": MAX_TREES, "leaves": lv}).fit(Xt, yt)
                for i, pr in enumerate(m.staged_predict_proba(Xv), 1):
                    if i % 25 == 0:
                        rows.append((k, json.dumps({"iters": i, "leaves": lv}),
                                     roc_auc_score(yv, pr[:, 1]), True))
            continue
        grid = ([{"C": c} for c in C_GRID] if family == "logistic" else
                [{"layers": l, "alpha": a_} for l, a_ in MLP_GRID])
        for p in grid:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", ConvergenceWarning)
                m = estimator(family, p).fit(Xt, yt)
            ok = not any(issubclass(x.category, ConvergenceWarning) for x in w)
            rows.append((k, json.dumps(p), roc_auc_score(yv, m.predict_proba(Xv)[:, 1]), ok))
    r = pd.DataFrame(rows, columns=["fold", "settings", "auc", "converged"])
    r.insert(0, "family", family)
    best = r.groupby("settings", sort=False)["auc"].mean().idxmax()
    return json.loads(best), r


def scores(y, p):
    return {"roc_auc": roc_auc_score(y, p), "avg_precision": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, p),
            "mean_prediction": float(np.mean(p)), "observed_rate": float(np.mean(y))}


def paired_boot(y, a, b, reps, seed=SEED):
    rng, n = np.random.default_rng(seed), len(y)
    d = []
    for _ in range(reps):
        i = rng.integers(0, n, n)
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return np.percentile(d, [2.5, 97.5])


def say(t0, msg):
    print(f"[{(time.time() - t0) / 60:5.1f} min] {msg}", flush=True)


def main():
    global MAX_TREES, MAX_EPOCHS
    a = argparse.ArgumentParser()
    a.add_argument("--quick", action="store_true")
    quick = a.parse_args().quick
    MAX_TREES, MAX_EPOCHS = (50, 8) if quick else (600, 100)
    repeats, boots = (2, 50) if quick else (10, 1000)
    folds = FOLDS[-2:] if quick else FOLDS
    tag = "02_quick" if quick else "02"
    t0 = time.time()

    man = json.load(open(OUT / "01_manifest.json"))
    num, cat = man["main_inputs"][:-3], man["main_inputs"][-3:]
    wide = num + man["wide_inputs"]
    df = pd.read_pickle(OUT / "cohort.pkl")
    df = df[df["period"].isin(["train", "select"])]      # later periods dropped here
    dropped = int(df["y"].isna().sum())
    df = df[df["y"].notna()].copy()
    df["y"] = df["y"].astype(int)
    for v in cat + ["grade"]:
        df[v] = df[v].astype(object).where(df[v].notna(), "missing").astype(str)
    df["home_ownership"] = df["home_ownership"].replace({"NONE": "OTHER", "ANY": "OTHER"})
    tr = df[df["period"] == "train"].reset_index(drop=True)
    se = df[df["period"] == "select"].reset_index(drop=True)
    ys = se["y"].to_numpy()
    say(t0, f"train {len(tr):,} loans, select {len(se):,} loans, "
            f"{dropped} unresolved left out{'  (QUICK TRIAL)' if quick else ''}")

    # 1. Tuning
    best, cv = {}, []
    for f in ["logistic", "histgb", "mlp"]:
        best[f], r = tune(f, tr, num, cat, folds)
        cv.append(r)
        s = r[r["settings"] == json.dumps(best[f])]
        say(t0, f"tuned {f:8s} {best[f]}  CV AUC {s.auc.mean():.4f} "
                f"(folds {s.auc.min():.4f}-{s.auc.max():.4f})  converged: {bool(s.converged.all())}")
    pd.concat(cv).to_csv(OUT / f"{tag}_tuning.csv", index=False)

    # 2. Refit on the whole train period; score Jan-Mar 2015
    models, conv = {}, {}
    for f in best:
        models[f], conv[f] = fit(f, best[f], tr, tr["y"], num, cat)
    models["scorecard"] = make_pipeline(Scorecard(num, cat), LogisticRegression(C=1e6, max_iter=2000))
    models["grade_only"] = make_pipeline(prep([], ["grade"]), LogisticRegression(C=1e6, max_iter=2000))
    models["rate_only"] = make_pipeline(
        ColumnTransformer([("rate", StandardScaler(), ["int_rate"])]),
        LogisticRegression(C=1e6, max_iter=2000))
    for f in ["scorecard", "grade_only", "rate_only"]:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            models[f].fit(tr, tr["y"])
        conv[f] = not any(issubclass(x.category, ConvergenceWarning) for x in w)
    pred = {f: m.predict_proba(se)[:, 1] for f, m in models.items()}
    for f in ["logistic", "histgb"]:                     # wider inputs, sensitivity only
        m, conv[f + "_wide"] = fit(f, best[f], tr, tr["y"], wide, cat)
        pred[f + "_wide"] = m.predict_proba(se)[:, 1]
    res = pd.DataFrame({f: scores(ys, p) for f, p in pred.items()}).T
    res["converged"] = pd.Series(conv)
    say(t0, "all models fitted\n\nJAN-MAR 2015 SELECTION PERIOD (raw, not recalibrated)\n"
        + res.round(4).to_string() + "\n")

    # 3. Paired differences and the selection rule
    rows = []
    for f in [x for x in pred if x != "logistic"]:
        lo, hi = paired_boot(ys, pred[f], pred["logistic"], boots)
        rows.append((f, res.roc_auc[f] - res.roc_auc["logistic"], lo, hi))
    diff = pd.DataFrame(rows, columns=["model", "auc_minus_logistic", "low", "high"])
    top = res.loc[["logistic", "histgb", "mlp"], "roc_auc"].idxmax()
    chosen = top
    if top != "logistic" and diff.set_index("model").loc[top, "low"] <= 0:
        chosen = "logistic"
    res.to_csv(OUT / f"{tag}_selection_scores.csv")
    diff.to_csv(OUT / f"{tag}_selection_differences.csv", index=False)
    say(t0, "ROC-AUC minus logistic, paired bootstrap 95% interval\n" + diff.round(4).to_string(index=False)
        + f"\n\n   Highest AUC: {top}   SELECTED BY THE RULE: {chosen}\n")

    joblib.dump(models, OUT / f"{tag}_models.joblib")
    pd.DataFrame({"issue_month": se["issue_month"], "y": ys, **pred}).to_pickle(
        OUT / f"{tag}_select_predictions.pkl")
    sc, lr = models["scorecard"][0], models["scorecard"][-1]
    pts = [(v, b, w, round(20 / np.log(2) * -c * w, 1))
           for v, c in zip(num + cat, lr.coef_[0]) for b, w in sc.woe_[v].items()]
    pd.DataFrame(pts, columns=["input", "bin", "woe", "points"]).to_csv(
        OUT / f"{tag}_scorecard_points.csv", index=False)
    json.dump({"settings": best, "selected": chosen, "carried_forward": ["logistic", "histgb"],
               "rules": __doc__, "folds": folds, "seed": SEED, "quick": quick,
               "python": platform.python_version(), "sklearn": sklearn.__version__},
              open(OUT / f"{tag}_manifest.json", "w"), indent=2)
    (OUT / "requirements_lock.txt").write_text("\n".join(sorted(
        {f"{x.metadata['Name']}=={x.version}" for x in md.distributions() if x.metadata["Name"]},
        key=str.lower)) + "\n", encoding="utf-8")

    # 4. Repeated nested subsampling, settings retuned once at every size
    say(t0, f"training-size study: {len(SIZES)} sizes x {repeats} repeats x 3 models")
    orders = [np.random.default_rng(1000 + r).permutation(len(tr)) for r in range(repeats)]
    rows = []
    for frac in SIZES:
        n = int(round(frac * len(tr)))
        first = tr.iloc[orders[0][:n]]
        sett = {f: tune(f, first, num, cat, folds)[0] for f in best}
        for r, o in enumerate(orders):
            d = tr.iloc[o[:n]]
            for f in best:
                m, ok = fit(f, sett[f], d, d["y"], num, cat, seed=1000 + r)
                p = m.predict_proba(se)[:, 1]
                rows.append({"n": n, "repeat": r, "model": f, "converged": ok,
                             "settings": json.dumps(sett[f]), **scores(ys, p)})
            pd.DataFrame(rows).to_csv(OUT / f"{tag}_training_size.csv", index=False)
        say(t0, f"  n = {n:,} done")
    z = pd.DataFrame(rows)
    s = z.groupby(["n", "model"]).agg(auc_mean=("roc_auc", "mean"), auc_sd=("roc_auc", "std"),
                                      auc_min=("roc_auc", "min"), auc_max=("roc_auc", "max"),
                                      converged=("converged", "mean")).round(4)
    first_place = z.loc[z.groupby(["n", "repeat"])["roc_auc"].idxmax()]
    wins = pd.crosstab(first_place["n"], first_place["model"])
    print("\nTRAINING-SIZE STUDY (ROC-AUC on Jan-Mar 2015)\n" + s.to_string())
    print("\nTimes each model ranked first\n" + wins.to_string())
    say(t0, f"Done. Saved in: {OUT.resolve()}")


if __name__ == "__main__":
    main()
