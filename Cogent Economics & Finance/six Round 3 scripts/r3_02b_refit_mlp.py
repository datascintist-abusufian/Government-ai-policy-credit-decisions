"""Round 3, step 02b: correct the neural network's stopping rule.

Usage:  python r3_02b_refit_mlp.py

WHY  In step 02 the MLP used scikit-learn's built-in early stopping, which
     monitors ACCURACY. When about 12% of loans are charged off, accuracy barely
     moves, so training can stop after a few epochs. "converged" in step 02 only
     meant "stopped before the epoch limit".
WHAT The number of epochs is now chosen like every other setting: by mean ROC-AUC
     over the same four time-ordered folds. Inputs, grid, periods, seeds and the
     selection rule are unchanged. Logistic and HistGB are not refitted.
RULE Run once and report whichever way it goes. Report as a correction made
     after seeing Jan-Mar 2015 results and before opening any later period.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline

import r3_02_develop_models as s2

OUT, EPOCHS = s2.OUT, 60


def train_epochs(p, X, y, epochs, seed, Xv=None, yv=None):
    m = MLPClassifier(hidden_layer_sizes=tuple(p["layers"]), alpha=p["alpha"],
                      batch_size=512, learning_rate_init=1e-3, random_state=seed)
    aucs = []
    for _ in range(epochs):                      # one pass over the data per call
        m.partial_fit(X, y, classes=[0, 1])
        if Xv is not None:
            aucs.append(roc_auc_score(yv, m.predict_proba(Xv)[:, 1]))
    return m, aucs


def tune(d, num, cat):
    rows = []
    for k, (a, b) in enumerate(s2.FOLDS):
        tr, va = d[d["issue_month"] < a], d[d["issue_month"].between(a, b)]
        pre = s2.prep(num, cat).fit(tr)
        Xt, Xv = pre.transform(tr), pre.transform(va)
        for layers, alpha in s2.MLP_GRID:
            p = {"layers": layers, "alpha": alpha}
            _, aucs = train_epochs(p, Xt, tr["y"], EPOCHS, s2.SEED, Xv, va["y"])
            rows += [(k, json.dumps(p), e, v) for e, v in enumerate(aucs, 1)]
    r = pd.DataFrame(rows, columns=["fold", "settings", "epochs", "auc"])
    settings, epochs = r.groupby(["settings", "epochs"], sort=False)["auc"].mean().idxmax()
    return {**json.loads(settings), "epochs": int(epochs)}, r


def refit(p, d, num, cat, seed):
    pre = s2.prep(num, cat).fit(d)
    m, _ = train_epochs(p, pre.transform(d), d["y"], p["epochs"], seed)
    return make_pipeline(pre, m)


def main():
    t0 = time.time()
    with open(OUT / "01_manifest.json") as f:
        man = json.load(f)
    num, cat = man["main_inputs"][:-3], man["main_inputs"][-3:]
    df = pd.read_pickle(OUT / "cohort.pkl")
    df = df[df["period"].isin(["train", "select"])]      # later periods dropped here
    df = df[df["y"].notna()].copy()
    df["y"] = df["y"].astype(int)
    for v in cat:
        df[v] = df[v].astype(object).where(df[v].notna(), "missing").astype(str)
    df["home_ownership"] = df["home_ownership"].replace({"NONE": "OTHER", "ANY": "OTHER"})
    tr = df[df["period"] == "train"].reset_index(drop=True)
    se = df[df["period"] == "select"].reset_index(drop=True)
    old = pd.read_pickle(OUT / "02_select_predictions.pkl")
    ys = se["y"].to_numpy()
    assert np.array_equal(ys, old["y"].to_numpy()), "step 02 predictions do not match the cohort"

    best, r = tune(tr, num, cat)
    r.to_csv(OUT / "02b_mlp_tuning.csv", index=False)
    cv = r.groupby(["settings", "epochs"])["auc"].mean().max()
    s2.say(t0, f"tuned mlp {best}  CV AUC {cv:.4f}"
               + ("  (epoch limit reached)" if best["epochs"] == EPOCHS else ""))
    m = refit(best, tr, num, cat, s2.SEED)
    pred = {"logistic": old["logistic"].to_numpy(), "histgb": old["histgb"].to_numpy(),
            "mlp_step02": old["mlp"].to_numpy(), "mlp_corrected": m.predict_proba(se)[:, 1]}
    res = pd.DataFrame({k: s2.scores(ys, p) for k, p in pred.items()}).T
    res.to_csv(OUT / "02b_selection_scores.csv")
    print("\nJAN-MAR 2015 SELECTION PERIOD\n" + res.round(4).to_string() + "\n")

    print("ROC-AUC differences, paired bootstrap 95% interval")
    auc = res["roc_auc"]
    low = {}
    for x, z in [("histgb", "logistic"), ("mlp_corrected", "logistic"), ("histgb", "mlp_corrected")]:
        lo, hi = s2.paired_boot(ys, pred[x], pred[z], 1000)
        low[x, z] = lo
        print(f"   {x} minus {z}: {auc[x] - auc[z]:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    top = auc[["logistic", "histgb", "mlp_corrected"]].idxmax()
    chosen = top if top == "logistic" or low[top, "logistic"] > 0 else "logistic"
    print(f"\n   Highest AUC: {top}   SELECTED BY THE SAME RULE: {chosen}\n")
    joblib.dump(m, OUT / "02b_mlp.joblib")
    with open(OUT / "02b_manifest.json", "w") as f:
        json.dump({"settings": best, "selected": chosen, "note": __doc__}, f, indent=2)

    orders = [np.random.default_rng(1000 + k).permutation(len(tr)) for k in range(10)]
    rows = []
    for frac in s2.SIZES:
        n = int(round(frac * len(tr)))
        p, _ = tune(tr.iloc[orders[0][:n]], num, cat)
        for k, o in enumerate(orders):
            q = refit(p, tr.iloc[o[:n]], num, cat, 1000 + k).predict_proba(se)[:, 1]
            rows.append({"n": n, "repeat": k, "model": "mlp_corrected",
                         "settings": json.dumps(p), **s2.scores(ys, q)})
        pd.DataFrame(rows).to_csv(OUT / "02b_training_size.csv", index=False)
        s2.say(t0, f"  n = {n:,} done  {p}")
    z = pd.read_csv(OUT / "02_training_size.csv")
    z = pd.concat([z[z["model"] != "mlp"], pd.DataFrame(rows)])
    s = z.groupby(["n", "model"])["roc_auc"].agg(["mean", "std", "min", "max"]).round(4)
    w = z.reset_index(drop=True)
    w = w.loc[w.groupby(["n", "repeat"])["roc_auc"].idxmax()]
    print("\nTRAINING-SIZE STUDY, CORRECTED (ROC-AUC on Jan-Mar 2015)\n" + s.to_string())
    print("\nTimes each model ranked first\n" + pd.crosstab(w["n"], w["model"]).to_string())
    s2.say(t0, f"Done. Saved in: {OUT.resolve()}")


if __name__ == "__main__":
    main()
