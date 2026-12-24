"""Round 3, step 03: recalibrate, set thresholds, then lock the design.

Usage:  python r3_03_calibrate_threshold.py

The test loans (Sep-Dec 2015) are dropped as soon as the file is loaded.

RULES FIXED BEFORE RUNNING
  Recalibration  logit(P(y=1)) = a + b*logit(raw), fitted on Apr-Jun 2015 only.
  Policy         a loan is declined if its recalibrated risk >= threshold.
  Loan value     cash received - collection fee - amount lent (undiscounted, before
                 investor fees). A declined loan is worth 0.
  Main threshold the value-maximising threshold on Jul-Aug 2015 at a 0% required
                 return. "Decline nothing" is always one of the options.
  Sensitivity    (a) break-even threshold G/(G+L), with G = mean gain on repaid and
                 L = mean loss on charged-off loans in Apr-Jun 2015;
                 (b) capacity limits: the riskiest 5%, 10% and 20% of Jul-Aug 2015;
                 (c) required returns of 5% and 10% of the amount lent.
"""
import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

import r3_02_develop_models as s2
# Step 02 saved its models while running as a script, so these two names must
# exist here for the file to load.
from r3_02_develop_models import Scorecard, signed_log  # noqa: F401

OUT = s2.OUT
MAIN = ["histgb", "logistic"]
OTHERS = ["mlp", "scorecard", "grade_only", "rate_only", "histgb_wide"]
CAPACITY = [0.05, 0.10, 0.20]
RETURNS = [0.0, 0.05, 0.10]


def load(periods):
    with open(OUT / "01_manifest.json") as f:
        man = json.load(f)
    num, cat = man["main_inputs"][:-3], man["main_inputs"][-3:]
    df = pd.read_pickle(OUT / "cohort.pkl")
    df = df[df["period"].isin(periods) & df["y"].notna()].copy()
    df["y"] = df["y"].astype(int)
    for v in cat + ["grade"]:
        df[v] = df[v].astype(object).where(df[v].notna(), "missing").astype(str)
    df["home_ownership"] = df["home_ownership"].replace({"NONE": "OTHER", "ANY": "OTHER"})
    return df.reset_index(drop=True), num, cat, num + man["wide_inputs"]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def recal_fit(y, p):
    m = LogisticRegression(C=1e9, max_iter=1000).fit(logit(p)[:, None], y)
    return float(m.intercept_[0]), float(m.coef_[0, 0])


def recal(p, ab):
    return 1 / (1 + np.exp(-(ab[0] + ab[1] * logit(p))))


def best_threshold(p, value):
    """Value-maximising threshold; returns 1.01 (decline nothing) if none helps."""
    cuts = np.unique(np.quantile(p, np.linspace(0, 1, 401)))
    order = np.argsort(p)
    cum = np.concatenate([[0], np.cumsum(value[order])])
    kept = cum[np.searchsorted(p[order], cuts, side="left")]   # funds loans with p < cut
    i = int(np.argmax(kept))
    return float(cuts[i]) if kept[i] > cum[-1] else 1.01


def policy(p, t, y, value):
    d = p >= t
    n = len(y)
    return {"threshold": t, "declined_%": 100 * d.mean(),
            "chargeoffs_avoided_%": 100 * d[y == 1].mean(),
            "good_loans_declined_%": 100 * d[y == 0].mean(),
            "precision_%": 100 * y[d].mean() if d.any() else np.nan,
            "gain_vs_fund_all_$per_loan": -value[d].sum() / n}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    t0 = time.time()
    df, num, cat, wide = load(["train", "select", "calibrate", "threshold"])
    part = {k: df[df["period"] == k].reset_index(drop=True) for k in df["period"].unique()}
    s2.say(t0, "loans: " + ", ".join(f"{k} {len(v):,}" for k, v in part.items()))

    models = joblib.load(OUT / "02_models.joblib")
    models["mlp"] = joblib.load(OUT / "02b_mlp.joblib")
    with open(OUT / "02_manifest.json") as f:
        best = json.load(f)["settings"]
    s2.MAX_EPOCHS = 100
    models["histgb_wide"], _ = s2.fit("histgb", best["histgb"], part["train"],
                                      part["train"]["y"], wide, cat)
    joblib.dump(models["histgb_wide"], OUT / "03_histgb_wide.joblib")
    names = MAIN + OTHERS
    raw = {k: {m: models[m].predict_proba(d)[:, 1] for m in names} for k, d in part.items()}

    # 1. Recalibration on Apr-Jun, checked on Jul-Aug, which it has not seen
    ab = {m: recal_fit(part["calibrate"]["y"], raw["calibrate"][m]) for m in names}
    cal = {k: {m: recal(raw[k][m], ab[m]) for m in names} for k in raw}
    y = part["threshold"]["y"].to_numpy()
    rows = []
    for m in names:
        for kind, p in [("raw", raw["threshold"][m]), ("recalibrated", cal["threshold"][m])]:
            a, b = recal_fit(y, p)
            rows.append((m, kind, p.mean(), y.mean(), 100 * (y.mean() - p.mean()),
                         brier_score_loss(y, p), log_loss(y, p), roc_auc_score(y, p), a, b))
    c = pd.DataFrame(rows, columns=["model", "scale", "mean_pred", "observed", "gap_pp",
                                    "brier", "log_loss", "roc_auc", "cal_intercept", "cal_slope"])
    c.to_csv(OUT / "03_calibration.csv", index=False)
    print("\n1. CALIBRATION ON JUL-AUG 2015 (not used to fit the recalibration)")
    print(c.round(4).to_string(index=False))
    print("   Recalibration a, b: " + "; ".join(f"{m} {v[0]:.3f}, {v[1]:.3f}" for m, v in ab.items()))

    # 2. Raw under-prediction by issue month
    rows = []
    for k, d in part.items():
        for mo, i in d.groupby("issue_month").groups.items():
            rows.append({"period": k, "issue_month": mo, "loans": len(i),
                         "observed_%": 100 * d["y"].iloc[i].mean(),
                         **{f"{m}_raw_%": 100 * raw[k][m][i].mean() for m in MAIN},
                         **{f"{m}_recal_%": 100 * cal[k][m][i].mean() for m in MAIN}})
    v = pd.DataFrame(rows).sort_values("issue_month")
    v.to_csv(OUT / "03_vintage_calibration.csv", index=False)
    print("\n2. PREDICTED AND OBSERVED CHARGE-OFF RATE BY ISSUE MONTH (train months are in-sample)")
    print(v.round(2).to_string(index=False))

    # 3. Economics and thresholds
    money = {k: d["net_cash"].to_numpy(float) for k, d in part.items()}
    lent = {k: d["funded_amnt"].to_numpy(float) for k, d in part.items()}
    print("\n3. MEAN VALUE PER LOAN ($)")
    for k in part:
        yy = part[k]["y"].to_numpy()
        g, l = money[k][yy == 0].mean(), -money[k][yy == 1].mean()
        print(f"   {k:10s} gain if repaid {g:8,.0f}   loss if charged off {l:8,.0f}   "
              f"ratio {l / g:.2f}   all loans {money[k].mean():6,.0f}")
    yc = part["calibrate"]["y"].to_numpy()
    G, L = money["calibrate"][yc == 0].mean(), -money["calibrate"][yc == 1].mean()
    breakeven = float(G / (G + L))

    lock, rows = {}, []
    val, amt = money["threshold"], lent["threshold"]
    rng = np.random.default_rng(s2.SEED)
    for m in names:
        p = cal["threshold"][m]
        th = {f"value_return_{int(100 * r)}%": best_threshold(p, val - r * amt) for r in RETURNS}
        th["break_even"] = breakeven
        th.update({f"capacity_{int(100 * q)}%": float(np.quantile(p, 1 - q)) for q in CAPACITY})
        boot = []
        for _ in range(300):
            i = rng.integers(0, len(p), len(p))
            boot.append(best_threshold(p[i], val[i]))
        spread = [float(x) for x in np.percentile(boot, [5, 50, 95])]
        lock[m] = {"recalibration": ab[m], "thresholds": th, "main_threshold_bootstrap_5_50_95": spread}
        for rule, t in th.items():
            r = float(rule.split("_")[-1][:-1]) / 100 if rule.startswith("value") else 0.0
            rows.append({"model": m, "rule": rule, **policy(p, t, y, val - r * amt)})
    q = pd.DataFrame(rows)
    q.to_csv(OUT / "03_threshold_policies.csv", index=False)
    print(f"\n   Break-even threshold from Apr-Jun 2015: {breakeven:.4f}")
    print("\n4. POLICIES ON JUL-AUG 2015 (thresholds were chosen here, so gains are optimistic)")
    print("   threshold 1.01 = decline nothing; gains use each rule's own required return")
    print(q.round(3).to_string(index=False))
    print("\n   How stable is the main threshold? (5th, 50th, 95th percentile over 300 resamples)")
    for m in names:
        print(f"   {m:12s} " + ", ".join(f"{x:.3f}" for x in lock[m]["main_threshold_bootstrap_5_50_95"]))

    files = ["cohort.pkl", "02_models.joblib", "02b_mlp.joblib", "03_histgb_wide.joblib"]
    with open(OUT / "03_LOCKED_DESIGN.json", "w") as f:
        json.dump({"rules": __doc__, "main_models": MAIN, "other_models": OTHERS, "models": lock,
                   "locked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "sha256": {x: sha(OUT / x) for x in files},
                   "final_test_plan": {
                       "period": "Sep-Dec 2015, opened once",
                       "primary": "histgb minus logistic: ROC-AUC, Brier score (recalibrated) and "
                                  "value per loan at each model's main threshold",
                       "secondary": "each model against scorecard, grade_only, rate_only and fund-all",
                       "calibration": "raw and recalibrated; mean gap, intercept, slope, by month",
                       "decision_curve": "net benefit at threshold probabilities 0.05 to 0.40",
                       "intervals": "95% percentile, 2000 paired loan-level resamples; training "
                                    "variability reported separately from step 02",
                   }}, f, indent=2)
    print(f"\n   Design locked: {(OUT / '03_LOCKED_DESIGN.json').resolve()}")
    s2.say(t0, "Done. The test period has not been opened.")


if __name__ == "__main__":
    main()
