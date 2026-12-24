"""Round 3, step 04: open the test period (Sep-Dec 2015) once and report everything.

Usage:  python r3_04_final_test.py

Models, recalibration and thresholds come from 03_LOCKED_DESIGN.json; nothing is
fitted or chosen here. The script stops if any locked file has changed, or if the
test has already been opened. Items marked "extra" were not in the locked plan and
must be described that way in the paper.
"""
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

import r3_02_develop_models as s2
import r3_03_calibrate_threshold as s3
# Needed to load the models that step 02 saved while running as a script.
from r3_02_develop_models import Scorecard, signed_log  # noqa: F401

OUT, REPS = s2.OUT, 2000
MAIN_RULE = "value_return_0%"


class FastAUC:
    """ROC-AUC for bootstrap weights; ties count one half."""

    def __init__(self, y, p):
        self.o = np.argsort(p, kind="stable")
        s = p[self.o]
        self.start = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
        self.y = y[self.o].astype(float)

    def __call__(self, w):
        w = w[self.o]
        pos = np.add.reduceat(w * self.y, self.start)
        neg = np.add.reduceat(w * (1 - self.y), self.start)
        return float((pos * (np.cumsum(neg) - neg / 2)).sum() / (pos.sum() * neg.sum()))


def net_benefit(y, p, t):
    d = p >= t
    return (d & (y == 1)).mean() - (d & (y == 0)).mean() * t / (1 - t)


def show(title, table, digits=4, index=False):
    print(f"\n{title}\n" + table.round(digits).to_string(index=index))


def main():
    t0 = time.time()
    done = OUT / "04_TEST_OPENED.json"
    if done.exists():
        sys.exit(f"The test period was already opened. See {done.resolve()}")
    with open(OUT / "03_LOCKED_DESIGN.json") as f:
        lock = json.load(f)
    changed = [n for n, h in lock["sha256"].items() if s3.sha(OUT / n) != h]
    if changed:
        sys.exit(f"Stopped: these files changed after the design was locked: {changed}")
    print(f"Locked files verified (design locked {lock['locked_at']}).")

    models = joblib.load(OUT / "02_models.joblib")
    models["mlp"] = joblib.load(OUT / "02b_mlp.joblib")
    models["histgb_wide"] = joblib.load(OUT / "03_histgb_wide.joblib")
    names = lock["main_models"] + lock["other_models"]
    df, *_ = s3.load(["test"])
    y = df["y"].to_numpy()
    value = df["net_cash"].to_numpy(float)
    lent = df["funded_amnt"].to_numpy(float)
    n = len(y)
    raw = {m: models[m].predict_proba(df)[:, 1] for m in names}
    cal = {m: s3.recal(raw[m], lock["models"][m]["recalibration"]) for m in names}
    main_t = {m: lock["models"][m]["thresholds"][MAIN_RULE] for m in names}
    gain = {m: np.where(cal[m] >= main_t[m], -value, 0.0) for m in names}   # against fund-all
    with open(done, "w") as f:
        json.dump({"opened_at": time.strftime("%Y-%m-%d %H:%M:%S"), "loans": n,
                   "design_locked_at": lock["locked_at"]}, f, indent=2)
    pd.DataFrame({"issue_month": df["issue_month"], "y": y, "net_cash": value, "funded_amnt": lent,
                  **{f"raw_{m}": raw[m] for m in names}, **{f"cal_{m}": cal[m] for m in names}}
                 ).to_pickle(OUT / "04_test_predictions.pkl")
    s2.say(t0, f"TEST PERIOD OPENED: {n:,} loans, {y.sum():,} charged off ({100 * y.mean():.2f}%), "
               f"mean value {value.mean():,.0f} dollars per loan")

    # 1. Performance and calibration
    c, *_ = s3.load(["calibrate"])
    base = c["y"].mean()                         # constant forecast known before the test
    b0 = brier_score_loss(y, np.full(n, base))
    rows = []
    for m in names:
        for kind, p in [("raw", raw[m]), ("recalibrated", cal[m])]:
            a, b = s3.recal_fit(y, p)
            br = brier_score_loss(y, p)
            rows.append({"model": m, "scale": kind, "roc_auc": roc_auc_score(y, p),
                         "avg_prec": average_precision_score(y, p), "brier": br,
                         "skill_%": 100 * (1 - br / b0), "log_loss": log_loss(y, p),
                         "mean_pred_%": 100 * p.mean(), "gap_pp": 100 * (y.mean() - p.mean()),
                         "intercept": a, "slope": b})
    perf = pd.DataFrame(rows)
    perf.to_csv(OUT / "04_performance.csv", index=False)
    show("1. PERFORMANCE AND CALIBRATION (skill_% is an extra: Brier skill against a constant "
         f"{100 * base:.2f}% forecast)", perf)

    # 2. Paired bootstrap
    auc = {m: FastAUC(y, cal[m]) for m in names}
    sq = {m: (cal[m] - y) ** 2 for m in names}
    sq_raw = {m: (raw[m] - y) ** 2 for m in lock["main_models"]}
    stat = {("auc", m): (lambda w, m=m: auc[m](w)) for m in names}
    stat |= {("brier", m): (lambda w, m=m: w @ sq[m] / n) for m in names}
    stat |= {("brier_raw", m): (lambda w, m=m: w @ sq_raw[m] / n) for m in sq_raw}
    stat |= {("gap_pp", m): (lambda w, m=m: 100 * (w @ (y - cal[m])) / n) for m in names}
    stat |= {("value", m): (lambda w, m=m: w @ gain[m] / n) for m in names}
    keys = list(stat)
    one = np.ones(n)
    point = np.array([stat[k](one) for k in keys])
    rng = np.random.default_rng(s2.SEED)
    boot = np.empty((REPS, len(keys)))
    for r in range(REPS):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        boot[r] = [stat[k](w) for k in keys]
    ix = {k: i for i, k in enumerate(keys)}

    def ci(a, b=None):
        d = boot[:, ix[a]] - (boot[:, ix[b]] if b else 0)
        v = point[ix[a]] - (point[ix[b]] if b else 0)
        return v, *np.percentile(d, [2.5, 97.5])

    rows = []
    for other in ["logistic", "scorecard", "grade_only", "rate_only", "mlp", "histgb_wide"]:
        role = {"logistic": "PRIMARY", "mlp": "extra", "histgb_wide": "extra"}.get(other, "secondary")
        for s, lab in [("auc", "ROC-AUC"), ("brier", "Brier, recalibrated"), ("value", "value, $ per loan")]:
            rows.append((role, f"histgb minus {other}", lab, *ci((s, "histgb"), (s, other))))
    for m in names:
        rows.append(("secondary", f"{m} minus fund-all", "value, $ per loan", *ci(("value", m))))
    for m in lock["main_models"]:
        rows.append(("secondary", f"{m}: recalibrated minus raw", "Brier", *ci(("brier", m), ("brier_raw", m))))
        rows.append(("secondary", f"{m}: observed minus predicted", "gap, pp", *ci(("gap_pp", m))))
    diff = pd.DataFrame(rows, columns=["role", "comparison", "measure", "difference", "low", "high"])
    diff.to_csv(OUT / "04_differences.csv", index=False)
    show(f"2. DIFFERENCES, 95% PERCENTILE INTERVALS ({REPS} paired loan-level resamples)", diff, 5)
    s2.say(t0, "bootstrap finished")

    # 3. All locked policies
    rows = []
    for m in names:
        for rule, t in lock["models"][m]["thresholds"].items():
            r = float(rule.split("_")[-1][:-1]) / 100 if rule.startswith("value") else 0.0
            rows.append({"model": m, "rule": rule, **s3.policy(cal[m], t, y, value - r * lent)})
    pol = pd.DataFrame(rows)
    pol.to_csv(OUT / "04_policies.csv", index=False)
    show(f"3. LOCKED POLICIES ON THE TEST PERIOD (main rule: {MAIN_RULE})", pol, 3)

    # 4. Decision curve
    rows = []
    for t in np.round(np.arange(0.05, 0.401, 0.025), 3):
        rows.append({"threshold": t, "decline_all": net_benefit(y, np.ones(n), t),
                     **{m: net_benefit(y, cal[m], t) for m in names}})
    dca = pd.DataFrame(rows)
    dca.to_csv(OUT / "04_decision_curve.csv", index=False)
    show("4. DECISION CURVE: net benefit (declining nothing = 0)", dca)

    # 5. By issue month
    rows = []
    for mo, i in df.groupby("issue_month").groups.items():
        rows.append({"issue_month": mo, "loans": len(i), "observed_%": 100 * y[i].mean(),
                     **{f"{m}_raw_%": 100 * raw[m][i].mean() for m in lock["main_models"]},
                     **{f"{m}_recal_%": 100 * cal[m][i].mean() for m in lock["main_models"]},
                     **{f"{m}_auc": roc_auc_score(y[i], cal[m][i]) for m in lock["main_models"]},
                     "histgb_gain_$": gain["histgb"][i].mean()})
    mon = pd.DataFrame(rows)
    mon.to_csv(OUT / "04_by_month.csv", index=False)
    show("5. BY ISSUE MONTH", mon, 3)

    # 6. Risk bands for the reliability figure
    rows = []
    for m in lock["main_models"]:
        q = pd.qcut(cal[m], 10, labels=False, duplicates="drop")
        for b in np.unique(q):
            k = q == b
            rows.append({"model": m, "tenth": int(b) + 1, "loans": int(k.sum()),
                         "predicted_%": 100 * cal[m][k].mean(), "observed_%": 100 * y[k].mean(),
                         "mean_value_$": value[k].mean()})
    band = pd.DataFrame(rows)
    band.to_csv(OUT / "04_reliability.csv", index=False)
    show("6. TENTHS OF PREDICTED RISK (mean_value_$ is an extra: actual value of funding them)", band, 2)

    # 7. Extra: the few unresolved loans, assumed all repaid or all charged off
    allt = pd.read_pickle(OUT / "cohort.pkl")
    u = int((allt["period"].eq("test") & allt["y"].isna()).sum())
    print(f"\n7. UNRESOLVED TEST LOANS (extra): {u}. Charge-off rate if all repaid "
          f"{100 * y.sum() / (n + u):.3f}%, if all charged off {100 * (y.sum() + u) / (n + u):.3f}%")
    s2.say(t0, f"Done. Saved in: {OUT.resolve()}")


if __name__ == "__main__":
    main()
