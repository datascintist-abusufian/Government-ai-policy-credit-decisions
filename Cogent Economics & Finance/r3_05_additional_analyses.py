"""Round 3, step 05: additional analyses asked for by the reviewers.

Usage:  python r3_05_additional_analyses.py P2P_Macro_Data.dta

These were specified AFTER the test period was opened. They change no model,
threshold or main result and must be labelled "additional" in the paper.
  A  Comment 6: intervals for every locked rule and for the decision curve
  B  Comment 4: intervals that also include training, recalibration and
     threshold variability (every stage resampled and refitted)
  C  Comment 7: interest rate and gain by tenth of predicted risk
  D  Comment 3: models using only what the borrower states on the application
  E  Comment 1: outcome restricted to charge-offs by month 36, with estimated dates
  F  Comment 9: unemployment comparison redesigned around state clusters
  G  Comment 10: software environment
"""
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

import r3_02_develop_models as s2
import r3_03_calibrate_threshold as s3
import r3_04_final_test as s4
# Needed to load the models that step 02 saved while running as a script.
from r3_02_develop_models import Scorecard, signed_log  # noqa: F401

OUT, MAIN = s2.OUT, ["histgb", "logistic"]
STATED_NUM, STATED_CAT = ["loan_amnt", "annual_inc"], ["purpose", "emp_length", "home_ownership"]
REFITS, REPS, LAGS = 200, 2000, [3, 5, 7]


def ci(x):
    return np.percentile(np.asarray(x, float), [2.5, 97.5])


def month_no(s):
    if pd.api.types.is_numeric_dtype(s):
        if s.dropna().median() < 2000:                       # Stata monthly number
            return s.astype(float) + 1960 * 12
        s = pd.Timestamp("1960-01-01") + pd.to_timedelta(s, unit="D")
    s = pd.to_datetime(s, errors="coerce")
    return (s.dt.year * 12 + s.dt.month - 1).astype(float)


def extra_columns(src, cohort, man):
    """Read last_date, state and unemployment, in the same row order as cohort.pkl."""
    first, last = man["periods"]["train"][0], man["periods"]["test"][1]
    parts, n = [], 0
    with pd.read_stata(src, columns=["term", "issue_date", "last_date", "loan_status",
                                     "addr_state", "unem_rate"], chunksize=200_000) as r:
        for c in r:
            n += len(c)
            print(f"  read {n:,} rows", end="\r")
            mo = pd.to_datetime(c["issue_date"]).dt.strftime("%Y-%m")
            term = pd.to_numeric(c["term"].astype("string").str.extract(r"(\d+)")[0], errors="coerce")
            ok = pd.Series(False, index=c.index)
            for a, b in man["periods"].values():
                ok |= mo.between(a, b)
            k = term.eq(36) & ok & mo.between(first, last)
            c = c[k]
            parts.append(pd.DataFrame({
                "issue_month": mo[k].astype(str), "last": month_no(c["last_date"]),
                "issue": month_no(c["issue_date"]),
                "loan_status": c["loan_status"].astype("string").str.strip().astype(object),
                "state": c["addr_state"].astype("string").str.strip().astype(object),
                "unem": pd.to_numeric(c["unem_rate"], errors="coerce")}))
    print()
    x = pd.concat(parts, ignore_index=True)
    if len(x) != len(cohort) or not (x["issue_month"].to_numpy() == cohort["issue_month"].to_numpy()).all() \
            or not (x["loan_status"].to_numpy() == cohort["loan_status"].to_numpy()).all():
        sys.exit("The rows do not line up with cohort.pkl. Send me this message.")
    return x


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python r3_05_additional_analyses.py P2P_Macro_Data.dta")
    t0 = time.time()
    if not (OUT / "04_TEST_OPENED.json").exists():
        sys.exit("Run step 04 first.")
    with open(OUT / "03_LOCKED_DESIGN.json") as f:
        lock = json.load(f)
    with open(OUT / "02_manifest.json") as f:
        best = json.load(f)["settings"]
    with open(OUT / "01_manifest.json") as f:
        man = json.load(f)
    s2.MAX_EPOCHS = 100
    te = pd.read_pickle(OUT / "04_test_predictions.pkl")
    y, val, amt = te["y"].to_numpy(), te["net_cash"].to_numpy(float), te["funded_amnt"].to_numpy(float)
    p = {m: te[f"cal_{m}"].to_numpy() for m in MAIN + ["rate_only", "histgb_wide"]}
    n, rng = len(y), np.random.default_rng(2026)
    s2.say(t0, f"test loans {n:,}")

    # A. Intervals for all locked rules and for the decision curve
    cols, names = [], []
    for m in p:
        for rule, t in lock["models"][m]["thresholds"].items():
            r = float(rule.split("_")[-1][:-1]) / 100 if rule.startswith("value") else 0.0
            cols.append(np.where(p[m] >= t, -(val - r * amt), 0.0))
            names.append((m, rule))
    grid = [0.10, 0.15, 0.20, 0.25, 0.275, 0.30, 0.35]
    for m in p:
        for t in grid:
            cols.append(np.where(p[m] >= t, np.where(y == 1, 1.0, -t / (1 - t)), 0.0))
            names.append((m, f"net benefit at {t}"))
    X = np.column_stack(cols)
    B = np.empty((REPS, X.shape[1]))
    for i in range(REPS):
        B[i] = np.bincount(rng.integers(0, n, n), minlength=n) @ X / n
    a = pd.DataFrame(names, columns=["model", "quantity"])
    a["estimate"], (a["low"], a["high"]) = X.mean(0), np.percentile(B, [2.5, 97.5], axis=0)
    a.to_csv(OUT / "05A_rule_intervals.csv", index=False)
    print("\nA. EVERY LOCKED RULE AGAINST FUNDING ALL ($ PER LOAN), AND NET BENEFIT, 95% INTERVALS")
    print(a.round(4).to_string(index=False))
    ix = {k: i for i, k in enumerate(names)}
    for rule in ["break_even", "capacity_5%", "capacity_10%", "capacity_20%", "value_return_5%"]:
        i, j = ix["histgb", rule], ix["logistic", rule]
        lo, hi = ci(B[:, i] - B[:, j])
        print(f"   histgb minus logistic, {rule}: {X[:, i].mean() - X[:, j].mean():.3f} [{lo:.3f}, {hi:.3f}]")
    s2.say(t0, "A finished")

    df, num, cat, _ = s3.load(["train", "calibrate", "threshold", "test"])
    part = {k: df[df["period"] == k].reset_index(drop=True) for k in ["train", "calibrate", "threshold", "test"]}
    tr, ca, th, ts = part["train"], part["calibrate"], part["threshold"], part["test"]
    assert np.array_equal(ts["y"].to_numpy(), y), "test rows do not match the saved predictions"

    # C. Why declining risky loans does not pay
    q = pd.qcut(p["histgb"], 10, labels=False)
    rate = ts["int_rate"].to_numpy(float) * (100 if ts["int_rate"].median() < 1 else 1)
    rows = [{"tenth": k + 1, "charged_off_%": 100 * y[q == k].mean(), "mean_rate_%": rate[q == k].mean(),
             "gain_if_repaid_$": val[(q == k) & (y == 0)].mean(),
             "loss_if_charged_off_$": -val[(q == k) & (y == 1)].mean(),
             "gain_if_repaid_%_of_loan": 100 * (val / amt)[(q == k) & (y == 0)].mean(),
             "mean_value_$": val[q == k].mean()} for k in range(10)]
    c = pd.DataFrame(rows)
    c.to_csv(OUT / "05C_rate_by_risk.csv", index=False)
    print("\nC. INTEREST RATE AND GAIN BY TENTH OF HISTGB RISK\n" + c.round(2).to_string(index=False))

    # D. Borrower-stated inputs only
    rows, stated = [], {}
    for m in MAIN:
        f, _ = s2.fit(m, best[m], tr, tr["y"], STATED_NUM, STATED_CAT)
        ab = s3.recal_fit(ca["y"], f.predict_proba(ca)[:, 1])
        r = f.predict_proba(ts)[:, 1]
        k = s3.recal(r, ab)
        t = s3.best_threshold(s3.recal(f.predict_proba(th)[:, 1], ab), th["net_cash"].to_numpy(float))
        g = np.where(k >= t, -val, 0.0)
        bs = [(np.bincount(rng.integers(0, n, n), minlength=n) @ g) / n for _ in range(500)]
        rows.append({"model": m, "roc_auc": roc_auc_score(y, k), "brier": brier_score_loss(y, k),
                     "raw_gap_pp": 100 * (y.mean() - r.mean()), "recal_gap_pp": 100 * (y.mean() - k.mean()),
                     "threshold": t, "gain_$": g.mean(), "low": ci(bs)[0], "high": ci(bs)[1]})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "05D_stated_inputs.csv", index=False)
    print(f"\nD. ONLY INPUTS STATED BY THE BORROWER {STATED_NUM + STATED_CAT}\n" + d.round(4).to_string(index=False))
    s2.say(t0, "C and D finished")

    # E and F need three more columns from the source file
    coh = pd.read_pickle(OUT / "cohort.pkl")
    x = extra_columns(Path(sys.argv[1]), coh, man)
    x["period"], x["y"] = coh["period"], coh["y"]
    age = x["last"] - x["issue"]
    co = x["y"].eq(1)
    print(f"\nE. CHARGE-OFFS BY MONTH 36, ESTIMATED FROM THE LAST PAYMENT DATE\n"
          f"   charged-off loans with a last payment date: {100 * x.loc[co, 'last'].notna().mean():.2f}%"
          f"   last payment before issue: {(age < 0).sum():,}")
    keep = (x["period"].eq("test") & x["y"].notna()).to_numpy()
    ckeep = (x["period"].eq("calibrate") & x["y"].notna()).to_numpy()
    locked = joblib.load(OUT / "02_models.joblib")
    craw = {m: locked[m].predict_proba(ca)[:, 1] for m in MAIN}
    rows = []
    for lag in LAGS:
        late = co & (age + lag > 36)
        ye = np.where(late, 0, x["y"])[keep].astype(int)
        yc = np.where(late, 0, x["y"])[ckeep].astype(int)
        for m in MAIN:
            k = s3.recal(te[f"raw_{m}"].to_numpy(), s3.recal_fit(yc, craw[m]))   # same definition
            rows.append({"lag_months": lag, "model": m,
                         "test_chargeoffs_after_36m_%": 100 * late[keep].sum() / y.sum(),
                         "rate_by_36m_%": 100 * ye.mean(), "roc_auc": roc_auc_score(ye, p[m]),
                         "brier": brier_score_loss(ye, k), "recal_gap_pp": 100 * (ye.mean() - k.mean())})
    e = pd.DataFrame(rows)
    e.to_csv(OUT / "05E_month36.csv", index=False)
    print(e.round(4).to_string(index=False))
    print("   Late charge-offs by period, % of charge-offs (lag 5): " + ", ".join(
        f"{k} {100 * (co & (age + 5 > 36) & x['period'].eq(k)).sum() / (co & x['period'].eq(k)).sum():.2f}"
        for k in man["periods"]))

    # F. Unemployment, with states as the independent units
    u = x[x["unem"].notna() & x["state"].notna()]
    same = u.groupby(["state", "issue_month"])["unem"].nunique().eq(1).mean()
    print(f"\nF. STATE UNEMPLOYMENT\n   state-months with a single unemployment value: {100 * same:.1f}%")
    if same < 0.99:
        print("   The rate is not fixed by state and issue month, so it was probably merged on a later\n"
              "   date. The comparison is not run, because the grouping could depend on the outcome.")
    else:
        cut = u.loc[u["period"].eq("threshold"), "unem"].median()
        f = x[keep].reset_index(drop=True)
        ok = (f["unem"].notna() & f["state"].notna()).to_numpy()
        hi = (f["unem"] > cut).to_numpy()
        st = f["state"].astype(str).to_numpy()
        states = np.unique(st[ok])
        members = {s: np.flatnonzero(ok & (st == s)) for s in states}

        def stats(i):
            h, l = i[hi[i]], i[~hi[i]]
            if min(y[h].sum(), y[l].sum()) < 10:
                return [np.nan] * 5
            gh, gl = 100 * (y[h] - p["histgb"][h]).mean(), 100 * (y[l] - p["histgb"][l]).mean()
            ah, al = roc_auc_score(y[h], p["histgb"][h]), roc_auc_score(y[l], p["histgb"][l])
            return [gh, gl, gh - gl, ah - al, 100 * (y[h].mean() - y[l].mean())]

        full = np.flatnonzero(ok)
        est = stats(full)
        bs = np.array([stats(np.concatenate([members[s] for s in rng.choice(states, len(states))]))
                       for _ in range(1000)])
        for lab, g in [("high", hi), ("low", ~hi)]:
            w = pd.Series(st[ok & g]).value_counts(normalize=True)
            print(f"   {lab}: {int((ok & g).sum()):,} loans, {int(y[ok & g].sum()):,} charge-offs, "
                  f"{len(w)} states, effective number {1 / (w ** 2).sum():.1f}")
        both = sum(1 for s in states if hi[members[s]].any() and (~hi[members[s]]).any())
        print(f"   cut = median of Jul-Aug 2015 loans = {cut:.4f}; states in both groups: {both}")
        rows = [(k, v, *np.nanpercentile(bs[:, j], [2.5, 97.5])) for j, (k, v) in enumerate(zip(
            ["gap, high (pp)", "gap, low (pp)", "gap, high minus low (pp)",
             "ROC-AUC, high minus low", "charge-off rate, high minus low (pp)"], est))]
        ff = pd.DataFrame(rows, columns=["quantity", "estimate", "low", "high"])
        ff.to_csv(OUT / "05F_unemployment.csv", index=False)
        print("   95% intervals from 1000 resamples of whole states\n" + ff.round(4).to_string(index=False))
    s2.say(t0, "E and F finished")

    # B. Every stage resampled and refitted
    print(f"\n   B: refitting {REFITS} times; a progress line appears every 20", flush=True)
    rows = []
    for i in range(REFITS):
        g = np.random.default_rng(5000 + i)
        d_, c_, h_ = (z.iloc[g.integers(0, len(z), len(z))] for z in (tr, ca, th))
        w = np.bincount(g.integers(0, n, n), minlength=n).astype(float)
        row = {}
        for m in MAIN:
            f, conv = s2.fit(m, best[m], d_, d_["y"], num, cat, seed=5000 + i)
            ab = s3.recal_fit(c_["y"], f.predict_proba(c_)[:, 1])
            t = s3.best_threshold(s3.recal(f.predict_proba(h_)[:, 1], ab), h_["net_cash"].to_numpy(float))
            k = s3.recal(f.predict_proba(ts)[:, 1], ab)
            row |= {f"{m}_auc": s4.FastAUC(y, k)(w), f"{m}_brier": w @ (k - y) ** 2 / n,
                    f"{m}_gap": 100 * (w @ (y - k)) / n, f"{m}_threshold": t, f"{m}_converged": conv,
                    f"{m}_value": w @ np.where(k >= t, -val, 0.0) / n,
                    f"{m}_auc_fixed_test": s4.FastAUC(y, k)(np.ones(n))}
        rows.append(row)
        if (i + 1) % 20 == 0:
            pd.DataFrame(rows).to_csv(OUT / "05B_refits.csv", index=False)
            s2.say(t0, f"  {i + 1} of {REFITS}")
    b = pd.DataFrame(rows)
    point = pd.read_csv(OUT / "04_differences.csv")
    pt = point[point["comparison"].eq("histgb minus logistic")].set_index("measure")["difference"]
    print("\nB. INTERVALS INCLUDING TRAINING, RECALIBRATION AND THRESHOLD VARIABILITY")
    out = []
    for lab, v, e0 in [
        ("histgb minus logistic, ROC-AUC", b.histgb_auc - b.logistic_auc, pt["ROC-AUC"]),
        ("histgb minus logistic, Brier", b.histgb_brier - b.logistic_brier, pt["Brier, recalibrated"]),
        ("histgb minus logistic, value $", b.histgb_value - b.logistic_value, pt["value, $ per loan"]),
        ("histgb minus fund-all, value $", b.histgb_value, None),
        ("logistic minus fund-all, value $", b.logistic_value, None),
        ("histgb gap, pp", b.histgb_gap, None), ("logistic gap, pp", b.logistic_gap, None)]:
        if e0 is None:
            key = lab.split(" ")[0]
            e0 = (100 * (y - p[key]).mean() if "gap" in lab else X[:, ix[key, "value_return_0%"]].mean())
        out.append((lab, e0, v.mean(), *ci(v)))
    bb = pd.DataFrame(out, columns=["quantity", "locked estimate", "mean of refits", "low", "high"])
    bb.to_csv(OUT / "05B_full_intervals.csv", index=False)
    print(bb.round(5).to_string(index=False))
    print(f"   SD of test ROC-AUC across refits, test loans fixed: histgb {b.histgb_auc_fixed_test.std():.5f}, "
          f"logistic {b.logistic_auc_fixed_test.std():.5f}")
    print(f"   histgb ahead on ROC-AUC in {100 * (b.histgb_auc > b.logistic_auc).mean():.1f}% of refits; "
          f"logistic converged in {100 * b.logistic_converged.mean():.0f}%")
    print("   thresholds, 5th/50th/95th percentile: " + "; ".join(
        f"{m} " + "/".join(f"{z:.3f}" for z in np.percentile(b[f'{m}_threshold'], [5, 50, 95])) for m in MAIN))

    # G. Environment
    import scipy, sklearn
    print(f"\nG. ENVIRONMENT: {platform.system()} {platform.release()}, Python {platform.python_version()}, "
          f"numpy {np.__version__}, pandas {pd.__version__}, scikit-learn {sklearn.__version__}, "
          f"scipy {scipy.__version__}, joblib {joblib.__version__}\n   source SHA-256 {man['sha256']}")
    s2.say(t0, f"Done. Saved in: {OUT.resolve()}")


if __name__ == "__main__":
    main()
