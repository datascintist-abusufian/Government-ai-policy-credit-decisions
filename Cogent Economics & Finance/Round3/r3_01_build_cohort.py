"""Round 3, step 01: build the full-term 36-month cohort. No model is fitted.

Usage:  python r3_01_build_cohort.py P2P_Macro_Data.dta

Loans are selected by term and issue month only, never by outcome.
The .dta file is not modified. Output goes to the new folder "r3_outputs":
  cohort.pkl               loan-level data for the next steps (keep private)
  01_cohort_counts.csv     loans and outcomes by period
  01_missingness.csv       missing share of every predictor by period
  01_payments.csv          payments and losses by period and outcome
  01_manifest.json         source hash, package versions, design
"""
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PERIODS = {                       # first and last issue month, inclusive
    "train":     ("2012-08", "2014-02"),
    "select":    ("2015-01", "2015-03"),
    "calibrate": ("2015-04", "2015-06"),
    "threshold": ("2015-07", "2015-08"),
    "test":      ("2015-09", "2015-12"),
}
# Main set: the 14 application/bureau inputs already in Section 3.9, less
# "term", which is constant here because every loan is a 36-month loan.
MAIN_NUM = ["loan_amnt", "annual_inc", "dti", "delinq_2yrs", "inq_last_6mths", "open_acc",
            "pub_rec", "revol_bal", "revol_util", "total_acc"]
MAIN_CAT = ["purpose", "emp_length", "home_ownership"]
# Wider set, for sensitivity analysis only.
WIDE_NUM = ["mths_since_last_delinq", "mths_since_last_record", "collections_12_mths_ex_med",
            "mths_since_last_major_derog", "acc_now_delinq", "tot_coll_amt", "tot_cur_bal",
            "acc_open_past_24mths", "avg_cur_bal", "bc_open_to_buy", "bc_util",
            "chargeoff_within_12_mths", "delinq_amnt", "mo_sin_old_il_acct",
            "mo_sin_old_rev_tl_op", "mo_sin_rcnt_rev_tl_op", "mo_sin_rcnt_tl", "mort_acc",
            "mths_since_recent_bc", "mths_since_recent_inq", "num_accts_ever_120_pd",
            "num_actv_bc_tl", "num_actv_rev_tl", "num_bc_sats", "num_bc_tl", "num_il_tl",
            "num_op_rev_tl", "num_rev_accts", "num_sats", "num_tl_90g_dpd_24m",
            "num_tl_op_past_12m", "pct_tl_nvr_dlq", "pub_rec_bankruptcies", "tax_liens",
            "tot_hi_cred_lim", "total_bc_limit", "total_il_high_credit_limit"]
BENCH = ["grade", "int_rate"]     # platform benchmarks, never model inputs
MONEY = ["funded_amnt", "total_pymnt", "total_rec_prncp", "total_rec_int",
         "total_rec_late_fee", "recoveries", "collection_recovery_fee"]   # outcomes only
KEYS = ["term", "issue_date", "loan_status"]
CAT = MAIN_CAT + ["grade", "loan_status"]


def number(s):
    if pd.api.types.is_numeric_dtype(s):
        return s.astype("float64")
    t = s.astype("string").str.replace(r"[%,\s]", "", regex=True)
    return pd.to_numeric(t, errors="coerce").astype("float64")


def text(s):
    t = s.astype("string").str.strip()
    return t.mask(t.isin(["", ".", "n/a", "N/A", "nan"])).astype(object)


def main():
    if len(sys.argv) != 2:
        sys.exit('Usage: python r3_01_build_cohort.py P2P_Macro_Data.dta')
    src = Path(sys.argv[1])
    out = Path("r3_outputs")
    out.mkdir(exist_ok=True)

    wanted = KEYS + MAIN_NUM + MAIN_CAT + WIDE_NUM + BENCH + MONEY
    with pd.read_stata(src, iterator=True) as r:
        available = set(r.variable_labels())
    absent = [c for c in wanted if c not in available]
    if absent:
        sys.exit(f"Columns not in the file: {absent}")

    bounds = {k: tuple(pd.Period(x, "M") for x in v) for k, v in PERIODS.items()}
    first, last = bounds["train"][0], bounds["test"][1]
    parts, n = [], 0
    with pd.read_stata(src, columns=wanted, chunksize=200_000) as r:
        for c in r:
            n += len(c)
            print(f"  read {n:,} rows", end="\r")
            month = pd.to_datetime(c["issue_date"]).dt.to_period("M")
            term = pd.to_numeric(c["term"].astype("string").str.extract(r"(\d+)")[0],
                                 errors="coerce")
            keep = term.eq(36) & (month >= first) & (month <= last)
            if not keep.any():
                continue
            c, month = c[keep], month[keep]
            d = {"issue_month": month.astype(str)}
            for v in wanted:
                if v not in ("term", "issue_date"):
                    d[v] = text(c[v]) if v in CAT else number(c[v])
            parts.append(pd.DataFrame(d))
    print()
    df = pd.concat(parts, ignore_index=True)

    df["period"] = None
    for k, (a, b) in bounds.items():      # YYYY-MM strings sort chronologically
        df.loc[df["issue_month"].between(str(a), str(b)), "period"] = k
    df = df[df["period"].notna()].reset_index(drop=True)
    df["y"] = df["loan_status"].map({"Charged Off": 1.0, "Fully Paid": 0.0})

    order = list(PERIODS)
    g = df.groupby("period")
    counts = pd.DataFrame({
        "loans": g.size(), "charged_off": g["y"].sum().astype(int),
        "fully_paid": g["y"].apply(lambda s: int((s == 0).sum())),
        "unresolved": g["y"].apply(lambda s: int(s.isna().sum()))}).loc[order]
    # Bounds if every unresolved loan had been repaid / had been charged off
    counts["charge_off_%_low"] = (100 * counts.charged_off / counts.loans).round(3)
    counts["charge_off_%_high"] = (100 * (counts.charged_off + counts.unresolved)
                                   / counts.loans).round(3)
    counts.to_csv(out / "01_cohort_counts.csv")
    print("\n1. COHORT (loans chosen by term and issue month only)\n" + counts.to_string())
    print("\n   Unresolved statuses:",
          df.loc[df["y"].isna(), "loan_status"].fillna("(missing)").value_counts().to_dict())

    preds = MAIN_NUM + MAIN_CAT + WIDE_NUM + BENCH
    miss = (df[preds].isna().groupby(df["period"]).mean().T[order] * 100).round(2)
    miss.insert(0, "set", ["main"] * len(MAIN_NUM + MAIN_CAT) + ["wide"] * len(WIDE_NUM)
                + ["benchmark"] * len(BENCH))
    miss.to_csv(out / "01_missingness.csv")
    print("\n2. MISSING VALUES, % (main and benchmark; wide only where above 5% anywhere)")
    print(miss[(miss["set"] != "wide") | (miss[order].max(axis=1) > 5)].to_string())

    print("\n3. CATEGORIES")
    for v in MAIN_CAT + ["grade"]:
        print(f"   {v}: {df[v].value_counts(dropna=False).to_dict()}")

    print("\n4. MAIN NUMERIC INPUTS, MEDIAN BY PERIOD")
    print(g[MAIN_NUM + ["int_rate"]].median().T[order].round(2).to_string())

    # Net cash = everything received less collection fees less amount lent
    parts_sum = df[["total_rec_prncp", "total_rec_int", "total_rec_late_fee", "recoveries"]].sum(axis=1)
    gap = (df["total_pymnt"] - parts_sum).abs()
    df["net_cash"] = df["total_pymnt"] - df["collection_recovery_fee"].fillna(0) - df["funded_amnt"]
    df["net_return"] = df["net_cash"] / df["funded_amnt"]
    r = df[df["y"].notna()].groupby(["period", "y"])
    pay = pd.DataFrame({
        "loans": r.size(), "mean_funded": r["funded_amnt"].mean(),
        "mean_received": r["total_pymnt"].mean(), "mean_recoveries": r["recoveries"].mean(),
        "mean_net_cash": r["net_cash"].mean(), "median_net_return": r["net_return"].median(),
    }).round(3).reindex(order, level=0)
    pay.to_csv(out / "01_payments.csv")
    print("\n5. PAYMENTS BY OUTCOME (y=1 charged off; dollars, undiscounted)\n" + pay.to_string())
    print(f"   total_pymnt equals its parts (within $1) for {100 * (gap <= 1).mean():.2f}% of loans")
    paid = df["y"].eq(0)
    print(f"   missing total_pymnt: {df['total_pymnt'].isna().sum():,}"
          f" | fully paid but received less than lent: "
          f"{(paid & (df['total_pymnt'] < df['funded_amnt'] - 1)).sum():,}")

    df.to_pickle(out / "cohort.pkl")
    print("\n  hashing source file ...", end="\r")
    h = hashlib.sha256()
    with open(src, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    json.dump({"source": src.name, "sha256": h.hexdigest(), "source_rows": n,
               "python": platform.python_version(), "pandas": pd.__version__,
               "numpy": np.__version__, "periods": PERIODS, "term_months": 36,
               "main_inputs": MAIN_NUM + MAIN_CAT, "wide_inputs": WIDE_NUM,
               "benchmarks": BENCH, "rows": len(df)},
              open(out / "01_manifest.json", "w"), indent=2)
    print(f"Done. Saved in: {out.resolve()}")


if __name__ == "__main__":
    main()
