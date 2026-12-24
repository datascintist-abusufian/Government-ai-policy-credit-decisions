"""Round 3, step 08: how the study cohort differs from the loans left out.

Usage:  python r3_08_representativeness.py P2P_Macro_Data.dta

Answers the editor's question on representativeness. Descriptive only: no model is
fitted, no outcome is used and nothing in the locked analysis changes. Every loan
in the file falls in exactly one group:
  study          36-month loans in the 31 included issue months
  out_2014       36-month loans, March-December 2014 (outcomes incomplete)
  out_2016_on    36-month loans issued from January 2016 (outcomes incomplete)
  term_60        60-month loans, any issue month
Difference = standardised mean difference against the study group (numeric inputs;
income and revolving balance in logs), or the largest gap in category shares, in
percentage points (categorical inputs).
Output: r3_outputs/08_representativeness.csv and 08_groups.csv (summary tables only).
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import r3_01_build_cohort as s1

OUT = Path("r3_outputs")
NUM, CAT = s1.MAIN_NUM + ["int_rate"], s1.MAIN_CAT + ["grade"]
LOGGED = {"annual_inc", "revol_bal"}
GROUPS = ["study", "out_2014", "out_2016_on", "term_60"]


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python r3_08_representativeness.py P2P_Macro_Data.dta")
    parts, n = [], 0
    with pd.read_stata(sys.argv[1], columns=["term", "issue_date"] + NUM + CAT, chunksize=200_000) as r:
        for c in r:
            n += len(c)
            print(f"  read {n:,} rows", end="\r")
            mo = pd.to_datetime(c["issue_date"]).dt.strftime("%Y-%m")
            term = pd.to_numeric(c["term"].astype("string").str.extract(r"(\d+)")[0], errors="coerce")
            g = pd.Series("unassigned", index=c.index, dtype=object)
            short = term.eq(36).fillna(False).to_numpy(bool)
            g[short & (mo.between("2012-08", "2014-02") | mo.between("2015-01", "2015-12")).to_numpy()] = "study"
            g[short & mo.between("2014-03", "2014-12").to_numpy()] = "out_2014"
            g[short & (mo >= "2016-01").to_numpy()] = "out_2016_on"
            g[term.eq(60).fillna(False).to_numpy(bool)] = "term_60"
            d = {"group": g}
            for v in NUM:
                d[v] = s1.number(c[v]).astype("float32")
            for v in CAT:
                d[v] = s1.text(c[v]).fillna("missing")
            parts.append(pd.DataFrame(d))
    print()
    df = pd.concat(parts, ignore_index=True)
    size = df["group"].value_counts()
    grp = pd.DataFrame({"loans": size, "share_%": 100 * size / len(df)})
    grp = grp.reindex(GROUPS + [x for x in size.index if x not in GROUPS]).fillna(0)
    grp.to_csv(OUT / "08_groups.csv")
    print("\n1. WHERE THE LOANS ARE\n" + grp.round(2).to_string())
    if size.get("study", 0) != sum(pd.read_csv(OUT / "01_cohort_counts.csv")["loans"]):
        sys.exit("The study group does not match the cohort. Send me this message.")

    by = {k: v for k, v in df.groupby("group")}
    use = [k for k in GROUPS if k in by]
    rows = []
    for v in NUM:
        z = {k: by[k][v].astype(float) for k in use}
        w = {k: np.log1p(s.clip(lower=0)) if v in LOGGED else s for k, s in z.items()}
        row = {"variable": v, "measure": "median; standardised difference"}
        for k in use:
            row[k] = z[k].median()
        for k in use[1:]:
            sd = np.sqrt((w["study"].var() + w[k].var()) / 2)
            row[f"diff_{k}"] = (w[k].mean() - w["study"].mean()) / sd if sd > 0 else 0.0
        rows.append(row)
    for v in CAT:
        sh = {k: by[k][v].value_counts(normalize=True) * 100 for k in use}
        top = sh["study"].index[0]
        row = {"variable": f"{v} ({top})", "measure": "share, %; largest gap in shares, points"}
        for k in use:
            row[k] = sh[k].get(top, 0.0)
        for k in use[1:]:
            row[f"diff_{k}"] = sh[k].sub(sh["study"], fill_value=0).abs().max()
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "08_representativeness.csv", index=False)
    print("\n2. NUMERIC INPUTS: medians, then standardised differences from the study group")
    print(res.iloc[:len(NUM)].drop(columns="measure").round(3).to_string(index=False))
    print("\n3. CATEGORIES: share of the study's commonest category (%), then largest gap in shares (points)")
    print(res.iloc[len(NUM):].drop(columns="measure").round(2).to_string(index=False))
    pack = Path("github_upload")
    if pack.exists():
        shutil.copy2(__file__, pack / Path(__file__).name)
        for f in OUT.glob("08_*.csv"):
            shutil.copy2(f, pack / "r3_outputs" / f.name)
    print("\nDone.")


if __name__ == "__main__":
    main()
