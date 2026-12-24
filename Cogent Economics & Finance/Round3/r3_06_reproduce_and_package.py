"""Round 3, step 06: clean rerun, comparison with the original results, upload folder.

Usage:  python r3_06_reproduce_and_package.py P2P_Macro_Data.dta

1. Copies the six analysis scripts into a new, empty folder "r3_clean_rerun" and
   runs them there from the source file. The original r3_outputs is only read.
2. Compares every result table with the original.
3. Builds "github_upload" with scripts, summary tables, lock file, package list
   and a README. Loan-level files (.pkl) and model files (.joblib) are left out.
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = ["r3_01_build_cohort.py", "r3_02_develop_models.py", "r3_02b_refit_mlp.py",
           "r3_03_calibrate_threshold.py", "r3_04_final_test.py", "r3_05_additional_analyses.py"]
NEEDS_DATA = {"r3_01_build_cohort.py", "r3_05_additional_analyses.py"}
KEEP = {".csv", ".json", ".txt"}
README = """# Round 3 analysis

Code and summary results for *AI Governance for Credit Decisions: Accurate Risk
Estimates and Limited Decision Value in Completed Peer-to-Peer Loans*.

## Data
Download version 3 of the dataset (https://doi.org/10.17632/wb3ndt69gf.3) and place
`P2P_Macro_Data.dta` beside the scripts. Expected SHA-256:
`{sha}`

## Run
Install the packages in `r3_outputs/requirements_lock.txt`, then run in this order:

{steps}

Python {python}, scikit-learn {sklearn}. Each script starts with a description of its
rules. Step 04 opens the test period and refuses to run twice in the same folder.
Step 05 holds analyses added after the test period was opened.

## Results
`r3_outputs/` holds the summary tables behind the paper and `03_LOCKED_DESIGN.json`,
written before the test period was opened. Loan-level files are not included.
Running the scripts recreates them.

## Reproduction check
{check}
"""


def compare(old, new):
    a, b = pd.read_csv(old), pd.read_csv(new)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return np.inf, "different shape"
    worst = 0.0
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            x, z = a[c].to_numpy(float), b[c].to_numpy(float)
            if (np.isnan(x) != np.isnan(z)).any():
                return np.inf, f"missing values differ in {c}"
            worst = max(worst, float(np.nanmax(np.abs(x - z), initial=0)))
        elif not a[c].astype(str).equals(b[c].astype(str)):
            return np.inf, f"text differs in {c}"
    return worst, ""


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python r3_06_reproduce_and_package.py P2P_Macro_Data.dta")
    data, here = Path(sys.argv[1]).resolve(), Path(__file__).resolve().parent
    orig, clean, pack = here / "r3_outputs", here / "r3_clean_rerun", here / "github_upload"
    absent = [s for s in SCRIPTS if not (here / s).exists()] + ([] if data.exists() else [data.name])
    if absent:
        sys.exit(f"Not found: {absent}")
    for d in (clean, pack):
        if d.exists():
            sys.exit(f"{d} already exists. Rename or remove it first, so the rerun starts empty.")

    clean.mkdir()
    t0 = time.time()
    for s in SCRIPTS:
        shutil.copy2(here / s, clean / s)
    for s in SCRIPTS:
        print(f"[{(time.time() - t0) / 60:5.1f} min] running {s} ...", flush=True)
        with open(clean / f"log_{s[:-3]}.txt", "w", encoding="utf-8") as log:
            r = subprocess.run([sys.executable, "-X", "utf8", s] + ([str(data)] if s in NEEDS_DATA else []),
                               cwd=clean, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode:
            print((clean / f"log_{s[:-3]}.txt").read_text(encoding="utf-8")[-1500:])
            sys.exit(f"{s} failed. Send me the message above.")

    rows = []
    for f in sorted(orig.glob("*.csv")):
        if "quick" in f.name:
            continue
        g = clean / "r3_outputs" / f.name
        d, why = compare(f, g) if g.exists() else (np.inf, "not produced by the rerun")
        rows.append({"table": f.name, "largest_difference": d,
                     "result": "identical" if d == 0 else "matches" if d < 1e-6 else "DIFFERENT", "note": why})
    res = pd.DataFrame(rows)
    with open(orig / "01_manifest.json") as f1, open(clean / "r3_outputs" / "01_manifest.json") as f2:
        m1, m2 = json.load(f1), json.load(f2)
    print("\nCLEAN RERUN AGAINST ORIGINAL\n" + res.to_string(index=False))
    print(f"\nSource file fingerprint the same: {m1['sha256'] == m2['sha256']}")
    bad = int((res["result"] == "DIFFERENT").sum())
    check = (f"A complete rerun in an empty folder on {time.strftime('%d %B %Y')}, on the same computer, "
             + (f"reproduced all {len(res)} result tables to within 0.000001." if not bad else
                f"reproduced {len(res) - bad} of {len(res)} result tables to within 0.000001. "
                "See `reproduction_check.csv` for the others."))
    print(check)

    (pack / "r3_outputs").mkdir(parents=True)
    for s in SCRIPTS + [Path(__file__).name]:
        shutil.copy2(here / s, pack / s)
    for f in sorted(orig.iterdir()):
        if f.suffix in KEEP and "quick" not in f.name:
            shutil.copy2(f, pack / "r3_outputs" / f.name)
    res.to_csv(pack / "reproduction_check.csv", index=False)
    with open(orig / "02_manifest.json") as f:
        m = json.load(f)
    steps = "\n".join(f"{i}. `python {s}{' P2P_Macro_Data.dta' if s in NEEDS_DATA else ''}`"
                      for i, s in enumerate(SCRIPTS, 1))
    (pack / "README.md").write_text(README.format(sha=m1["sha256"], steps=steps, python=m["python"],
                                                  sklearn=m["sklearn"], check=check), encoding="utf-8")
    (pack / ".gitignore").write_text("*.pkl\n*.joblib\n*.dta\n*.zip\n__pycache__/\nr3_clean_rerun/\n")
    files = [f for f in pack.rglob("*") if f.is_file()]
    print(f"\nUpload folder: {pack}\n   {len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.2f} MB, "
          f"largest {max(files, key=lambda f: f.stat().st_size).name}; "
          f"loan-level files included: {sum(f.suffix in ('.pkl', '.joblib', '.dta') for f in files)}")
    print(f"[{(time.time() - t0) / 60:5.1f} min] Done.")


if __name__ == "__main__":
    main()
