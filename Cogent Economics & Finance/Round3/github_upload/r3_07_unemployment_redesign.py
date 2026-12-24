"""Round 3, step 07: unemployment comparison redesigned around states (Comment 9).

Usage:  python r3_07_unemployment_redesign.py P2P_Macro_Data.dta

The unemployment column in the source file is not tied to state and issue month,
so it is not used. Official state rates are downloaded instead. Specified AFTER
the test period was opened: "additional" in the paper. No model, recalibration or
threshold changes, and nothing here is chosen by looking at its results.

Design, fixed before running
  Exposure   seasonally adjusted state unemployment rate two months before issue,
             so that a first estimate had been published when the loan was made.
             Averaged over each state's test loans: one value per state.
  Unit       the state. A state is never split between groups.
  Primary    change in calibration error (observed minus recalibrated HistGB
             prediction, percentage points) per one-point higher unemployment.
  Secondary  the same slope for logistic regression, charge-off rate and policy
             gain; and a high-minus-low comparison, states split at the median
             state, which adds ROC-AUC.
  Inference  leave-one-state-out jackknife (CV3) with a t distribution on
             states - 1 degrees of freedom; permutation of rates across states as
             a check on the slopes; result without each state in turn.
Output (r3_outputs): 07_state_unemployment.csv (downloaded rates), 07_states.csv,
  07_results.csv, 07_groups.csv, 07_manifest.json. All are state-level or summary tables.
"""
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

import r3_02_develop_models as s2
import r3_05_additional_analyses as s5

OUT, LAG, PERMS, SEED = s2.OUT, 2, 9999, 2026
MODELS = ["histgb", "logistic"]
FIPS = dict(AL=1, AK=2, AZ=4, AR=5, CA=6, CO=8, CT=9, DE=10, DC=11, FL=12, GA=13, HI=15, ID=16, IL=17,
            IN=18, IA=19, KS=20, KY=21, LA=22, ME=23, MD=24, MA=25, MI=26, MN=27, MS=28, MO=29, MT=30,
            NE=31, NV=32, NH=33, NJ=34, NM=35, NY=36, NC=37, ND=38, OH=39, OK=40, OR=41, PA=42, RI=44,
            SC=45, SD=46, TN=47, TX=48, UT=49, VT=50, VA=51, WA=53, WV=54, WI=55, WY=56)


def fetch(url, data=None):
    h = {"User-Agent": "Mozilla/5.0 (academic research)", "Content-Type": "application/json"}
    for k in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data, h), timeout=60) as r:
                return r.read().decode()
        except Exception as e:
            err = e
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"{url.split('?')[0]}: {err}")


def from_bls():
    ids = {f"LASST{f:02d}0000000000003": s for s, f in FIPS.items()}
    rows, names = [], list(ids)
    for i in range(0, len(names), 25):
        q = json.dumps({"seriesid": names[i:i + 25], "startyear": "2012", "endyear": "2016"}).encode()
        j = json.loads(fetch("https://api.bls.gov/publicAPI/v1/timeseries/data/", q))
        if j.get("status") != "REQUEST_SUCCEEDED":
            raise RuntimeError(str(j.get("message")))
        for s in j["Results"]["series"]:
            rows += [(ids[s["seriesID"]], f"{d['year']}-{d['period'][1:]}", float(d["value"]))
                     for d in s["data"] if d["period"] != "M13" and d["value"] not in ("-", "")]
    return pd.DataFrame(rows, columns=["state", "month", "rate"])


def from_fred():
    parts = []
    for s in FIPS:
        t = pd.read_csv(io.StringIO(fetch(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}UR")))
        t.columns = ["month", "rate"]
        t["month"], t["state"] = t["month"].astype(str).str[:7], s
        parts.append(t[t["month"].between("2012-01", "2016-12")])
        print(f"  downloaded {len(parts)} of {len(FIPS)}", end="\r")
    print()
    d = pd.concat(parts)[["state", "month", "rate"]]
    return d.assign(rate=pd.to_numeric(d["rate"], errors="coerce")).dropna()


def rates():
    f, m = OUT / "07_state_unemployment.csv", OUT / "07_source.json"
    if f.exists() and m.exists():
        return pd.read_csv(f), json.loads(m.read_text())
    for name, get in [("BLS public API, LAUS seasonally adjusted state rates", from_bls),
                      ("FRED copies of the BLS LAUS seasonally adjusted state rates", from_fred)]:
        try:
            print(f"Downloading: {name}")
            d = get().sort_values(["state", "month"]).reset_index(drop=True)
            need = d[d["month"].between("2015-07", "2015-10")].groupby("state").size()
            if len(need) != 51 or not need.eq(4).all() or not d["rate"].between(1, 20).all():
                raise RuntimeError("incomplete or implausible data")
            src = {"source": name, "downloaded": time.strftime("%Y-%m-%d")}
            d.to_csv(f, index=False)
            m.write_text(json.dumps(src, indent=2))
            return d, src
        except Exception as e:
            print(f"   not available ({e})")
    sys.exit("Neither source could be reached. Check the internet connection and send me this message.")


def slope(x, total, n):
    """Loan-weighted slope of a loan-level mean on a state-level rate."""
    xc = x - (n @ x) / n.sum()
    return (xc @ total) / (n @ xc ** 2)


def summarise(point, loo):
    g = len(loo)
    se = np.sqrt((g - 1) / g * ((loo - point) ** 2).sum())
    q = stats.t.ppf(0.975, g - 1)
    return {"estimate": point, "se": se, "low": point - q * se, "high": point + q * se,
            "p_t": 2 * stats.t.sf(abs(point / se), g - 1),
            "smallest_detectable_80%_power": (q + stats.t.ppf(0.80, g - 1)) * se,
            "min_without_one_state": loo.min(), "max_without_one_state": loo.max()}


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python r3_07_unemployment_redesign.py P2P_Macro_Data.dta")
    t0 = time.time()
    lock = json.loads((OUT / "03_LOCKED_DESIGN.json").read_text())
    man = json.loads((OUT / "01_manifest.json").read_text())
    te = pd.read_pickle(OUT / "04_test_predictions.pkl").reset_index(drop=True)
    u, src = rates()
    print(f"Unemployment data: {src['source']} ({src['downloaded']}), {len(u):,} state-months\n")

    coh = pd.read_pickle(OUT / "cohort.pkl")
    x = s5.extra_columns(Path(sys.argv[1]), coh, man)
    x = x[(coh["period"].eq("test") & coh["y"].notna()).to_numpy()].reset_index(drop=True)
    y = te["y"].to_numpy(float)
    if len(x) != len(te) or not (x["issue_month"] == te["issue_month"]).all() \
            or not (x["loan_status"].eq("Charged Off").to_numpy() == (y == 1)).all():
        sys.exit("The rows do not line up with the saved predictions. Send me this message.")

    before = (pd.PeriodIndex(x["issue_month"], freq="M") - LAG).astype(str)
    rate = pd.Series(u["rate"].to_numpy(), index=pd.MultiIndex.from_frame(u[["state", "month"]]))
    x["rate"] = rate.reindex(pd.MultiIndex.from_arrays([x["state"], before])).to_numpy()
    ok = x["rate"].notna().to_numpy()
    print(f"\nTest loans matched to a rate: {ok.sum():,} of {len(x):,}")
    te, y, x = te[ok].reset_index(drop=True), y[ok], x[ok].reset_index(drop=True)
    p = {m: te[f"cal_{m}"].to_numpy() for m in MODELS}
    v = te["net_cash"].to_numpy(float)
    L = {"calibration error, pp: histgb": 100 * (y - p["histgb"]),
         "calibration error, pp: logistic": 100 * (y - p["logistic"]),
         "charge-off rate, pp": 100 * y}
    for m in MODELS:
        L[f"main-rule gain, $ per loan: {m}"] = np.where(
            p[m] >= lock["models"][m]["thresholds"]["value_return_0%"], -v, 0.0)

    code, names = pd.factorize(x["state"], sort=True)
    G, idx = len(names), [np.flatnonzero(code == g) for g in range(code.max() + 1)]
    n = np.bincount(code).astype(float)
    r = np.bincount(code, x["rate"]) / n
    T = {k: np.bincount(code, z) for k, z in L.items()}
    cut = np.median(r)
    high = r > cut
    st = pd.DataFrame({"state": names, "loans": n.astype(int), "charge_offs": np.bincount(code, y).astype(int),
                       "unemployment_%": r, "group": np.where(high, "high", "low"),
                       **{k: T[k] / n for k in L}})
    st.to_csv(OUT / "07_states.csv", index=False)

    rows = []
    for lab, g in [("high", high), ("low", ~high)]:
        w = n[g] / n[g].sum()
        k = np.isin(code, np.flatnonzero(g))
        rows.append({"group": lab, "states": int(g.sum()), "effective_states": 1 / (w ** 2).sum(),
                     "largest_state": names[g][w.argmax()], "its_share_%": 100 * w.max(),
                     "loans": int(k.sum()), "charge_offs": int(y[k].sum()),
                     "unemployment_%": (n[g] @ r[g]) / n[g].sum(), "charge_off_%": 100 * y[k].mean(),
                     **{f"predicted_%_{m}": 100 * p[m][k].mean() for m in MODELS},
                     **{f"auc_{m}": roc_auc_score(y[k], p[m][k]) for m in MODELS}})
    grp = pd.DataFrame(rows)
    grp.to_csv(OUT / "07_groups.csv", index=False)
    w = n / n.sum()
    print(f"\n1. CLUSTERS: {G} states, effective number {1 / (w ** 2).sum():.1f}, rates "
          f"{r.min():.1f} to {r.max():.1f}%, median state {cut:.2f}%\n" + grp.round(3).T.to_string(header=False))

    rng = np.random.default_rng(SEED)
    keep = ~np.eye(G, dtype=bool)
    res = []
    for k in L:                                             # slopes
        b = slope(r, T[k], n)
        loo = np.array([slope(r[q], T[k][q], n[q]) for q in keep])
        s = summarise(b, loo)
        # Studentised permutation: rates reassigned across states, loans stay in place
        t_obs, hits = abs(b / s["se"]), 0
        for _ in range(PERMS):
            z = rng.permutation(r)
            sn, sx, sxx, sy, sxy = n.sum(), n @ z, n @ z ** 2, T[k].sum(), z @ T[k]
            bp = (sxy - sx * sy / sn) / (sxx - sx ** 2 / sn)
            a, c, d = sn - n, sx - n * z, sxx - n * z ** 2
            e, f = sy - T[k], sxy - z * T[k]
            lp = (f - c * e / a) / (d - c ** 2 / a)
            hits += abs(bp) / np.sqrt((G - 1) / G * ((lp - bp) ** 2).sum()) >= t_obs - 1e-12
        res.append({"analysis": "PRIMARY" if k.endswith("pp: histgb") else "secondary",
                    "form": "per 1-point higher unemployment", "quantity": k, **s,
                    "p_permutation": (hits + 1) / (PERMS + 1)})
    for k in L:                                             # high minus low
        d = lambda q: T[k][q & high].sum() / n[q & high].sum() - T[k][q & ~high].sum() / n[q & ~high].sum()
        res.append({"analysis": "secondary", "form": "high minus low states", "quantity": k,
                    **summarise(d(np.ones(G, bool)), np.array([d(q) for q in keep]))})
    hl = high[code]
    for m in MODELS:
        full = {s: roc_auc_score(y[hl == s], p[m][hl == s]) for s in (True, False)}
        loo = []
        for g in range(G):
            s = high[g]
            q = (hl == s) & (code != g)
            a = {**full, s: roc_auc_score(y[q], p[m][q])}
            loo.append(a[True] - a[False])
        res.append({"analysis": "secondary", "form": "high minus low states", "quantity": f"ROC-AUC: {m}",
                    **summarise(full[True] - full[False], np.array(loo))})
    res = pd.DataFrame(res)
    res.to_csv(OUT / "07_results.csv", index=False)
    print("\n2. RESULTS (95% intervals, states as the independent units)")
    for form, z in res.groupby("form", sort=False):
        print(f"\n   {form}\n" + z.drop(columns=["form", "analysis"]).round(4).to_string(index=False))
    json.dump({**src, "lag_months": LAG, "permutations": PERMS, "seed": SEED, "states": G,
               "test_loans": len(te), "specified_after_test_opened": True},
              open(OUT / "07_manifest.json", "w"), indent=2)

    pack = Path("github_upload")                            # refresh the upload folder
    if pack.exists():
        import shutil
        (pack / "r3_outputs").mkdir(exist_ok=True)
        shutil.copy2(__file__, pack / Path(__file__).name)
        for f in OUT.glob("07_*"):
            shutil.copy2(f, pack / "r3_outputs" / f.name)
        files = [f for f in (pack / "r3_outputs").iterdir()]
        print(f"\n3. UPLOAD FOLDER: {(pack / 'r3_outputs').resolve()}\n   {len(files)} files; loan-level files "
              f"included: {sum(f.suffix in ('.pkl', '.joblib', '.dta') for f in files)}")
    else:
        print("\n3. No github_upload folder found beside this script.")
    s2.say(t0, "Done.")


if __name__ == "__main__":
    main()
