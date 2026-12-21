"""Sanity-check baseline: plain ridge-penalised Cox regression on the clinical table.

Uses the SAME folds (runs/folds.json), the SAME clinical.csv and the SAME metrics as
`python -m lungmm.train`, so the numbers are directly comparable.
Missing handling (simple, standard): numeric -> train mean + a 'was missing' flag;
categorical -> one-hot with an explicit 'missing' level. Everything is fitted on train only.

  python scripts/cox_baseline.py --config configs/radiogenomics.yaml --alpha 1.0
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lungmm.data import load_records, make_folds  # noqa: E402
from lungmm.metrics import evaluate, mean_sem  # noqa: E402


def design(rec, tr, te):
    """Train-fitted design matrices for the train and test rows."""
    def part(idx):
        cols = {}
        for j in range(rec.num.shape[1]):
            x = rec.num[idx, j]
            cols[f"n{j}"] = x
        for j in range(rec.cat.shape[1]):
            cols[f"c{j}"] = rec.cat[idx, j]
        return pd.DataFrame(cols)

    A, B = part(tr), part(te)
    outA, outB = {}, {}
    for j in range(rec.num.shape[1]):
        c = f"n{j}"
        mu, sd = np.nanmean(A[c]), np.nanstd(A[c]) or 1.0
        mu = 0.0 if np.isnan(mu) else mu
        for D, O in ((A, outA), (B, outB)):
            O[c] = ((D[c].fillna(mu) - mu) / sd).to_numpy(float)
            O[c + "_miss"] = D[c].isna().to_numpy(float)
    for j in range(rec.cat.shape[1]):
        c = f"c{j}"
        levels = sorted({str(v) for v in A[c].dropna()}) + ["__missing__"]
        for lv in levels:
            for D, O in ((A, outA), (B, outB)):
                s = D[c].map(lambda v: "__missing__" if pd.isna(v) else str(v))
                O[f"{c}={lv}"] = (s == lv).to_numpy(float)
    XA, XB = pd.DataFrame(outA), pd.DataFrame(outB)
    keep = XA.columns[XA.std() > 0]  # drop constant columns
    return XA[keep].to_numpy(float), XB[keep].to_numpy(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/radiogenomics.yaml")
    ap.add_argument("--alpha", type=float, default=1.0, help="ridge penalty (try 0.1, 1, 10)")
    a = ap.parse_args()
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    from sksurv.util import Surv

    cfg = yaml.safe_load(Path(a.config).read_text())
    rec = load_records(cfg["data"], ".")
    folds = make_folds(rec.event, cfg["train"]["n_folds"], cfg["train"]["seed"], Path(cfg["run"]["folds_file"]))
    per = []
    for f, (tr, te) in enumerate(folds):
        Xtr, Xte = design(rec, tr, te)
        y = Surv.from_arrays(rec.event[tr].astype(bool), rec.time[tr])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = CoxPHSurvivalAnalysis(alpha=a.alpha).fit(Xtr, y)
        risk = m.predict(Xte)
        r = evaluate(rec.time[tr], rec.event[tr], rec.time[te], rec.event[te], risk)
        per.append(r)
        print(f"fold {f}: " + "  ".join(f"{k}={v:.4f}" for k, v in r.items()), flush=True)
    s = {k: mean_sem([r[k] for r in per]) for k in per[0]}
    print(f"SUMMARY cox(alpha={a.alpha}): " + "  ".join(f"{k}={v[0]*100:.2f}±{v[1]*100:.2f}" for k, v in s.items()))


if __name__ == "__main__":
    main()