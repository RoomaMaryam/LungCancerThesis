"""Generate a SYNTHETIC cohort shaped like Ruffini et al. (179 patients, WSI for ~33%,
CT for ~97%, clinical features with missing values). For pipeline testing ONLY --
the numbers it produces mean nothing clinically.

  python scripts/make_synthetic.py --out data/synthetic
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make(out: str, n: int = 179, seed: int = 0, ct_dim: int = 2048, wsi_dim: int = 768):
    rng = np.random.default_rng(seed)
    d = Path(out)
    d.mkdir(parents=True, exist_ok=True)
    age = rng.normal(66, 9, n)
    weight = rng.normal(72, 13, n)
    rt_dose = rng.normal(60, 4, n)
    pdl1 = rng.gamma(2.0, 15.0, n)
    ecog = rng.integers(0, 3, n)
    stage = rng.choice(["IIA", "IIB", "IIIA", "IIIB", "IIIC"], n)
    smoking = rng.choice(["never", "former", "current"], n, p=[0.1, 0.5, 0.4])
    sex = rng.choice(["M", "F"], n)
    # hidden risk drives survival and the CT / WSI vectors
    z = 0.03 * (age - 66) + 0.5 * ecog + 0.4 * (stage == "IIIC") - 0.02 * (rt_dose - 60) + rng.normal(0, 0.5, n)
    t_event = rng.exponential(np.exp(-z) * 30.0)
    t_cens = rng.exponential(40.0, n)
    time, event = np.minimum(t_event, t_cens), (t_event <= t_cens).astype(int)
    df = pd.DataFrame(dict(patient_id=[f"P{i:03d}" for i in range(n)], os_time=time, os_event=event,
                           age=age, weight=weight, rt_dose=rt_dose, pdl1=pdl1,
                           sex=sex, smoking=smoking, ecog=ecog.astype(str), stage=stage))
    for col, p in [("weight", 0.05), ("pdl1", 0.45), ("rt_dose", 0.03), ("smoking", 0.05), ("ecog", 0.1)]:
        df.loc[rng.random(n) < p, col] = np.nan  # clinical missingness
    df.to_csv(d / "clinical.csv", index=False)

    for name, dim, p_avail in [("ct", ct_dim, 0.97), ("wsi", wsi_dim, 0.335)]:
        proj = rng.normal(0, 1, (1, dim))
        feats = z[:, None] * proj * 0.5 + rng.normal(0, 1, (n, dim))
        keep = rng.random(n) < p_avail
        np.savez(d / f"{name}.npz", ids=df.patient_id.to_numpy()[keep].astype(str), feats=feats[keep].astype(np.float32))
    print(f"wrote synthetic cohort to {d} (n={n}, events={event.sum()})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n", type=int, default=179)
    a = ap.parse_args()
    make(a.out, a.n)
