"""SITE-WISE test: train on the R01 patients, test on the AMC patients (the two collection sites of NSCLC Radiogenomics).

  python scripts/site_split.py --config configs/radiogenomics_pet_v2.yaml --seeds 5 --out runs/site
  python scripts/site_split.py --config configs/radiogenomics_pet_v2_6col.yaml --seeds 5 --out runs/site_6col

Site = prefix of the patient id ('R01-xxx' vs 'AMC-xxx'). Everything learned from data (scaling, category codes,
feature statistics) is fitted on R01 only. Models: stage-only Cox (T,N,M), clinical-only, CT-only, early /
intermediate / late fusion and RSF. AMC is small (about 49 patients), so confidence intervals are wide; the
script prints the number of AMC deaths so you can see how much the result can say.
Writes <out>/site_results.md and site_results.json.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lungmm.data import build_fold, load_records  # noqa: E402
from lungmm.metrics import evaluate, harrell_c  # noqa: E402
from lungmm.missing import resolve_vector_dims  # noqa: E402
from lungmm.train import only_available, train_mode  # noqa: E402

MODES = ["unimodal:clinical", "unimodal:ct", "early", "intermediate", "late", "rsf"]


def stage_only_risk(tr, te, cat_names):
    """Cox model on T, N, M stage only (one-hot, ridge 0.1). Returns test risk."""
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    from sksurv.util import Surv
    idx = [cat_names.index(c) for c in ("t_stage", "n_stage", "m_stage") if c in cat_names]
    if not idx:
        raise SystemExit("t_stage / n_stage / m_stage not in the categorical columns of the config")

    def onehot(ds, cards):
        c = ds.t["cat"].numpy()[:, idx]
        return np.concatenate([np.eye(k + 1, dtype=np.float32)[c[:, j]][:, 1:] for j, k in enumerate(cards)], 1)
    cards = [int(tr.t["cat"].numpy()[:, i].max()) for i in idx]
    y = Surv.from_arrays(tr.t["event"].numpy().astype(bool), tr.t["time"].numpy())
    m = CoxPHSurvivalAnalysis(alpha=0.1).fit(onehot(tr, cards), y)
    return m.predict(onehot(te, cards))


def boot_ci(time, event, risk, n=1000, seed=0):
    rng, cs = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(time), len(time))
        cs.append(harrell_c(time[i], event[i], risk[i]))
    return np.nanpercentile(cs, [2.5, 97.5])


def zs(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/radiogenomics_pet_v2.yaml")
    ap.add_argument("--out", default="runs/site")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--modes", nargs="*", default=None)
    ap.add_argument("--train-prefix", default="R01")
    ap.add_argument("--test-prefix", default="AMC")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-epochs", type=int, default=None, help="quick tests only")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    if a.max_epochs:
        cfg["train"]["max_epochs"] = a.max_epochs
    cfg = resolve_vector_dims(cfg)
    rec = load_records(cfg["data"])
    tr_idx = np.flatnonzero([str(i).upper().startswith(a.train_prefix.upper()) for i in rec.ids])
    te_idx = np.flatnonzero([str(i).upper().startswith(a.test_prefix.upper()) for i in rec.ids])
    if len(tr_idx) == 0 or len(te_idx) == 0:
        raise SystemExit(f"no patients with prefixes {a.train_prefix}/{a.test_prefix}; first ids: {rec.ids[:5]}")
    print(f"train {a.train_prefix}: {len(tr_idx)} patients, {int(rec.event[tr_idx].sum())} deaths | "
          f"test {a.test_prefix}: {len(te_idx)} patients, {int(rec.event[te_idx].sum())} deaths")
    for m in rec.vec:
        print(f"  usable {m}: train {int((~rec.vec_missing[m][tr_idx]).sum())}/{len(tr_idx)} | test {int((~rec.vec_missing[m][te_idx]).sum())}/{len(te_idx)}")
    T, E = rec.time[te_idx], rec.event[te_idx]
    modes = ["stage_only"] + (a.modes or MODES)
    risks = {m: [] for m in modes}
    per_seed = {m: [] for m in modes}
    keep = {}
    for seed in range(a.seeds):
        c = copy.deepcopy(cfg)
        c["train"]["seed"] = 42 + seed
        torch.manual_seed(42 + seed); np.random.seed(42 + seed)
        tr, va, te, info = build_fold(rec, tr_idx, te_idx, c)
        for mode in modes:
            if mode == "stage_only":
                r = stage_only_risk(tr, te, cfg["data"]["categorical"]); ev = te
            else:
                pred = train_mode(mode, c, tr, va, info, a.device)
                ev = only_available(te, "ct") if mode == "unimodal:ct" else te
                r = pred.risk(ev)
            if mode == "unimodal:ct":
                keep[mode] = np.flatnonzero(te.available("ct"))
            mt = evaluate(tr.t["time"].numpy(), tr.t["event"].numpy(), ev.t["time"].numpy(), ev.t["event"].numpy(), r)
            per_seed[mode].append(mt["c_index"]); risks[mode].append(r)
            print(f"seed {seed} {mode:20s} C={mt['c_index']:.4f}", flush=True)
    rows, res = [], {}
    base = None
    for mode in modes:
        idx = keep.get(mode, np.arange(len(te_idx)))
        r = np.mean([zs(x) for x in risks[mode]], 0)
        c = harrell_c(T[idx], E[idx], r); lo, hi = boot_ci(T[idx], E[idx], r)
        if mode == "stage_only":
            base = r
        d = c - harrell_c(T, E, base) if base is not None and len(idx) == len(T) else float("nan")
        res[mode] = {"c": c, "ci": [float(lo), float(hi)], "per_seed": per_seed[mode], "n": int(len(idx))}
        rows.append(f"| {mode} | {c*100:.1f} | {lo*100:.1f}-{hi*100:.1f} | {np.mean(per_seed[mode])*100:.1f} ± {np.std(per_seed[mode], ddof=1)*100 if len(per_seed[mode]) > 1 else 0:.1f} | {d*100:+.1f} | {len(idx)} |")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    md = [f"# Site-wise test: train {a.train_prefix} ({len(tr_idx)} patients) -> test {a.test_prefix} ({len(te_idx)} patients, {int(E.sum())} deaths)\n",
          f"Config: {a.config}. Seeds: {a.seeds}. Wide intervals are expected with {int(E.sum())} test deaths.\n",
          "| model | C-index (seed ensemble) | 95% bootstrap CI | C per seed (mean ± SD) | minus stage-only | n test |", "|---|---|---|---|---|---|"] + rows
    (out / "site_results.md").write_text("\n".join(md)); (out / "site_results.json").write_text(json.dumps(res, indent=2))
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()