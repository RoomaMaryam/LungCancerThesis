"""Kaplan-Meier risk-group curves and Integrated Brier Score (IBS) from out-of-fold predictions.

  python scripts/km_ibs.py --config configs/radiogenomics_pet_v2.yaml --out runs/km_ibs

Uses ONE repeat of the saved 5-fold split (folds file in the config). For every fold and model:
  * the model is trained on the training part, risk scores are computed for train and test patients;
  * KM / log-rank: test patients of each fold are split at that fold's MEDIAN test risk (high / low) and the
    groups of all 5 folds are pooled (scores of different folds are never compared directly);
  * IBS: the risk score is turned into a survival curve by a one-covariate Cox model fitted on the TRAINING
    scores (calibration step, needed because early/late/RSF scores are not log-hazards). The IBS is computed
    with scikit-survival on a time grid inside the test follow-up and compared with a 'no-information' model
    (training Kaplan-Meier curve for everybody). IBS skill = 1 - IBS / IBS_null (higher is better, 0 = no gain).
Caveat: scores of flexible models are over-fitted on the training patients, which makes this calibration
step optimistic or pessimistic; IBS differences between models are therefore only indicative.
Writes <out>/km_<model>.png, km_all.png and km_ibs_results.md.
"""
import argparse
import copy
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lungmm.data import build_fold, load_records, make_folds  # noqa: E402
from lungmm.missing import resolve_vector_dims  # noqa: E402
from lungmm.train import train_mode  # noqa: E402

MODES = ["unimodal:clinical", "intermediate", "late", "rsf"]


def surv_matrix(train_score, train_t, train_e, test_score, times):
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    from sksurv.util import Surv
    z = (train_score - train_score.mean()) / (train_score.std() + 1e-9)
    zt = (test_score - train_score.mean()) / (train_score.std() + 1e-9)
    m = CoxPHSurvivalAnalysis(alpha=1e-3).fit(z[:, None], Surv.from_arrays(train_e.astype(bool), train_t))
    fns = m.predict_survival_function(zt[:, None])
    return np.asarray([[fn(t) for t in times] for fn in fns])


def km_null(train_t, train_e, n, times):
    from sksurv.nonparametric import kaplan_meier_estimator
    tt, s = kaplan_meier_estimator(train_e.astype(bool), train_t)
    s_at = np.asarray([s[np.searchsorted(tt, t, side="right") - 1] if t >= tt[0] else 1.0 for t in times])
    return np.tile(s_at, (n, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/radiogenomics_pet_v2.yaml")
    ap.add_argument("--out", default="runs/km_ibs")
    ap.add_argument("--modes", nargs="*", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-epochs", type=int, default=None, help="quick tests only")
    a = ap.parse_args()
    from sksurv.compare import compare_survival
    from sksurv.metrics import integrated_brier_score
    from sksurv.nonparametric import kaplan_meier_estimator
    from sksurv.util import Surv

    cfg = yaml.safe_load(open(a.config))
    if a.max_epochs:
        cfg["train"]["max_epochs"] = a.max_epochs
    cfg = resolve_vector_dims(cfg)
    rec = load_records(cfg["data"])
    modes = a.modes or MODES
    folds = make_folds(rec.event, cfg["train"]["n_folds"], cfg["train"]["seed"], cfg["run"].get("folds_file"))
    pooled = {m: {"t": [], "e": [], "g": []} for m in modes}
    ibs = {m: [] for m in modes}; ibs_null = []
    for f, (tr_idx, te_idx) in enumerate(folds):
        torch.manual_seed(cfg["train"]["seed"] + f); np.random.seed(cfg["train"]["seed"] + f)
        tr, va, te, info = build_fold(rec, tr_idx, te_idx, copy.deepcopy(cfg))
        ttr, etr = tr.t["time"].numpy(), tr.t["event"].numpy()
        tte, ete = te.t["time"].numpy(), te.t["event"].numpy()
        hi = min(np.percentile(tte, 80), 0.95 * ttr.max())
        times = np.linspace(np.percentile(tte, 10), hi, 30)
        ytr, yte = Surv.from_arrays(etr.astype(bool), ttr), Surv.from_arrays(ete.astype(bool), tte)
        ibs_null.append(integrated_brier_score(ytr, yte, km_null(ttr, etr, len(tte), times), times))
        for m in modes:
            pred = train_mode(m, cfg, tr, va, info, a.device)
            r_te, r_tr = pred.risk(te), pred.risk(tr)
            g = (r_te > np.median(r_te)).astype(int)  # 1 = high risk
            pooled[m]["t"].append(tte); pooled[m]["e"].append(ete); pooled[m]["g"].append(g)
            try:
                ibs[m].append(integrated_brier_score(ytr, yte, surv_matrix(r_tr, ttr, etr, r_te, times), times))
            except Exception as ex:  # noqa: BLE001
                print(f"fold {f} {m}: IBS failed {type(ex).__name__}: {ex}")
        print(f"fold {f} done", flush=True)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(modes), figsize=(4.2 * len(modes), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    rows = []
    n0 = float(np.mean(ibs_null))
    for ax, m in zip(axes, modes):
        t, e, g = (np.concatenate(pooled[m][k]) for k in ("t", "e", "g"))
        y = Surv.from_arrays(e.astype(bool), t)
        try:
            chi2, p = compare_survival(y, g)
        except Exception:  # noqa: BLE001
            p = float("nan")
        for grp, lab, col in ((0, "low risk", "#2E75B6"), (1, "high risk", "#C55A11")):
            tt, s = kaplan_meier_estimator(e[g == grp].astype(bool), t[g == grp])
            ax.step(tt / 365.25, s, where="post", label=f"{lab} (n={int((g == grp).sum())})", color=col, lw=2)
        ax.set_title(f"{m}\nlog-rank p = {p:.3g}", fontsize=10); ax.set_xlabel("years from surgery"); ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower left")
        fig2, ax2 = plt.subplots(figsize=(4.4, 3.8))
        for grp, lab, col in ((0, "low risk", "#2E75B6"), (1, "high risk", "#C55A11")):
            tt, s = kaplan_meier_estimator(e[g == grp].astype(bool), t[g == grp])
            ax2.step(tt / 365.25, s, where="post", label=lab, color=col, lw=2)
        ax2.set_title(f"{m}: log-rank p = {p:.3g}", fontsize=10); ax2.set_xlabel("years from surgery"); ax2.set_ylabel("survival probability")
        ax2.set_ylim(0, 1.02); ax2.grid(alpha=0.3); ax2.legend(fontsize=8); fig2.tight_layout()
        fig2.savefig(out / f"km_{m.replace(':', '_')}.png", dpi=200); plt.close(fig2)
        b = float(np.mean(ibs[m])) if ibs[m] else float("nan")
        rows.append(f"| {m} | {p:.3g} | {b:.3f} ± {np.std(ibs[m], ddof=1) / np.sqrt(len(ibs[m])) if len(ibs[m]) > 1 else 0:.3f} | {1 - b / n0:+.3f} |")
    axes[0].set_ylabel("survival probability")
    fig.tight_layout(); fig.savefig(out / "km_all.png", dpi=200)
    md = ["# Kaplan-Meier risk groups and IBS (out-of-fold, one 5-fold repeat)\n",
          f"No-information model (training Kaplan-Meier): IBS = {n0:.3f}. Lower IBS is better; skill = 1 - IBS/IBS_null.\n",
          "| model | log-rank p (high vs low risk) | IBS (mean ± SEM over folds) | IBS skill |", "|---|---|---|---|"] + rows
    (out / "km_ibs_results.md").write_text("\n".join(md)); print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()