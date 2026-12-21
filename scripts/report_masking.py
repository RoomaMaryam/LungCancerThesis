"""Masking curve table + figure from runs/<mode>/results.json (made with --masking).

  python scripts/report_masking.py --results runs/intermediate/results.json

Fraction f for modality M = share of TEST patients whose M is removed (0 = natural missingness only,
1 = nobody has M). Everything else stays untouched. Mean +- SEM over the CV folds.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="runs/intermediate/results.json")
    a = ap.parse_args()
    r = json.loads(Path(a.results).read_text())
    folds = r.get("masking") or []
    if not folds:
        raise SystemExit("no masking results in this file: run with --masking (and not a unimodal mode)")
    mods = list(folds[0])
    fracs = list(folds[0][mods[0]])
    mean, sem = {}, {}
    for m in mods:
        v = np.array([[fold[m][f] for f in fracs] for fold in folds], float)  # folds x fractions
        mean[m] = np.nanmean(v, 0)
        sem[m] = np.nanstd(v, 0, ddof=1) / np.sqrt(np.isfinite(v).sum(0)) if len(v) > 1 else np.zeros(len(fracs))
    print(f"masking analysis for mode '{r['mode']}', C-index x100, mean +- SEM over {len(folds)} folds")
    print("fraction of test patients with the modality removed ->")
    print(f"{'modality':<10}" + "".join(f"{f:>14}" for f in fracs))
    for m in mods:
        print(f"{m:<10}" + "".join(f"{mean[m][i]*100:>8.1f}+-{sem[m][i]*100:<4.1f}" for i in range(len(fracs))))
    print("\ndrop from fraction 0 to 1 (percentage points):")
    for m in mods:
        print(f"  {m:<10}{(mean[m][-1]-mean[m][0])*100:+.1f}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.5, 4))
        x = [float(f) for f in fracs]
        for m in mods:
            ax.errorbar(x, mean[m] * 100, yerr=sem[m] * 100, marker="o", capsize=3, label=f"remove {m}")
        ax.axhline(50, color="grey", ls=":", lw=1)
        ax.set_xlabel("fraction of test patients with the modality removed")
        ax.set_ylabel("C-index (x100)")
        ax.set_title(f"Modality-masking: {r['mode']}")
        ax.legend()
        fig.tight_layout()
        png = Path(a.results).with_name("masking_curve.png")
        fig.savefig(png, dpi=200)
        print(f"\nfigure saved: {png}")
    except Exception as e:  # noqa: BLE001
        print(f"(figure skipped: {type(e).__name__}: {e})")


if __name__ == "__main__":
    main()