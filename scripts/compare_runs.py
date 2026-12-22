"""Compare several runs in ONE place: accuracy, robustness to removed modalities, every modality subset.

  python scripts/compare_runs.py --ref intermediate runs/intermediate runs/intermediate_md03 runs/imputed ...
  (the first run, or the one named by --ref, is the reference; run names = folder names)

Tables written to <out> (default runs/comparison.md) and printed:
  1. C-index / Uno C / td-AUC (mean +- SEM over folds) and the DIFFERENCE to the reference with a p-value.
     p-value = Nadeau-Bengio corrected resampled t-test on the paired (same split) fold differences.
     It corrects the optimism of an ordinary paired t-test when folds share training data; with few
     folds/repeats it stays conservative, so a big p-value means "cannot tell", NOT "no difference".
  2. Modality masking: C-index with 0 % / 100 % of the test patients having the modality removed, and the drop.
  2b. Oracle gap (needs runs named <model>_wo_<modality>, made by run_all.py).
  2c. SAME-FAMILY oracle gap: run X vs run X_wo_<modality> (same architecture), with a paired corrected p-value.
  3. 'Only these modalities are present' scores (needs runs made with --subsets).
All runs must use the same folds (same --repeats and seeds), which is the default.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats


def load(p: str) -> dict:
    p = Path(p)
    p = p / "results.json" if p.is_dir() else p
    r = json.loads(p.read_text())
    r["name"] = p.parent.name
    return r


def corrected_t(a: np.ndarray, b: np.ndarray, n_train: np.ndarray, n_test: np.ndarray):
    """Nadeau & Bengio (2003). a, b: per-fold scores of two models on the SAME splits."""
    ok = np.isfinite(a) & np.isfinite(b)
    d, k = (a - b)[ok], int(ok.sum())
    if k < 3 or np.allclose(d.std(ddof=1), 0):
        return float(d.mean()) if k else float("nan"), float("nan")
    var = d.var(ddof=1)
    t = d.mean() / np.sqrt((1.0 / k + float(np.mean(n_test[ok] / n_train[ok]))) * var)
    return float(d.mean()), float(2 * stats.t.sf(abs(t), k - 1))


def col(r: dict, key: str) -> np.ndarray:
    return np.array([f[key] for f in r["folds"]], float)


def fmt(x, pct=True):
    return "nan" if not np.isfinite(x) else (f"{x*100:.1f}" if pct else f"{x:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ref", default=None, help="run name used as reference (default: first)")
    ap.add_argument("--out", default="runs/comparison.md")
    a = ap.parse_args()
    runs = [load(p) for p in a.runs]
    ref = next((r for r in runs if r["name"] == a.ref), runs[0])
    lines = []

    # ---- 1. accuracy
    lines += [f"## 1. Accuracy (reference = {ref['name']}; C-index x100; {len(ref['folds'])} fold results)", "",
              "| run | C-index | Uno C | td-AUC | diff C vs ref | p (corrected t) |", "|---|---|---|---|---|---|"]
    for r in runs:
        s = r["summary"]
        cell = lambda k: f"{s[k]['mean']*100:.1f} ± {s[k]['sem']*100:.1f}"  # noqa: E731
        if r is ref or len(r["folds"]) != len(ref["folds"]):
            d, p = (float("nan"),) * 2
        else:
            d, p = corrected_t(col(r, "c_index"), col(ref, "c_index"), col(ref, "n_train"), col(ref, "n_test"))
        lines.append(f"| {r['name']} | {cell('c_index')} | {cell('uno_c')} | {cell('td_auc')} | "
                     f"{'+' if d > 0 else ''}{fmt(d)} | {fmt(p, pct=False)} |")

    # ---- 2. masking
    if any(r["masking"] for r in runs):
        lines += ["", "## 2. Robustness: C-index x100 when ONE modality is removed from the test patients", "",
                  "| run | removed | 0 % | 100 % | drop |", "|---|---|---|---|---|"]
        for r in runs:
            if not r["masking"]:
                continue
            for m in r["masking"][0]:
                fr = list(r["masking"][0][m])
                v0 = np.nanmean([c[m][fr[0]] for c in r["masking"]])
                v1 = np.nanmean([c[m][fr[-1]] for c in r["masking"]])
                lines.append(f"| {r['name']} | {m} | {fmt(v0)} | {fmt(v1)} | {'+' if v1 > v0 else ''}{fmt(v1 - v0)} |")

    # ---- 2b. oracle gap: after removing modality m vs a model TRAINED without m (runs named *_wo_<m>)
    oracles = {}
    for r in runs:
        mm = re.fullmatch(r".*_wo_(.+)", r["name"])
        if mm:
            oracles.setdefault(mm.group(1), []).append(r)
    if oracles and any(r["masking"] for r in runs):
        lines += ["", "## 2b. Oracle gap: modality REMOVED at test time vs. a model TRAINED without it (C-index x100)", "",
                  "Gap = (fused model with the modality removed) - (best oracle trained without it). 0 = as good as having",
                  "trained for the missing case; negative = loses to the oracle.", "",
                  "| run | removed | after removal | best oracle | oracle name | gap |", "|---|---|---|---|---|---|"]
        for r in runs:
            if not r["masking"]:
                continue
            for m in r["masking"][0]:
                if m not in oracles:
                    continue
                fr = list(r["masking"][0][m])
                v1 = np.nanmean([c[m][fr[-1]] for c in r["masking"]])
                o = max(oracles[m], key=lambda x: x["summary"]["c_index"]["mean"])
                ov = o["summary"]["c_index"]["mean"]
                lines.append(f"| {r['name']} | {m} | {fmt(v1)} | {fmt(ov)} | {o['name']} | {'+' if v1 > ov else ''}{fmt(v1 - ov)} |")

    # ---- 2c. SAME-FAMILY oracle gap: run "X" vs run "X_wo_<m>" (same architecture, trained without <m>)
    fam = []
    for r in runs:
        if not r["masking"]:
            continue
        for m in r["masking"][0]:
            o = next((x for x in runs if x["name"] == f"{r['name']}_wo_{m}"), None)
            if o is not None and len(o["folds"]) == len(r["folds"]):
                fr = list(r["masking"][0][m])
                after = np.array([c[m][fr[-1]] for c in r["masking"]], dtype=float)
                orc = np.array([f["c_index"] for f in o["folds"]], dtype=float)
                ntr = np.array([f["n_train"] for f in r["folds"]], dtype=float)
                nte = np.array([f["n_test"] for f in r["folds"]], dtype=float)
                d, pv = corrected_t(after, orc, ntr, nte)
                fam.append(f"| {r['name']} | {m} | {fmt(np.nanmean(after))} | {fmt(np.nanmean(orc))} | "
                           f"{'+' if d > 0 else ''}{fmt(d)} | {pv:.3f} |")
    if fam:
        lines += ["", "## 2c. SAME-FAMILY oracle gap (run X with a modality removed vs run X_wo_<modality>, same architecture)", "",
                  "Gap = removed-at-test minus trained-without. Paired per fold; p = Nadeau-Bengio corrected t-test for gap = 0.",
                  "A large p means 'cannot tell the two apart', i.e. no evidence of a loss.", "",
                  "| run | removed | after removal | oracle (same family) | gap | p |", "|---|---|---|---|---|---|", *fam]

    # ---- 3. subsets
    if any(r.get("subsets") for r in runs):
        names = list(next(r for r in runs if r.get("subsets"))["subsets"][0]["c"])
        lines += ["", "## 3. Only these modalities are present (same test patients for every column)", "",
                  "| run | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for r in runs:
            if r.get("subsets"):
                row = [fmt(np.nanmean([f["c"].get(n, np.nan) for f in r["subsets"]])) for n in names]
                lines.append(f"| {r['name']} | " + " | ".join(row) + " |")
        n_eval = int(np.mean([f["n"] for r in runs if r.get("subsets") for f in r["subsets"]]))
        lines.append(f"\n(about {n_eval} test patients per fold are scored in this table)")

    text = "\n".join(lines)
    print(text)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(f"\nsaved: {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()