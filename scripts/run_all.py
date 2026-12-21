"""ONE command that runs every experiment of the missing-modality study and writes the comparison tables.

  python scripts/run_all.py --config configs/radiogenomics_ct.yaml --tag s1 --repeats 3
  python scripts/run_all.py --config configs/radiogenomics_ct.yaml --tag s1 --repeats 3 --only intermediate imputed
  python scripts/run_all.py --config configs/radiogenomics_ct.yaml --tag s1 --list      # just show the plan

Results go to runs/<tag>/<experiment>/results.json and the tables to runs/<tag>/comparison.md.
Finished experiments are SKIPPED (results.json exists) unless --force, so you can stop and restart.

Experiments (the thesis question: does the model still work when modalities are missing, and does it
really use all of them?):
  uni_<m>              one model per modality (reference for 'does fusion add anything?')
  late / early         base-paper fusion variants
  intermediate         base paper ConcatODST + NAIM masking (the baseline)
  imputed              imputation baseline (mean/mode filling, model never told what is missing)
  intermediate_md      + modality dropout  (learn to cope with missing modalities)
  intermediate_aux     + per-modality auxiliary loss (force EVERY modality to be informative, counters dominance)
  intermediate_aux_md  both together (our proposed training)
  m3net2 / m3net2_d10  M3Net2 (Gao et al. 2020) fusion design with Dim=5 / Dim=10 (published missing-modality baseline)
  ridge / rsf / gbs    classical survival ML (Cox ridge, random survival forest, gradient boosting), same folds/protocol
  ridge_wo_<m>, rsf_wo_<m>  ORACLES trained without modality <m>: the reference for 'how good could we be after removing <m>'
  intermediate_aux_asym aux weight 1.0 + dropout clinical 0.5 / others 0.2 (targets the 'clinical removed' gap)
The strengths (dropout 0.3, aux weight 0.5) are starting values, not tuned: change them below / in the config.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lungmm.train import run  # noqa: E402

DROPOUT, AUX = 0.3, 0.5


def plan(mods: list[str]) -> dict[str, tuple[str, dict]]:
    p = {f"uni_{m}": (f"unimodal:{m}", {}) for m in mods}
    p.update({
        "late": ("late", {}),
        "early": ("early", {}),
        "intermediate": ("intermediate", {}),
        "imputed": ("imputed", {}),
        "m3net2": ("m3net2", {"m3net_dim": 5}),
        "m3net2_d10": ("m3net2", {"m3net_dim": 10}),
        "intermediate_md": ("intermediate", {"modality_dropout": DROPOUT}),
        "intermediate_aux": ("intermediate", {"aux_weight": AUX}),
        "intermediate_aux_md": ("intermediate", {"aux_weight": AUX, "modality_dropout": DROPOUT}),
        # asymmetric: hide the dominant modality (clinical) most often, so the others MUST learn to carry the prediction
        # classical ML baselines on the same folds + protocol (src/lungmm/classic.py)
        "ridge": ("ridge", {}), "rsf": ("rsf", {}), "gbs": ("gbs", {}),
        # ORACLES: trained WITHOUT one modality (what you could have if that modality never existed)
        **{f"{k}_wo_{m}": (f"{k}@" + "+".join(x for x in mods if x != m), {}) for k in ("ridge", "rsf") for m in mods},
        "intermediate_aux_asym": ("intermediate", {"aux_weight": 1.0,
                                                   "modality_dropout": {m: (0.5 if m == "clinical" else 0.2) for m in mods}}),
    })
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", default="s1", help="runs/<tag>/ output folder")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    base = yaml.safe_load(Path(a.config).read_text())
    mods = base.get("modalities") or ["clinical", *base["data"]["vectors"]]
    experiments = plan(mods)
    names = a.only or list(experiments)
    unknown = [n for n in names if n not in experiments]
    if unknown:
        raise SystemExit(f"unknown experiment(s) {unknown}; choose from {list(experiments)}")
    print(f"config {a.config} | modalities {mods} | repeats {a.repeats} | folds/repeat {base['train']['n_folds']}")
    for n in names:
        print(f"  - {n}: mode={experiments[n][0]} {experiments[n][1]}")
    if a.list:
        return

    done = []
    for n in names:
        mode, over = experiments[n]
        out = Path("runs") / a.tag / n
        if (ROOT / out / "results.json").exists() and not a.force:
            print(f"\n=== {n}: already done, skipping (use --force to redo)")
            done.append(str(ROOT / out))
            continue
        print(f"\n=== {n} ===", flush=True)
        cfg = yaml.safe_load(Path(a.config).read_text())
        cfg["train"].update(modality_dropout=0.0, aux_weight=0.0)  # every experiment starts from "off" ...
        cfg["train"].update(over)                                  # ... then switches on only what it names
        fusion = not mode.startswith("unimodal:") and "@" not in mode
        run(cfg, mode, out, masking=fusion, device=a.device, root=ROOT, repeats=a.repeats, subsets=fusion)
        done.append(str(ROOT / out))

    ref = "intermediate" if (Path("runs") / a.tag / "intermediate").exists() else Path(done[0]).name
    subprocess.run([sys.executable, str(ROOT / "scripts/compare_runs.py"), "--ref", ref,
                    "--out", str(ROOT / "runs" / a.tag / "comparison.md"), *done], check=False)


if __name__ == "__main__":
    main()