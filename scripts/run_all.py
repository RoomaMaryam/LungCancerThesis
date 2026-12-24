"""ONE command that runs every experiment of the missing-modality study and writes the comparison tables.

  python scripts/run_all.py --config configs/radiogenomics_ct.yaml --tag s1 --repeats 3
  python scripts/run_all.py --config configs/radiogenomics_ct.yaml --tag s1 --repeats 3 --only intermediate imputed
  python scripts/run_all.py --config configs/radiogenomics_ct.yaml --tag s1 --list      # just show the plan

Results go to runs/<tag>/<experiment>/results.json and the tables to runs/<tag>/comparison.md.
Finished experiments are SKIPPED (results.json exists) unless --force, so you can stop and restart.

See plan() for the experiment list. *_wo_<modality> = oracle trained without that modality.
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
        "late": ("late", {}),                  # rank aggregation (paper)
        "late_z": ("late_z", {}),
        "early": ("early", {}),
        "intermediate": ("intermediate", {}),  # pretrained + frozen encoders
        "frozen_odst": ("frozen_odst", {}),
        "intermediate_md": ("intermediate", {"modality_dropout": DROPOUT}),
        "joint": ("joint", {}),                # our variant: encoders trained with the fusion head
        "joint_md": ("joint", {"modality_dropout": DROPOUT}),
        "joint_aux": ("joint", {"aux_weight": AUX}),
        "joint_aux_md": ("joint", {"aux_weight": AUX, "modality_dropout": DROPOUT}),
        "joint_aux_asym": ("joint", {"aux_weight": 1.0,
                                     "modality_dropout": {m: (0.5 if m == "clinical" else 0.2) for m in mods}}),
        "imputed": ("imputed", {}),
        "m3net2": ("m3net2", {"m3net_dim": 5}),
        "m3net2_d10": ("m3net2", {"m3net_dim": 10}),
        "ridge": ("ridge", {}), "rsf": ("rsf", {}), "gbs": ("gbs", {}),
    })
    # ORACLES: trained WITHOUT one modality
    for m in mods:
        rest = [x for x in mods if x != m]
        for k in ("ridge", "rsf"):
            p[f"{k}_wo_{m}"] = (f"{k}@" + "+".join(rest), {})
        for k in ("intermediate", "late", "early"):  # same family as the fused model
            p[f"{k}_wo_{m}"] = (k, {"modalities": rest})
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
        over = dict(over)
        if "modalities" in over:                                   # neural oracle: train without one modality
            cfg["modalities"] = over.pop("modalities")
        cfg["train"].update(over)                                  # ... then switches on only what it names
        fusion = not mode.startswith("unimodal:") and "@" not in mode and "_wo_" not in n
        run(cfg, mode, out, masking=fusion, device=a.device, root=ROOT, repeats=a.repeats, subsets=fusion)
        done.append(str(ROOT / out))

    ref = "intermediate" if (Path("runs") / a.tag / "intermediate").exists() else Path(done[0]).name
    subprocess.run([sys.executable, str(ROOT / "scripts/compare_runs.py"), "--ref", ref,
                    "--out", str(ROOT / "runs" / a.tag / "comparison.md"), *done], check=False)


if __name__ == "__main__":
    main()