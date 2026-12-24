"""Stage-only baseline: Cox ridge on T, N, M stage, same folds and repeats as the other runs.

  python scripts/stage_baseline.py
"""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lungmm.train import run  # noqa: E402

cfg = yaml.safe_load((ROOT / "configs/radiogenomics_pet_v2.yaml").read_text())
cfg["data"]["numeric"] = []
cfg["data"]["categorical"] = ["t_stage", "n_stage", "m_stage"]
run(cfg, "ridge@clinical", "runs/s7/stage_only", root=ROOT, repeats=3)