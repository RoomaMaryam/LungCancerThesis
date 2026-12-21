"""Tools for the thesis' main topic: handling missing modalities.

1. `random_modality_dropout`  - TRAINING-time augmentation. Whole modalities are hidden at random so the
   fusion model must learn to predict from whatever is left (the paper trains only on the *natural*
   missingness, which is why the baseline collapses when clinical data is removed at test time).
2. `impute_dataset`           - the IMPUTATION BASELINE: fill every missing value / modality with a train
   statistic and tell the model nothing is missing. Compare it with the NAIM masking model.
3. `resolve_vector_dims`      - read `dim` / `n_tokens` of a vector modality (CT, PET, AIM text) from its .npz,
   so a new modality needs no hand-written numbers.

Batches are dicts of tensors as produced by `data.MMDataset` (keys: num, num_missing, cat, cat_missing,
<mod>, <mod>_missing, time, event).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data import MMDataset


# ----------------------------------------------------------------- availability
def batch_available(batch: dict[str, torch.Tensor], modality: str) -> torch.Tensor:
    """[B] bool: the patient has at least some data for `modality`."""
    if modality == "clinical":
        return ~torch.cat([batch["num_missing"], batch["cat_missing"]], 1).all(1)
    return ~batch[f"{modality}_missing"]


def _hide(batch: dict[str, torch.Tensor], modality: str, rows: torch.Tensor) -> None:
    """Mark `modality` as missing for the patients in the boolean mask `rows` (in place)."""
    if modality == "clinical":
        batch["num_missing"][rows] = True
        batch["cat_missing"][rows] = True
    else:
        batch[f"{modality}_missing"][rows] = True


def _prob(p, modality: str) -> float:
    return float(p.get(modality, 0.0)) if isinstance(p, dict) else float(p)


# --------------------------------------------------------------- modality dropout
def random_modality_dropout(batch: dict[str, torch.Tensor], modalities: list[str], p,
                            generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
    """Hide each available modality of each patient independently with probability `p`
    (a float, or {modality: prob}). Every patient keeps at least ONE of the modalities
    he/she had, so no patient becomes completely empty. Returns a new batch (input untouched)."""
    out = {k: v.clone() for k, v in batch.items()}
    if not modalities or all(_prob(p, m) <= 0 for m in modalities):
        return out
    B = out["time"].shape[0]
    avail = torch.stack([batch_available(out, m) for m in modalities], 1)  # [B, M]
    drop = torch.stack([torch.rand(B, generator=generator) < _prob(p, m) for m in modalities], 1) & avail
    # patients who would lose everything keep one randomly chosen available modality
    lost_all = avail.any(1) & ~(avail & ~drop).any(1)
    if lost_all.any():
        w = avail.float() * torch.rand(B, len(modalities), generator=generator)
        keep = F_onehot(w.argmax(1), len(modalities)).bool()
        drop = torch.where(lost_all[:, None], drop & ~keep, drop)
    for j, m in enumerate(modalities):
        if drop[:, j].any():
            _hide(out, m, drop[:, j])
    return out


def F_onehot(idx: torch.Tensor, n: int) -> torch.Tensor:
    return torch.nn.functional.one_hot(idx, n)


# --------------------------------------------------------------------- imputation
class Imputer:
    """Fitted on TRAIN data only. Vectors / numerics are already z-scored by `build_fold`, so the train
    mean is 0; categoricals get the most frequent train category (the 'mean/mode imputation' baseline)."""

    def __init__(self, ref: MMDataset):
        cat, cmiss = ref.t["cat"], ref.t["cat_missing"]
        modes = []
        for j in range(cat.shape[1]):
            vals = cat[:, j][~cmiss[:, j]]
            modes.append(int(torch.bincount(vals).argmax()) if len(vals) else 0)
        self.cat_mode = torch.tensor(modes, dtype=cat.dtype)
        self.modalities = [m for m in ref.modalities if m != "clinical"]

    def __call__(self, ds: MMDataset) -> MMDataset:
        t = {k: v.clone() for k, v in ds.t.items()}
        t["num"][t["num_missing"]] = 0.0
        if t["cat"].shape[1]:
            fill = self.cat_mode.expand_as(t["cat"])
            t["cat"] = torch.where(t["cat_missing"], fill, t["cat"])
        t["num_missing"] = torch.zeros_like(t["num_missing"])
        t["cat_missing"] = torch.zeros_like(t["cat_missing"])
        for m in self.modalities:
            t[m][t[f"{m}_missing"]] = 0.0  # train mean of a z-scored vector
            t[f"{m}_missing"] = torch.zeros_like(t[f"{m}_missing"])
        return MMDataset(t, ds.modalities)


def impute_dataset(ref: MMDataset, *datasets: MMDataset) -> tuple[MMDataset, ...]:
    imp = Imputer(ref)
    return tuple(imp(d) for d in datasets)


# ------------------------------------------------------------ vector dims from .npz
def resolve_vector_dims(cfg: dict, root: str | Path = ".") -> dict:
    """Fill `dim` (and `n_tokens` if missing/'auto') of every vector modality from its .npz file.
    Returns a modified COPY of cfg. Lets you add PET or AIM-text vectors without counting dimensions."""
    import copy

    cfg = copy.deepcopy(cfg)
    d = Path(root) / cfg["data"]["dir"]
    for name, v in cfg["data"].get("vectors", {}).items():
        dim = v.get("dim")
        if dim in (None, "auto"):
            dim = int(np.load(d / v["file"], allow_pickle=False)["feats"].shape[1])
            v["dim"] = dim
        if v.get("n_tokens") in (None, "auto"):
            v["n_tokens"] = next(n for n in (32, 16, 8, 4, 2, 1) if dim % n == 0)
    return cfg
