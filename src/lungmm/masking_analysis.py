"""Modality-masking analysis (paper Sec. 'explainability', Fig. 4).

At test time one modality is progressively removed -- from its natural level of
missingness (fraction 0) to 100 % missing -- while the others stay untouched, and the
C-index is tracked. A bigger drop = the model relies more on that modality.
This is the *post-hoc* explanation of the base paper; it is also the evaluation
protocol you will reuse to test robustness of your own model.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

from .data import MMDataset
from .metrics import evaluate


def masking_curve(predictor, train_ds: MMDataset, test_ds: MMDataset, modality: str,
                  fractions: list[float], seed: int = 0) -> dict[str, float]:
    """Returns {fraction: C-index}. `predictor` needs a .risk(ds) method."""
    out = {}
    for fr in fractions:
        masked = test_ds.with_masked(modality, fr, seed)
        m = evaluate(train_ds.t["time"].numpy(), train_ds.t["event"].numpy(),
                     masked.t["time"].numpy(), masked.t["event"].numpy(), predictor.risk(masked))
        out[str(fr)] = m["c_index"]
    return out


def subset_scenarios(predictor, train_ds: MMDataset, test_ds: MMDataset, mods: list[str],
                     eval_mods: list[str] | None = None) -> dict:
    """"Only these modalities are present" for EVERY non-empty subset of `mods`.

    All subsets are scored on the SAME test patients: those who have every modality in `eval_mods`
    (default: all of `mods` except the sparse 'text'/AIM), so the numbers are comparable across subsets.
    Modalities outside the subset are hidden for all of those patients. Returns
    {"n": #patients, "c": {"clinical": C, "ct": C, "clinical+ct": C, ...}}."""
    eval_mods = eval_mods or [m for m in mods if m != "text"]
    keep = np.all([test_ds.available(m) for m in eval_mods], axis=0)
    base = test_ds.subset(np.flatnonzero(keep))
    out = {}
    for r in range(1, len(mods) + 1):
        for subset in combinations(mods, r):
            ds = base
            for m in mods:
                if m not in subset:
                    ds = ds.with_masked(m, 1.0)
            out["+".join(subset)] = evaluate(train_ds.t["time"].numpy(), train_ds.t["event"].numpy(),
                                             ds.t["time"].numpy(), ds.t["event"].numpy(),
                                             predictor.risk(ds))["c_index"]
    return {"n": int(keep.sum()), "c": out}