"""Classical survival-ML baselines on the SAME folds / missing-modality protocol as the neural models.

Modes (train.py):  ridge | rsf | gbs   -> Cox ridge, Random Survival Forest, Gradient-boosted survival.
Suffix '@ct+pet' = ORACLE trained on (and looking at) only those modalities, e.g. 'ridge@ct+pet' is what you
could have if clinical data did not exist at all.  Comparing a fused model whose clinical data was REMOVED at
test time with the oracle trained without clinical data tells how much it loses to 'having trained for it'.

Missing handling (standard): numerics -> train mean (0 after z-scoring) + 'was missing' flag per column that has
gaps in training; categoricals -> one-hot with an explicit 'missing' level; a missing vector modality -> 0 + a
'modality missing' flag.  High-dimensional vectors (CT, 2048-d) -> PCA(10) fitted on TRAIN patients that have it.
Hyper-parameters are fixed a priori (not tuned on the test folds).
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA

from .data import MMDataset

PCA_K, PCA_ABOVE = 10, 64


class FlatFeatures:
    def __init__(self, tr: MMDataset, mods: list[str]):
        self.mods = mods
        t = tr.t
        self.card = (t["cat"].max(0).values + 1).clamp(min=1).tolist() if t["cat"].shape[1] else []
        self.num_flag = (t["num_missing"].any(0)).numpy() if t["num"].shape[1] else np.zeros(0, bool)
        self.pca = {}
        for m in mods:
            if m == "clinical":
                continue
            ok = ~t[f"{m}_missing"].numpy()
            x = t[m].numpy()
            if x.shape[1] > PCA_ABOVE and ok.sum() > PCA_K + 2:
                self.pca[m] = PCA(PCA_K, random_state=0).fit(x[ok])

    def __call__(self, ds: MMDataset) -> np.ndarray:
        t, blocks = ds.t, []
        for m in self.mods:
            if m == "clinical":
                n = t["num"].numpy().copy()
                nm = t["num_missing"].numpy()
                n[nm] = 0.0
                blocks += [n, nm[:, self.num_flag].astype(np.float32)]
                c, cm = t["cat"].numpy(), t["cat_missing"].numpy()
                for j, k in enumerate(self.card):
                    code = np.where(cm[:, j], 0, np.clip(c[:, j], 0, k - 1))
                    blocks.append(np.eye(k, dtype=np.float32)[code])
                blocks.append((nm.all(1) & cm.all(1)).astype(np.float32)[:, None])
            else:
                x, miss = t[m].numpy(), t[f"{m}_missing"].numpy()
                z = self.pca[m].transform(x) if m in self.pca else x
                z = np.where(miss[:, None], 0.0, z)
                blocks += [z.astype(np.float32), miss.astype(np.float32)[:, None]]
        return np.concatenate(blocks, 1)


def _make(kind: str, seed: int):
    if kind == "ridge":
        from sksurv.linear_model import CoxPHSurvivalAnalysis
        return CoxPHSurvivalAnalysis(alpha=10.0)
    if kind == "rsf":
        from sksurv.ensemble import RandomSurvivalForest
        return RandomSurvivalForest(n_estimators=200, min_samples_leaf=8, max_features="sqrt", n_jobs=-1, random_state=seed)
    if kind == "gbs":
        from sksurv.ensemble import GradientBoostingSurvivalAnalysis
        return GradientBoostingSurvivalAnalysis(n_estimators=100, learning_rate=0.05, max_depth=2, subsample=0.7, random_state=seed)
    raise ValueError(kind)


class FlatPredictor:
    def __init__(self, kind: str, tr: MMDataset, mods: list[str], seed: int = 0):
        self.feat = FlatFeatures(tr, mods)
        y = np.array(list(zip(tr.t["event"].numpy() > 0.5, tr.t["time"].numpy().astype(float))),
                     dtype=[("event", bool), ("time", float)])
        X = self.feat(tr)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6      # scale all columns (Cox ridge needs it; trees do not care)
        self.model = _make(kind, seed).fit((X - self.mu) / self.sd, y)

    def risk(self, ds: MMDataset) -> np.ndarray:
        return np.asarray(self.model.predict((self.feat(ds) - self.mu) / self.sd), float)


def parse_mode(mode: str):
    """'rsf@ct+pet' -> ('rsf', ['ct','pet']);  'rsf' -> ('rsf', None)."""
    kind, _, sub = mode.partition("@")
    return kind, (sub.split("+") if sub else None)