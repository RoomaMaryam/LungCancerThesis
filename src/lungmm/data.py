"""Data loading with explicit per-modality availability masks.

Expected files in cfg['data']['dir']:
  clinical.csv : id_col, time_col, event_col, numeric + categorical columns (NaN = missing)
  ct.npz       : ids (N,) str, feats (N, D)   -- frozen foundation-model vectors
  wsi.npz      : ids (M,) str, feats (M, D)   -- patients without a slide are simply absent
Everything that is learned from data (means, vocabularies) is fitted on the TRAIN
part of each fold only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import Dataset


@dataclass
class Records:
    ids: np.ndarray
    time: np.ndarray
    event: np.ndarray
    num: np.ndarray                 # [N, Fn] float, NaN = missing
    cat: np.ndarray                 # [N, Fc] object, NaN/None = missing
    vec: dict[str, np.ndarray]      # modality -> [N, D] float32 (zeros where missing)
    vec_missing: dict[str, np.ndarray]  # modality -> [N] bool


def load_records(dcfg: dict, root: str | Path = ".") -> Records:
    d = Path(root) / dcfg["dir"]
    df = pd.read_csv(d / dcfg["clinical_csv"])
    ids = df[dcfg["id_col"]].astype(str).to_numpy()
    num = df[dcfg["numeric"]].to_numpy(dtype=float) if dcfg["numeric"] else np.zeros((len(df), 0))
    cat = df[dcfg["categorical"]].astype(object).to_numpy() if dcfg["categorical"] else np.zeros((len(df), 0), object)
    vec, vmiss = {}, {}
    for name, v in dcfg.get("vectors", {}).items():
        z = np.load(d / v["file"], allow_pickle=False)
        lookup = {str(i): k for k, i in enumerate(z["ids"])}
        feats = z["feats"].astype(np.float32)
        if v.get("log1p"):  # skewed non-negative features (SUV, MTV, TLG): signed log1p before z-scoring
            feats = (np.sign(feats) * np.log1p(np.abs(feats))).astype(np.float32)
        out = np.zeros((len(df), feats.shape[1]), np.float32)
        miss = np.ones(len(df), bool)
        for r, pid in enumerate(ids):
            k = lookup.get(pid)
            if k is not None and np.isfinite(feats[k]).all():
                out[r], miss[r] = feats[k], False
        vec[name], vmiss[name] = out, miss
    return Records(ids, df[dcfg["time_col"]].to_numpy(float), df[dcfg["event_col"]].to_numpy(int),
                   num, cat, vec, vmiss)


class TabularPreprocessor:
    """z-score numerics (NaN-aware); integer-code categoricals (0 = missing/unseen)."""

    def fit(self, num: np.ndarray, cat: np.ndarray) -> "TabularPreprocessor":
        self.mean = np.nanmean(num, 0) if num.shape[1] else np.zeros(0)
        std = np.nanstd(num, 0) if num.shape[1] else np.zeros(0)
        self.mean = np.nan_to_num(self.mean)
        self.std = np.where(np.nan_to_num(std) < 1e-6, 1.0, np.nan_to_num(std))
        self.vocab = []
        for j in range(cat.shape[1]):
            vals = sorted({str(v) for v in cat[:, j] if not pd.isna(v)})
            self.vocab.append({v: i + 1 for i, v in enumerate(vals)})
        return self

    @property
    def cat_cards(self) -> list[int]:
        return [len(v) for v in self.vocab]

    def transform(self, num: np.ndarray, cat: np.ndarray):
        nmiss = np.isnan(num)
        n = np.where(nmiss, 0.0, (num - self.mean) / self.std)
        c = np.zeros(cat.shape, np.int64)
        for j, voc in enumerate(self.vocab):
            c[:, j] = [0 if pd.isna(v) else voc.get(str(v), 0) for v in cat[:, j]]
        return n.astype(np.float32), nmiss, c, c == 0


class MMDataset(Dataset):
    """Dict-of-tensors dataset. Keys: num,num_missing,cat,cat_missing,<mod>,<mod>_missing,time,event."""

    def __init__(self, t: dict[str, torch.Tensor], modalities: list[str]):
        self.t, self.modalities = t, modalities

    def __len__(self):
        return len(self.t["time"])

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.t.items()}

    def subset(self, idx) -> "MMDataset":
        idx = torch.as_tensor(idx)
        return MMDataset({k: v[idx] for k, v in self.t.items()}, self.modalities)

    def available(self, modality: str) -> np.ndarray:
        """[N] bool: patient has at least some data for this modality."""
        if modality == "clinical":
            m = torch.cat([self.t["num_missing"], self.t["cat_missing"]], 1).all(1)
        else:
            m = self.t[f"{modality}_missing"]
        return (~m).numpy()

    def with_masked(self, modality: str, frac: float, seed: int = 0) -> "MMDataset":
        """Extra-mask `frac` of the currently available patients for `modality`.

        Nested: masked(0.5) is a subset of masked(0.75) for the same seed (used by
        the modality-masking analysis, frac=0 is the natural baseline).
        """
        t = {k: v.clone() for k, v in self.t.items()}
        avail = np.flatnonzero(self.available(modality))
        order = np.random.default_rng(seed).permutation(avail)
        sel = torch.as_tensor(order[: int(round(frac * len(order)))], dtype=torch.long)
        if modality == "clinical":
            t["num_missing"][sel] = True
            t["cat_missing"][sel] = True
        else:
            t[f"{modality}_missing"][sel] = True
        return MMDataset(t, self.modalities)


def make_folds(event: np.ndarray, n_splits: int, seed: int, path: str | Path | None = None):
    """Stratified (by event) K-fold; saved to disk so EVERY experiment uses identical folds."""
    if path and Path(path).exists():
        return [(np.array(a), np.array(b)) for a, b in json.loads(Path(path).read_text())]
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    folds = [(tr, te) for tr, te in skf.split(np.zeros(len(event)), event)]
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps([[a.tolist(), b.tolist()] for a, b in folds]))
    return folds


def build_fold(rec: Records, train_idx, test_idx, cfg: dict):
    """Returns (train_ds, val_ds, test_ds, info). All statistics fitted on train only."""
    seed = cfg["train"]["seed"]
    tr, va = train_test_split(train_idx, test_size=cfg["train"]["val_fraction"],
                              stratify=rec.event[train_idx], random_state=seed)
    prep = TabularPreprocessor().fit(rec.num[tr], rec.cat[tr])
    stats = {}
    for m, x in rec.vec.items():
        ok = ~rec.vec_missing[m][tr]
        mu = x[tr][ok].mean(0) if ok.any() else np.zeros(x.shape[1], np.float32)
        sd = x[tr][ok].std(0) if ok.any() else np.ones(x.shape[1], np.float32)
        stats[m] = (mu, np.where(sd < 1e-6, 1.0, sd))

    def make(idx):
        n, nm, c, cm = prep.transform(rec.num[idx], rec.cat[idx])
        t = {"num": torch.tensor(n), "num_missing": torch.tensor(nm),
             "cat": torch.tensor(c), "cat_missing": torch.tensor(cm),
             "time": torch.tensor(rec.time[idx], dtype=torch.float32),
             "event": torch.tensor(rec.event[idx], dtype=torch.float32)}
        for m, x in rec.vec.items():
            miss = rec.vec_missing[m][idx]
            z = (x[idx] - stats[m][0]) / stats[m][1]
            z[miss] = 0.0
            t[m], t[f"{m}_missing"] = torch.tensor(z, dtype=torch.float32), torch.tensor(miss)
        return MMDataset(t, ["clinical", *rec.vec.keys()])

    info = {"n_num": rec.num.shape[1], "cat_cards": prep.cat_cards}
    return make(tr), make(va), make(test_idx), info
