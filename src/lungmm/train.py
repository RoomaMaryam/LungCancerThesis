"""5-fold cross-validation for the baseline experiments.

Modes
  unimodal:<clinical|ct|wsi>  one NAIM+ODST model
  intermediate                paper's ConcatODST: unimodal encoders pre-trained on the fold, FROZEN, concat -> FC(1/3) -> ODST -> FC
  early                       paper's early fusion: ONE NAIM+ODST on the tokens of all modalities, end-to-end
  late                        unimodal models, risk RANKS averaged over the available modalities (paper: rank-based)
  late_z                      same, z-scored risks instead of ranks (what runs s1-s6 called "late")
  joint                       OUR variant: ConcatODST with encoders trained together with the fusion head
                              (called "intermediate" in runs s1-s6; supports aux loss / modality dropout best)
  frozen_odst                 frozen encoders, concat -> ODST -> FC (no 1/3 FC layer; called "early" in runs s1-s6)
  imputed                     IMPUTATION BASELINE: ConcatODST trained/tested on mean/mode-imputed data
  m3net2                      M3Net2 (Gao et al. 2020) fusion design: per-modality Dim-d features, per-path Cox losses,
                              combined path trained on complete patients only; train.m3net_dim sets Dim (default 5)

Missing-modality training (thesis contribution): set  train.modality_dropout: 0.3  in the config
(or --modality-dropout 0.3). A float applies to every modality, a dict {clinical: 0.4, ct: 0.2} sets it
per modality. It is used by the fusion modes (intermediate / early / joint / frozen_odst) only; late fusion and unimodal models are unaffected.

Usage
  python -m lungmm.train --config configs/default.yaml --mode intermediate --out runs/intermediate
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .data import MMDataset, build_fold, load_records, make_folds
from .fusion import M3Net2Net, MultimodalNet, build_early, build_unimodal
from .losses import cox_ph_loss
from .metrics import evaluate, mean_sem
from .missing import Imputer, batch_available, random_modality_dropout, resolve_vector_dims


# ----------------------------------------------------------------- predictors
def _to(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def predict_risk(net: torch.nn.Module, ds: MMDataset, device) -> np.ndarray:
    net.eval()
    out = [net(_to(b, device)).cpu() for b in DataLoader(ds, batch_size=256)]
    return torch.cat(out).numpy()


class NetPredictor:
    def __init__(self, net, device):
        self.net, self.device = net, device

    def risk(self, ds: MMDataset) -> np.ndarray:
        return predict_risk(self.net, ds, self.device)


class ImputedPredictor:
    """Imputation baseline: every dataset is imputed (train statistics) before it reaches the network."""

    def __init__(self, net, imputer: Imputer, device):
        self.net, self.imp, self.device = net, imputer, device

    def risk(self, ds: MMDataset) -> np.ndarray:
        return predict_risk(self.net, self.imp(ds), self.device)


class LateEnsemble:
    """Decision-level fusion: average of per-modality scores over the modalities present for each patient.
    aggregate="rank" (default, as in the paper: "rank-based score aggregation"): each score is replaced by its
    empirical percentile among the TRAIN scores of that modality. aggregate="z": z-score on TRAIN (runs s1-s6).
    The exact rank formula is not given in the paper; the train-percentile is our reading."""

    def __init__(self, nets: dict[str, torch.nn.Module], train_ds: MMDataset, device, aggregate: str = "rank"):
        if aggregate not in ("rank", "z"):
            raise ValueError(aggregate)
        self.nets, self.device, self.stats, self.aggregate = nets, device, {}, aggregate
        for m, net in nets.items():
            r = predict_risk(net, train_ds, device)
            self.stats[m] = np.sort(r) if aggregate == "rank" else (r.mean(), r.std() + 1e-8)

    def _norm(self, m: str, r: np.ndarray) -> np.ndarray:
        if self.aggregate == "rank":
            ref = self.stats[m]
            return np.searchsorted(ref, r, side="right") / max(len(ref), 1)
        mu, sd = self.stats[m]
        return (r - mu) / sd

    def risk(self, ds: MMDataset) -> np.ndarray:
        num, den = np.zeros(len(ds)), np.zeros(len(ds))
        for m, net in self.nets.items():
            avail = ds.available(m).astype(float)
            num += avail * self._norm(m, predict_risk(net, ds, self.device))
            den += avail
        return num / np.maximum(den, 1.0)


class M3NetPredictor:
    """Inference rule of M3Net: a patient with ALL modalities is scored by the combined path; a patient with only some
    is scored by the available path(s) alone (mean of their risks). Every score is z-scored with TRAIN statistics so
    the two kinds of patients live on the same scale (needed for a pooled C-index)."""

    def __init__(self, net: M3Net2Net, train_ds: MMDataset, device):
        self.net, self.device = net, device
        self.mods = list(net.encoders)
        comb, paths, avail = self._all(train_ds)
        full = np.all([avail[m] for m in self.mods], axis=0)
        self.c_stat = (comb[full].mean(), comb[full].std() + 1e-8) if full.sum() > 1 else (0.0, 1.0)
        self.p_stat = {m: ((paths[m][avail[m]].mean(), paths[m][avail[m]].std() + 1e-8) if avail[m].sum() > 1 else (0.0, 1.0))
                       for m in self.mods}

    @torch.no_grad()
    def _all(self, ds: MMDataset):
        self.net.eval()
        comb, paths, avail = [], {m: [] for m in self.mods}, {m: [] for m in self.mods}
        for b in DataLoader(ds, batch_size=256):
            r, p, a = self.net.parts(_to(b, self.device))
            comb.append(r.cpu())
            for m in self.mods:
                paths[m].append(p[m].cpu())
                avail[m].append(a[m].cpu())
        return (torch.cat(comb).numpy(), {m: torch.cat(v).numpy() for m, v in paths.items()},
                {m: torch.cat(v).numpy() for m, v in avail.items()})

    def risk(self, ds: MMDataset) -> np.ndarray:
        comb, paths, avail = self._all(ds)
        full = np.all([avail[m] for m in self.mods], axis=0)
        out = np.zeros(len(ds))
        num, den = np.zeros(len(ds)), np.zeros(len(ds))
        for m in self.mods:
            mu, sd = self.p_stat[m]
            num += avail[m] * (paths[m] - mu) / sd
            den += avail[m]
        out = num / np.maximum(den, 1.0)
        out[full] = (comb[full] - self.c_stat[0]) / self.c_stat[1]
        return out


# ------------------------------------------------------------------- training
def fit(net, train_ds, val_ds, tcfg: dict, device, mods: list[str] | None = None) -> torch.nn.Module:
    """Adam + early stopping on validation Cox loss. Hyper-parameters are NOT in the paper.

    If `tcfg['modality_dropout']` > 0 and `mods` is given, whole modalities are hidden at random in every
    training batch (see missing.random_modality_dropout). Early stopping then uses the mean of the clean
    validation loss and the loss on one fixed randomly-masked copy of the validation set, so the chosen
    epoch is good with AND without missing modalities."""
    net.to(device)
    p_drop = tcfg.get("modality_dropout", 0.0) if mods else 0.0
    has_drop = bool(p_drop) if not isinstance(p_drop, dict) else any(v > 0 for v in p_drop.values())
    gen = torch.Generator().manual_seed(int(tcfg.get("seed", 0)))
    aux_w = float(tcfg.get("aux_weight", 0.0))
    use_aux = aux_w > 0 and hasattr(net, "forward_aux") and not getattr(net, "freeze_encoders", False)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    loader = DataLoader(train_ds, batch_size=tcfg["batch_size"], shuffle=True)
    val = _to(next(iter(DataLoader(val_ds, batch_size=len(val_ds)))), device)
    val_drop = None
    if has_drop:
        val_drop = _to(random_modality_dropout(next(iter(DataLoader(val_ds, batch_size=len(val_ds)))),
                                               mods, p_drop, torch.Generator().manual_seed(12345)), device)
    best, best_state, bad = float("inf"), copy.deepcopy(net.state_dict()), 0
    for _ in range(tcfg["max_epochs"]):
        net.train()
        for b in loader:
            if has_drop:
                b = random_modality_dropout(b, mods, p_drop, gen)
            b = _to(b, device)
            if hasattr(net, "loss"):  # M3Net2: its own loss (combined on complete patients + one per path)
                loss = net.loss(b)
            elif use_aux:  # fused Cox loss + a Cox loss on each modality's own head (only patients that have it)
                risk, aux = net.forward_aux(b)
                loss = cox_ph_loss(risk, b["time"], b["event"])
                for m, rm in aux.items():
                    a = batch_available(b, m)
                    if int(a.sum()) > 1:
                        loss = loss + aux_w * cox_ph_loss(rm[a], b["time"][a], b["event"][a]) / len(aux)
            else:
                loss = cox_ph_loss(net(b), b["time"], b["event"])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vloss = net.loss(val).item() if hasattr(net, "loss") else cox_ph_loss(net(val), val["time"], val["event"]).item()
            if val_drop is not None:
                vloss = 0.5 * (vloss + cox_ph_loss(net(val_drop), val_drop["time"], val_drop["event"]).item())
        if vloss < best - 1e-4:
            best, best_state, bad = vloss, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= tcfg["patience"]:
                break
    net.load_state_dict(best_state)
    return net


def only_available(ds: MMDataset, modality: str) -> MMDataset:
    return ds.subset(np.flatnonzero(ds.available(modality)))


def train_mode(mode: str, cfg: dict, tr, va, info, device):
    """Train one fold; returns an object with .risk(ds)."""
    mods = cfg.get("modalities") or ["clinical", *cfg["data"]["vectors"].keys()]
    tcfg = {**cfg["train"], "seed": cfg["train"].get("seed", 0)}

    def unimodal(m):
        net = build_unimodal(m, cfg, info)
        t, v = (tr, va) if m == "clinical" else (only_available(tr, m), only_available(va, m))
        return fit(net, t, v, tcfg, device)

    if mode.split("@")[0] in ("ridge", "rsf", "gbs"):   # classical ML baselines (classic.py); '@ct+pet' = oracle on those modalities
        from .classic import FlatPredictor, parse_mode
        kind, sub = parse_mode(mode)
        return FlatPredictor(kind, tr, sub or mods, tcfg["seed"])
    if mode.startswith("unimodal:"):
        return NetPredictor(unimodal(mode.split(":", 1)[1]), device)
    if mode == "joint":  # our variant (was "intermediate" in s1-s6): encoders trained together with the fusion head
        enc = {m: build_unimodal(m, cfg, info) for m in mods}
        net = MultimodalNet(enc, cfg["model"]["fusion_odst"], freeze_encoders=False)
        return NetPredictor(fit(net, tr, va, tcfg, device, mods), device)
    if mode == "intermediate":  # paper's ConcatODST: pretrained + frozen unimodal encoders, FC(1/3) -> ODST -> FC head
        enc = {m: unimodal(m) for m in mods}
        net = MultimodalNet(enc, cfg["model"]["fusion_odst"], freeze_encoders=True, head="fc_odst")
        return NetPredictor(fit(net, tr, va, tcfg, device, mods), device)
    if mode == "early":  # paper's early fusion: one NAIM+ODST over the tokens of all modalities
        net = build_early(mods, cfg, info)
        return NetPredictor(fit(net, tr, va, tcfg, device, mods), device)
    if mode == "m3net2":  # Gao et al. 2020 fusion design, no modality dropout (it learns from natural missingness only)
        enc = {m: build_unimodal(m, cfg, info) for m in mods}
        net = M3Net2Net(enc, dim=int(tcfg.get("m3net_dim", 5)), dropout=cfg["model"]["dropout"])
        return M3NetPredictor(fit(net, tr, va, tcfg, device), tr, device)
    if mode == "imputed":  # imputation baseline: same network, nothing is ever 'missing' for it
        imp = Imputer(tr)
        enc = {m: build_unimodal(m, cfg, info) for m in mods}
        net = MultimodalNet(enc, cfg["model"]["fusion_odst"], freeze_encoders=False)
        return ImputedPredictor(fit(net, imp(tr), imp(va), tcfg, device), imp, device)
    if mode == "frozen_odst":  # frozen encoders, concat -> ODST -> FC (was "early" in s1-s6)
        enc = {m: unimodal(m) for m in mods}
        net = MultimodalNet(enc, cfg["model"]["fusion_odst"], freeze_encoders=True)
        return NetPredictor(fit(net, tr, va, tcfg, device, mods), device)
    if mode in ("late", "late_z"):
        return LateEnsemble({m: unimodal(m) for m in mods}, tr, device, aggregate="z" if mode == "late_z" else "rank")
    raise ValueError(f"unknown mode {mode}")


# ------------------------------------------------------------------ orchestration
def run(cfg: dict, mode: str, out_dir: str | Path, masking: bool = False,
        device: str = "cpu", root: str | Path = ".", repeats: int = 1, subsets: bool = False) -> dict:
    """`repeats` > 1 = repeated stratified K-fold (repeat r uses seed + 1000*r; repeat 0 uses the fixed
    folds file so old results stay reproducible). `subsets` = also score every 'only these modalities'
    scenario (masking_analysis.subset_scenarios)."""
    from .masking_analysis import masking_curve, subset_scenarios  # local import: optional feature

    cfg = resolve_vector_dims(cfg, root)  # dim / n_tokens of CT, PET, AIM-text read from the .npz
    rec = load_records(cfg["data"], root)
    mods = cfg.get("modalities") or ["clinical", *cfg["data"]["vectors"].keys()]
    base_path = Path(root) / cfg["run"]["folds_file"]
    all_folds = []
    for rep in range(repeats):
        path = base_path if rep == 0 else base_path.with_name(f"{base_path.stem}_r{rep}{base_path.suffix}")
        fl = make_folds(rec.event, cfg["train"]["n_folds"], cfg["train"]["seed"] + 1000 * rep, path)
        all_folds += [(rep, f, a, b) for f, (a, b) in enumerate(fl)]
    per_fold, curves, subset_res = [], [], []
    for rep, f, tr_idx, te_idx in all_folds:
        torch.manual_seed(cfg["train"]["seed"] + f + 100 * rep)
        np.random.seed(cfg["train"]["seed"] + f + 100 * rep)
        tr, va, te, info = build_fold(rec, tr_idx, te_idx, cfg)
        pred = train_mode(mode, cfg, tr, va, info, device)
        if mode.startswith("unimodal:"):  # paper: unimodal evaluated on patients that HAVE the modality
            m = mode.split(":", 1)[1]
            te_eval = te if m == "clinical" else only_available(te, m)
        else:
            te_eval = te
        m_ = evaluate(tr.t["time"].numpy(), tr.t["event"].numpy(), te_eval.t["time"].numpy(),
                      te_eval.t["event"].numpy(), pred.risk(te_eval))
        m_.update(rep=rep, fold=f, n_train=len(tr_idx), n_test=len(te_idx))
        per_fold.append(m_)
        tag = f"rep {rep} fold {f}" if repeats > 1 else f"fold {f}"
        print(f"{tag}: " + "  ".join(f"{k}={v:.4f}" for k, v in m_.items() if k in ("c_index", "uno_c", "td_auc")),
              flush=True)
        if masking and not mode.startswith("unimodal:"):
            curves.append({m: masking_curve(pred, tr, te, m, cfg["eval"]["masking_fractions"], seed=f + 100 * rep)
                           for m in mods})
        if subsets and not mode.startswith("unimodal:"):
            subset_res.append(subset_scenarios(pred, tr, te, mods, cfg.get("eval", {}).get("subset_modalities")))
    summary = {k: dict(zip(("mean", "sem"), mean_sem([r[k] for r in per_fold])))
               for k in ("c_index", "uno_c", "td_auc")}
    result = {"mode": mode, "repeats": repeats, "folds": per_fold, "summary": summary,
              "masking": curves, "subsets": subset_res}
    out = Path(root) / out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2))
    print("SUMMARY " + mode + ": " + "  ".join(
        f"{k}={v['mean']*100:.2f}±{v['sem']*100:.2f}" for k, v in summary.items()))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--mode", default="intermediate")
    ap.add_argument("--out", default=None)
    ap.add_argument("--masking", action="store_true", help="modality-masking analysis (paper Fig. 4)")
    ap.add_argument("--modality-dropout", type=float, default=None,
                    help="override train.modality_dropout (probability of hiding each modality per patient)")
    ap.add_argument("--aux-weight", type=float, default=None,
                    help="override train.aux_weight (weight of the per-modality auxiliary Cox losses)")
    ap.add_argument("--repeats", type=int, default=1, help="repeated K-fold (more repeats = more reliable comparison)")
    ap.add_argument("--subsets", action="store_true", help="score every 'only these modalities present' scenario")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.modality_dropout is not None:
        cfg["train"]["modality_dropout"] = a.modality_dropout
    if a.aux_weight is not None:
        cfg["train"]["aux_weight"] = a.aux_weight
    run(cfg, a.mode, a.out or f"runs/{a.mode.replace(':', '_')}", a.masking, a.device,
        repeats=a.repeats, subsets=a.subsets)


if __name__ == "__main__":
    main()