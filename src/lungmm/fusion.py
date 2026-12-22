"""Unimodal NAIM+ODST encoders and the fusion variants of Ruffini et al. 2026.

Fusion definitions, following the PUBLISHED paper (npj Digit. Med. 9:776, Results + Methods) and its public code:
  * each modality: NAIM encoder -> ODST -> latent vector h_i (+ FC head = unimodal risk)
  * EARLY fusion: the tokens of ALL modalities go into ONE NAIM encoder -> ODST -> FC, trained end-to-end
    (paper: "concatenates the embeddings of all available modalities and feeds the joint vector into NAIM+ODST").
    Here: `JointTokenizer` (one token set per modality, missing tokens masked) + `build_early`.
  * INTERMEDIATE fusion "ConcatODST" (paper's best): the unimodal encoders are PRETRAINED ON THE SAME FOLD, their FC
    heads removed and they are FROZEN; h_i are concatenated -> FC down to 1/3 of the input -> ODST -> FC -> risk
    (`MultimodalNet(..., freeze_encoders=True, head="fc_odst")`).
  * LATE fusion "NAIM+ODST^n": n independent unimodal models, scores combined at decision level (rank-based in the paper).
Our own extra variant (NOT in the paper): JOINT = ConcatODST with encoders trained together with the fusion head
(`MultimodalNet(..., freeze_encoders=False)`, head "odst"). It was called "intermediate" in earlier runs (s1-s6).
Not stated in the paper (our assumptions): no activation between the 1/3 FC layer and the ODST.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .losses import cox_ph_loss
from .missing import batch_available
from .naim import NaimEncoder, TabularTokenizer, VectorTokenizer
from .odst import ODST


class UnimodalNet(nn.Module):
    def __init__(self, modality: str, tokenizer: nn.Module, mcfg: dict):
        super().__init__()
        self.modality = modality
        self.naim = NaimEncoder(tokenizer, mcfg["d_model"], mcfg["heads"], mcfg["layers"], mcfg["dropout"])
        o = mcfg["odst"]
        self.odst = ODST(self.naim.out_dim, o["num_trees"], o["depth"], o["tree_dim"])
        self.latent_dim = self.odst.out_dim
        self.head = nn.Linear(self.latent_dim, 1)

    def encode(self, batch):
        return self.odst(self.naim(batch))

    def forward(self, batch):
        return self.head(self.encode(batch)).squeeze(-1)


class MultimodalNet(nn.Module):
    """ConcatODST. `freeze_encoders=True` gives the early-fusion variant."""

    def __init__(self, encoders: dict[str, UnimodalNet], fusion_odst_cfg: dict, freeze_encoders=False, head="odst"):
        """head="odst": concat -> ODST -> FC (earlier runs).  head="fc_odst" (paper): concat -> FC(in/3) -> ODST -> FC."""
        super().__init__()
        if head not in ("odst", "fc_odst"):
            raise ValueError(f"unknown fusion head {head}")
        self.encoders = nn.ModuleDict(encoders)
        self.freeze_encoders = freeze_encoders
        if freeze_encoders:
            for p in self.encoders.parameters():
                p.requires_grad_(False)
        latent = sum(e.latent_dim for e in encoders.values())
        if head == "fc_odst":
            down = max(1, latent // 3)
            self.down = nn.Linear(latent, down)
            latent = down
        else:
            self.down = nn.Identity()
        self.fusion = ODST(latent, fusion_odst_cfg["num_trees"], fusion_odst_cfg["depth"],
                           fusion_odst_cfg["tree_dim"])
        self.head = nn.Linear(self.fusion.out_dim, 1)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoders:
            self.encoders.eval()  # no dropout in frozen encoders
        return self

    def forward(self, batch):
        h = torch.cat([enc.encode(batch) for enc in self.encoders.values()], dim=1)
        return self.head(self.fusion(self.down(h))).squeeze(-1)

    def forward_aux(self, batch):
        """(fused risk, {modality: risk from that modality's OWN head}). Used for the auxiliary
        per-modality Cox loss (deep supervision) that forces every encoder to be predictive on its own,
        which counters 'modality dominance' (the model relying on clinical only)."""
        latents = {m: enc.encode(batch) for m, enc in self.encoders.items()}
        risk = self.head(self.fusion(self.down(torch.cat(list(latents.values()), dim=1)))).squeeze(-1)
        return risk, {m: self.encoders[m].head(z).squeeze(-1) for m, z in latents.items()}


class M3Net2Net(nn.Module):
    """M3Net2 (Gao et al. 2020, arXiv 2010.09524) adapted to survival and to >2 modalities.

    Paper design: one path per modality, each ending in a `Dim`-dimensional feature vector; a side head on that
    feature gives the path's own risk; a COMBINED path (concat of the feature vectors -> 2 dense layers) gives the
    final risk. Three losses (image path, biomarker path, combined path) are summed; a patient that lacks a
    modality only trains the paths he/she has, the combined path only learns from patients that have ALL of them.
    Differences from the paper (so the comparison isolates the FUSION DESIGN, not the encoders):
      * the per-modality encoder is our NAIM+ODST (not a nodule-detector CNN / dense net),
      * loss = Cox partial likelihood (survival), not cross-entropy,
      * the paper had 2 modalities; here a missing modality's feature vector is zero-filled in the combined path
        (never used for training the combined path, which only sees complete patients, but needed so the net runs).
    Prediction for incomplete patients is done by M3NetPredictor (train.py): average of the available path risks.
    """

    combined_needs_all = True

    def __init__(self, encoders: dict[str, UnimodalNet], dim: int = 5, hidden: int = 16, dropout: float = 0.1):
        super().__init__()
        self.encoders = nn.ModuleDict(encoders)
        self.dim = dim
        self.proj = nn.ModuleDict({m: nn.Sequential(nn.Linear(e.latent_dim, dim), nn.ReLU())
                                   for m, e in encoders.items()})
        self.path_head = nn.ModuleDict({m: nn.Linear(dim, 1) for m in encoders})
        self.comb = nn.Sequential(nn.Linear(dim * len(encoders), hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, 1))

    def parts(self, batch):
        """(combined risk [B], {modality: path risk [B]}, {modality: available [B] bool})."""
        avail = {m: batch_available(batch, m) for m in self.encoders}
        z = {m: self.proj[m](enc.encode(batch)) * avail[m][:, None].float() for m, enc in self.encoders.items()}
        risk = self.comb(torch.cat(list(z.values()), dim=1)).squeeze(-1)
        return risk, {m: self.path_head[m](z[m]).squeeze(-1) for m in z}, avail

    def forward(self, batch):
        return self.parts(batch)[0]

    def loss(self, batch):
        """Both-loss (complete patients only) + one loss per path (patients that have that modality), all weight 1."""
        risk, paths, avail = self.parts(batch)
        t, e = batch["time"], batch["event"]
        full = torch.stack(list(avail.values()), 1).all(1)
        loss = cox_ph_loss(risk[full], t[full], e[full]) if int(full.sum()) > 1 else risk.sum() * 0.0
        for m, rm in paths.items():
            a = avail[m]
            if int(a.sum()) > 1:
                loss = loss + cox_ph_loss(rm[a], t[a], e[a])
        return loss


def build_tokenizer(modality: str, cfg: dict, info: dict) -> nn.Module:
    d = cfg["model"]["d_model"]
    if modality == "clinical":
        return TabularTokenizer(info["n_num"], info["cat_cards"], d)
    v = cfg["data"]["vectors"][modality]
    return VectorTokenizer(modality, v["dim"], v["n_tokens"], d)


def build_unimodal(modality: str, cfg: dict, info: dict) -> UnimodalNet:
    return UnimodalNet(modality, build_tokenizer(modality, cfg, info), cfg["model"])


class JointTokenizer(nn.Module):
    """EARLY fusion: the tokens of every modality side by side in ONE sequence (and one missing mask), so a single
    NAIM encoder attends across modalities. A missing modality = all of its tokens masked (never imputed)."""

    def __init__(self, tokenizers: dict[str, nn.Module]):
        super().__init__()
        self.tokenizers = nn.ModuleDict(tokenizers)

    def forward(self, batch):
        parts = [t(batch) for t in self.tokenizers.values()]
        return torch.cat([p[0] for p in parts], 1), torch.cat([p[1] for p in parts], 1)


def build_early(mods: list[str], cfg: dict, info: dict) -> UnimodalNet:
    """Paper's early fusion: one NAIM+ODST on the joint token sequence, trained end-to-end."""
    tok = JointTokenizer({m: build_tokenizer(m, cfg, info) for m in mods})
    return UnimodalNet("early", tok, cfg["model"])