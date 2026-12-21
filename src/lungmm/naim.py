"""NAIM-style encoder: transformer with double-sided missing-value masking.

Idea (Ruffini et al. 2026, Sec. 5.1.2, following "Not Another Imputation Method"):
a missing token neither *casts* attention nor *receives* attention, and missing
features contribute only their bias to the embedding. No imputation is needed.

NOT STATED IN THE PAPER (our assumptions, all configurable): embedding size,
number of heads/layers, and how the 2048-d CT / 768-d WSI vectors are split
into tokens (here: equal chunks -> one linear projection per chunk).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

NEG = -1e9  # finite "minus infinity": avoids NaN for rows where every key is masked


class TabularTokenizer(nn.Module):
    """One token per clinical feature. Missing features contribute only their bias."""

    def __init__(self, n_num: int, cat_cards: list[int], d_model: int):
        super().__init__()
        self.n_num, self.n_cat = n_num, len(cat_cards)
        self.v_present = nn.Parameter(torch.randn(n_num, d_model) * 0.02)  # trainable
        self.bias_num = nn.Parameter(torch.zeros(n_num, d_model))
        # index 0 = missing/unseen -> frozen zero padding vector (padding_idx)
        self.cat_emb = nn.ModuleList(
            [nn.Embedding(card + 1, d_model, padding_idx=0) for card in cat_cards]
        )
        self.bias_cat = nn.Parameter(torch.zeros(max(self.n_cat, 1), d_model))

    def forward(self, batch: dict[str, torch.Tensor]):
        parts, miss = [], []
        if self.n_num:
            x = batch["num"] * (~batch["num_missing"]).float()  # missing -> 0
            parts.append(x.unsqueeze(-1) * self.v_present + self.bias_num)
            miss.append(batch["num_missing"])
        if self.n_cat:
            cols = [emb(batch["cat"][:, j]) for j, emb in enumerate(self.cat_emb)]
            parts.append(torch.stack(cols, 1) + self.bias_cat[: self.n_cat])
            miss.append(batch["cat_missing"])
        return torch.cat(parts, 1), torch.cat(miss, 1)


class VectorTokenizer(nn.Module):
    """Split a frozen foundation-model vector (CT or WSI) into n_tokens chunks."""

    def __init__(self, key: str, in_dim: int, n_tokens: int, d_model: int):
        super().__init__()
        if in_dim % n_tokens:
            raise ValueError(f"{key}: dim {in_dim} not divisible by n_tokens {n_tokens}")
        self.key, self.n_tokens, self.chunk = key, n_tokens, in_dim // n_tokens
        self.per_feature = self.chunk == 1   # n_tokens == dim: ONE token per feature (like the clinical tokenizer)
        if self.per_feature:
            self.w = nn.Parameter(torch.randn(n_tokens, d_model) * 0.02)  # own weight per feature
            self.b = nn.Parameter(torch.zeros(n_tokens, d_model))
        else:
            self.proj = nn.Linear(self.chunk, d_model)
        self.pos = nn.Parameter(torch.randn(n_tokens, d_model) * 0.02)

    def forward(self, batch: dict[str, torch.Tensor]):
        x = batch[self.key]
        if self.per_feature:
            tokens = x.unsqueeze(-1) * self.w + self.b + self.pos
        else:
            tokens = self.proj(x.view(x.size(0), self.n_tokens, self.chunk)) + self.pos
        missing = batch[f"{self.key}_missing"].unsqueeze(1).expand(-1, self.n_tokens)
        return tokens, missing


class MaskedSelfAttention(nn.Module):
    def __init__(self, d_model: int, heads: int, dropout: float):
        super().__init__()
        assert d_model % heads == 0
        self.h, self.dh = heads, d_model // heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
        B, K, D = x.shape
        q, k, v = self.qkv(x).view(B, K, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.dh)  # [B,h,K,K]
        # double-sided mask: pair (i, j) is blocked if EITHER token is missing
        pair = (missing[:, None, :, None] | missing[:, None, None, :])
        scores = scores.masked_fill(pair, NEG)
        attn = torch.softmax(scores, -1).masked_fill(pair, 0.0)  # mask again after softmax
        out = self.drop(attn) @ v  # [B,h,K,dh]
        return self.out(out.transpose(1, 2).reshape(B, K, D))


class NaimBlock(nn.Module):
    def __init__(self, d_model: int, heads: int, dropout: float):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = MaskedSelfAttention(d_model, heads, dropout)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, missing):
        x = x + self.drop(self.attn(self.n1(x), missing))
        x = x + self.drop(self.ff(self.n2(x)))
        return x.masked_fill(missing.unsqueeze(-1), 0.0)  # missing tokens stay empty


class NaimEncoder(nn.Module):
    """tokenizer -> masked transformer blocks -> mean over *present* tokens."""

    def __init__(self, tokenizer: nn.Module, d_model=64, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.tokenizer = tokenizer
        self.blocks = nn.ModuleList([NaimBlock(d_model, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d_model)
        # used when a whole modality is absent (no token present)
        self.missing_embedding = nn.Parameter(torch.zeros(d_model))
        self.out_dim = d_model

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        x, missing = self.tokenizer(batch)
        x = x.masked_fill(missing.unsqueeze(-1), 0.0)
        for blk in self.blocks:
            x = blk(x, missing)
        present = (~missing).float().unsqueeze(-1)  # [B,K,1]
        n = present.sum(1)  # [B,1]
        pooled = self.norm((x * present).sum(1) / n.clamp(min=1.0))
        return torch.where(n > 0, pooled, self.missing_embedding.expand_as(pooled))
