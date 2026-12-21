"""Oblivious Differentiable Sparsemax Trees (ODST), after NODE (Popov et al. 2020).

Simplifications vs. the original NODE code (the paper does not give its ODST
configuration, so these are our choices): sigmoid instead of entmoid for the
soft split, random (not data-aware) initialisation of thresholds.
"""
from __future__ import annotations

from itertools import product

import torch
import torch.nn as nn


def sparsemax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    dim = dim % logits.dim()
    z = logits - logits.max(dim, keepdim=True).values
    zs, _ = torch.sort(z, dim=dim, descending=True)
    shape = [1] * z.dim()
    shape[dim] = -1
    k = torch.arange(1, z.size(dim) + 1, device=z.device, dtype=z.dtype).view(shape)
    cssv = zs.cumsum(dim)
    support = (1 + k * zs) > cssv
    k_z = support.sum(dim, keepdim=True)
    tau = (cssv.gather(dim, k_z - 1) - 1) / k_z.to(z.dtype)
    return torch.clamp(z - tau, min=0.0)


class ODST(nn.Module):
    """`num_trees` oblivious trees of `depth`; output dim = num_trees * tree_dim."""

    def __init__(self, in_features: int, num_trees: int = 64, depth: int = 4, tree_dim: int = 1):
        super().__init__()
        self.in_features, self.T, self.D, self.tree_dim = in_features, num_trees, depth, tree_dim
        self.out_dim = num_trees * tree_dim
        self.feature_logits = nn.Parameter(torch.randn(in_features, num_trees, depth) * 0.1)
        self.thresholds = nn.Parameter(torch.randn(num_trees, depth) * 0.5)
        self.log_temp = nn.Parameter(torch.zeros(num_trees, depth))
        self.response = nn.Parameter(torch.randn(num_trees, tree_dim, 2 ** depth) * 0.1)
        codes = torch.tensor(list(product([0.0, 1.0], repeat=depth)))  # [2^D, D]
        self.register_buffer("codes", torch.stack([codes, 1 - codes], -1))  # [2^D, D, 2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sel = sparsemax(self.feature_logits, dim=0)  # each (tree, level) picks few features
        vals = torch.einsum("bf,ftd->btd", x, sel)  # [B,T,D]
        logit = (vals - self.thresholds) * torch.exp(-self.log_temp)
        bins = torch.sigmoid(torch.stack([-logit, logit], -1))  # [B,T,D,2]
        match = torch.einsum("btds,cds->btdc", bins, self.codes)  # [B,T,D,2^D]
        leaf_w = match.prod(dim=-2)  # [B,T,2^D]
        out = torch.einsum("btc,tec->bte", leaf_w, self.response)  # [B,T,tree_dim]
        return out.flatten(1)
