"""Cox partial likelihood.

NOT STATED IN THE PAPER: Ruffini et al. only say the model outputs a continuous
hazard estimate. We use the standard Cox negative partial log-likelihood
(ties handled by sort order, i.e. a Breslow-style approximation). Swap this out
if the authors' loss turns out to be different (e.g. discrete-time).
"""
from __future__ import annotations

import torch


def cox_ph_loss(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """risk: [B] log-hazard (higher = worse). Returns mean negative log-lik per event."""
    n_events = event.sum()
    if n_events == 0:
        return risk.sum() * 0.0  # keeps the graph alive, zero gradient
    order = torch.argsort(time, descending=True)
    r, e = risk[order], event[order]
    log_risk_set = torch.logcumsumexp(r, dim=0)  # sum over patients with time >= t_i
    return -((r - log_risk_set) * e).sum() / n_events
