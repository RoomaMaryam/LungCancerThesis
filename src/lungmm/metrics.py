"""Survival metrics: Harrell C-index (own implementation), Uno C-index and
time-dependent AUC (scikit-survival, optional).

NOT STATED IN THE PAPER: the td-AUC time points and Uno truncation time. We use
the 25/50/75th percentiles of the test follow-up times and the 95th percentile of
train times; adjust once you know the authors' choice.
"""
from __future__ import annotations

import numpy as np


def harrell_c(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    time, event, risk = map(np.asarray, (time, event, risk))
    comparable = (time[:, None] < time[None, :]) & (event[:, None] == 1)  # i fails before j
    if not comparable.any():
        return float("nan")
    conc = (risk[:, None] > risk[None, :]) & comparable
    tied = (risk[:, None] == risk[None, :]) & comparable
    return float((conc.sum() + 0.5 * tied.sum()) / comparable.sum())


def evaluate(train_time, train_event, time, event, risk) -> dict[str, float]:
    out = {"c_index": harrell_c(time, event, risk), "uno_c": float("nan"), "td_auc": float("nan")}
    try:
        from sksurv.metrics import concordance_index_ipcw, cumulative_dynamic_auc
        from sksurv.util import Surv

        time, event = np.asarray(time, float), np.asarray(event)
        y_tr = Surv.from_arrays(np.asarray(train_event).astype(bool), np.asarray(train_time))
        # scikit-survival needs every test time inside the train follow-up range:
        # administratively censor test follow-up at 99.9 % of the largest train time.
        cut = 0.999 * float(np.max(train_time))
        y_te = Surv.from_arrays((event.astype(bool) & (time <= cut)), np.minimum(time, cut))
        tau = np.quantile(train_time, 0.95)
        out["uno_c"] = float(concordance_index_ipcw(y_tr, y_te, risk, tau=tau)[0])
        times = np.quantile(y_te["time"], [0.25, 0.5, 0.75])
        out["td_auc"] = float(cumulative_dynamic_auc(y_tr, y_te, risk, times)[1])
    except Exception as ex:  # sksurv missing, or an unlucky split (e.g. no events in a time window)
        import warnings

        warnings.warn(f"Uno C / td-AUC not computed: {type(ex).__name__}: {ex}")
    return out


def mean_sem(values: list[float]) -> tuple[float, float]:
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if len(v) == 0:
        return float("nan"), float("nan")
    sem = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
    return float(v.mean()), float(sem)
