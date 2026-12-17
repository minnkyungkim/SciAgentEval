# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). Rights and attribution: see NOTICE.md.
"""Release gate that accounts for evaluator error.

When correctness is scored by an imperfect judge, the observed accuracy
difference between two systems is attenuated: with judge sensitivity Se and
specificity Sp (estimated against human labels), E[observed delta] =
(Se + Sp - 1) * true delta. A gate that reads the judge's delta at face value
therefore under-reports regressions. This gate

1. corrects the paired difference with the Rogan-Gladen factor,
2. propagates uncertainty from BOTH the evaluation items and the small
   human-validation set by a joint paired bootstrap, and
3. returns a three-valued verdict: PASS / HOLD / INCONCLUSIVE, where
   INCONCLUSIVE means "the evaluator evidence is too weak to decide", not
   "the model is fine".

Assumption: judge error rates do not depend on which system produced the
output. This should itself be checked with per-system validation samples.
"""
from __future__ import annotations

import numpy as np


def sens_spec(y_h: np.ndarray, f_h: np.ndarray) -> tuple[float, float]:
    y_h, f_h = np.asarray(y_h, bool), np.asarray(f_h, bool)
    se = f_h[y_h].mean() if y_h.any() else np.nan
    sp = (~f_h[~y_h]).mean() if (~y_h).any() else np.nan
    return float(se), float(sp)


def corrected_delta(f_old: np.ndarray, f_new: np.ndarray, se: float, sp: float) -> float:
    j = se + sp - 1
    return float((np.mean(f_new) - np.mean(f_old)) / j) if j > 0 else float("nan")


def gate(f_old, f_new, y_h, f_h, margin: float = 0.03, min_youden: float = 0.3,
         nboot: int = 2000, seed: int = 20261217) -> dict:
    """f_old/f_new: judge-scored correctness (paired, same items).
    y_h/f_h: human and judge labels on the validation sample."""
    f_old, f_new = np.asarray(f_old, float), np.asarray(f_new, float)
    y_h, f_h = np.asarray(y_h, bool), np.asarray(f_h, bool)
    rng = np.random.default_rng(seed)
    se, sp = sens_spec(y_h, f_h)
    point = corrected_delta(f_old, f_new, se, sp)
    n, m = len(f_old), len(y_h)
    i = rng.integers(0, n, (nboot, n))
    k = rng.integers(0, m, (nboot, m))
    yk, fk = y_h[k], f_h[k]
    with np.errstate(invalid="ignore", divide="ignore"):
        s = (yk & fk).sum(1) / yk.sum(1)
        p = (~yk & ~fk).sum(1) / (~yk).sum(1)
        youdens = s + p - 1
        obs = f_new[i].mean(1) - f_old[i].mean(1)
        deltas = np.where(youdens > 0, obs / youdens, np.nan)
    finite = np.isfinite(deltas)
    lo, hi = (np.quantile(deltas[finite], [0.025, 0.975]) if finite.mean() > 0.95 else (np.nan, np.nan))
    youden_lo = float(np.nanquantile(youdens, 0.025))
    naive = float(f_new.mean() - f_old.mean())
    if youden_lo < min_youden or not np.isfinite(lo):
        verdict, reason = "INCONCLUSIVE", "judge validity lower bound below minimum"
    elif lo >= -margin:
        verdict, reason = "PASS", "corrected non-inferiority lower bound within margin"
    elif hi < -margin:
        verdict, reason = "HOLD", "corrected difference confidently below margin"
    else:
        verdict, reason = "INCONCLUSIVE", "corrected interval straddles the margin"
    return {"verdict": verdict, "reason": reason, "naive_delta": naive, "corrected_delta": point,
            "corrected_delta_95": [float(lo), float(hi)], "judge_sensitivity": se, "judge_specificity": sp,
            "youden_95_lower": youden_lo, "n_eval": n, "n_validation": m, "margin": margin}


def naive_gate(f_old, f_new, margin: float = 0.03, nboot: int = 2000, seed: int = 20261217) -> str:
    """Original-style gate on judge scores taken at face value."""
    f_old, f_new = np.asarray(f_old, float), np.asarray(f_new, float)
    rng = np.random.default_rng(seed)
    n = len(f_old)
    i = rng.integers(0, n, (nboot, n))
    lo = np.quantile(f_new[i].mean(1) - f_old[i].mean(1), 0.025)
    return "PASS" if lo >= -margin else "HOLD"
