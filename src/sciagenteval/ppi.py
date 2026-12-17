# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). Rights and attribution: see NOTICE.md.
"""Prediction-powered inference (PPI) for judge-scored metrics.

Setting: a large set of N outputs scored only by an automatic judge f, and a
small set of n outputs scored by both the judge and humans (y). The naive
judge mean is biased whenever the judge is; the classical mean of y ignores
the N judge scores. PPI (Angelopoulos et al., 2023, Science) debiases the
judge mean with the human-labelled residual; PPI++ (Angelopoulos, Duchi &
Zrnic, 2023) adds a power-tuning weight lambda so it is never much worse than
the classical estimate. Intervals are CLT-based and require i.i.d. sampling of
the labelled subset from the same population as the unlabelled set.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _ci(est: float, se: float, alpha: float) -> list[float]:
    z = norm.ppf(1 - alpha / 2)
    return [float(est - z * se), float(est + z * se)]


def classical(y: np.ndarray, alpha: float = 0.05) -> dict:
    y = np.asarray(y, float)
    se = y.std(ddof=1) / np.sqrt(len(y))
    return {"estimate": float(y.mean()), "ci": _ci(y.mean(), se, alpha), "se": float(se)}


def naive_judge(f_unlab: np.ndarray, alpha: float = 0.05) -> dict:
    f = np.asarray(f_unlab, float)
    se = f.std(ddof=1) / np.sqrt(len(f))
    return {"estimate": float(f.mean()), "ci": _ci(f.mean(), se, alpha), "se": float(se)}


def ppi_mean(y_lab: np.ndarray, f_lab: np.ndarray, f_unlab: np.ndarray, alpha: float = 0.05,
             lam: float | str = 1.0) -> dict:
    """PPI / PPI++ mean. lam=1.0 gives vanilla PPI; lam='auto' gives the
    variance-minimising PPI++ weight (clipped to [0, 1])."""
    y, fl, fu = (np.asarray(a, float) for a in (y_lab, f_lab, f_unlab))
    n, N = len(y), len(fu)
    if lam == "auto":
        var_f = np.var(np.concatenate([fl, fu]), ddof=1)
        cov = np.cov(y, fl, ddof=1)[0, 1]
        lam = 0.0 if var_f == 0 else float(np.clip(cov / ((1 + n / N) * var_f), 0, 1))
    est = lam * fu.mean() + (y - lam * fl).mean()
    se = np.sqrt(lam ** 2 * fu.var(ddof=1) / N + (y - lam * fl).var(ddof=1) / n)
    return {"estimate": float(est), "ci": _ci(est, se, alpha), "se": float(se), "lambda": float(lam)}


def simulate(true_rate: float, sens: float, spec: float, n: int, N: int, reps: int = 2000,
             alpha: float = 0.05, seed: int = 20261217) -> dict:
    """Coverage and width of classical, naive-judge, PPI and PPI++ intervals
    for a binary quality rate (e.g. 'claim is supported') when the judge has
    the given sensitivity/specificity against human labels."""
    rng = np.random.default_rng(seed)
    res = {k: {"cover": [], "width": [], "est": []} for k in ("classical", "naive_judge", "ppi", "ppi_pp")}
    for _ in range(reps):
        y_all = rng.random(n + N) < true_rate
        flip = rng.random(n + N)
        f_all = np.where(y_all, flip < sens, flip >= spec).astype(float)
        y_all = y_all.astype(float)
        yl, fl, fu = y_all[:n], f_all[:n], f_all[n:]
        outs = {"classical": classical(yl, alpha), "naive_judge": naive_judge(fu, alpha),
                "ppi": ppi_mean(yl, fl, fu, alpha, 1.0), "ppi_pp": ppi_mean(yl, fl, fu, alpha, "auto")}
        for k, o in outs.items():
            lo, hi = o["ci"]
            res[k]["cover"].append(lo <= true_rate <= hi)
            res[k]["width"].append(hi - lo)
            res[k]["est"].append(o["estimate"])
    return {k: {"coverage": float(np.mean(v["cover"])), "mean_width": float(np.mean(v["width"])),
                "bias": float(np.mean(v["est"]) - true_rate)} for k, v in res.items()}
