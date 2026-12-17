# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). Rights and attribution: see NOTICE.md.
"""Sample-size planning for the next holdout.

Paired model comparison uses Connor's (1987) approximation for McNemar's
test, checked by exact-test simulation. Proportion estimates use the Wilson
interval half-width. All inputs (discordance rates, effect sizes) must be fixed
before the new holdout is scored.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import binomtest, norm

from .metrics import wilson


def mcnemar_n(discordance: float, delta: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Items needed to detect a paired accuracy difference `delta` when a
    fraction `discordance` (= p01 + p10) of items is answered correctly by
    exactly one system. Two-sided level `alpha`."""
    if not 0 < abs(delta) < discordance <= 1:
        raise ValueError("need 0 < |delta| < discordance <= 1")
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    n = (za * math.sqrt(discordance) + zb * math.sqrt(discordance - delta ** 2)) ** 2 / delta ** 2
    return math.ceil(n)


def mcnemar_power_sim(n: int, discordance: float, delta: float, alpha: float = 0.05,
                      reps: int = 4000, seed: int = 20261217) -> float:
    """Monte-Carlo power of the two-sided exact McNemar test at sample size n."""
    rng = np.random.default_rng(seed)
    p01 = (discordance + delta) / 2  # new right, old wrong
    p10 = (discordance - delta) / 2
    counts = rng.multinomial(n, [p01, p10, 1 - discordance], size=reps)
    cache: dict = {}
    hits = 0
    for b, c, _ in counts:
        key = (int(b), int(c))
        if key not in cache:
            cache[key] = binomtest(key[0], key[0] + key[1], 0.5).pvalue if key[0] + key[1] else 1.0
        hits += cache[key] < alpha
    return hits / reps


def wilson_n(p: float, half_width: float, max_n: int = 200000) -> int:
    """Smallest n whose Wilson 95% interval at proportion p has half-width <= target."""
    lo, hi = 1, max_n
    while lo < hi:
        mid = (lo + hi) // 2
        l, u = wilson(round(p * mid), mid)
        if (u - l) / 2 <= half_width:
            hi = mid
        else:
            lo = mid + 1
    return lo


def detectable_delta(n: int, discordance: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable paired difference at a given n (inverse of mcnemar_n)."""
    lo, hi = 1e-4, discordance - 1e-4
    for _ in range(60):
        mid = (lo + hi) / 2
        if mcnemar_n(discordance, mid, alpha, power) > n:
            lo = mid
        else:
            hi = mid
    return hi
