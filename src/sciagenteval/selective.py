# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). Rights and attribution: see NOTICE.md.
"""Selective verification with a finite-sample risk guarantee.

Each prediction is either accepted automatically or routed to a verifier
(human expert or stronger model). The accept rule is "trigger score <= t".
The threshold is chosen on a calibration split with Learn-then-Test
(Angelopoulos et al., 2021): for every threshold t in a grid fixed in advance,
H0(t): accepted-error rate > alpha is tested with an exact binomial p-value,
and the loosest threshold that rejects is used.
This bounds P(accepted-error rate > alpha) <= delta for exchangeable data.
(Implemented with a Bonferroni correction over a pre-specified threshold grid.)

The empirical baseline ("pick the loosest t whose calibration error <= alpha")
has no such guarantee and is reported for comparison.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binom


def binom_pvalue(errors: int, n: int, alpha: float) -> float:
    """P(X <= errors) under X ~ Bin(n, alpha): small when the observed error
    count is implausibly low for a true rate of alpha."""
    return float(binom.cdf(errors, n, alpha)) if n else 1.0


def ltt_threshold(score: np.ndarray, wrong: np.ndarray, alpha: float, delta: float,
                  grid: np.ndarray) -> float | None:
    """Largest threshold in a grid fixed *before* seeing calibration data whose
    null H0(t): risk > alpha is rejected at level delta/len(grid) (Bonferroni
    over the grid, a valid Learn-then-Test family-wise procedure that does not
    require risk to be monotone in t). Lower score = more trustworthy."""
    level = delta / len(grid)
    best = None
    for t in grid:
        acc = score <= t
        if binom_pvalue(int(wrong[acc].sum()), int(acc.sum()), alpha) <= level:
            best = float(t)
    return best


def empirical_threshold(score: np.ndarray, wrong: np.ndarray, alpha: float) -> float | None:
    order = np.argsort(score, kind="stable")
    s, w = score[order], wrong[order].astype(float)
    risk = np.cumsum(w) / np.arange(1, len(w) + 1)
    ends = np.searchsorted(s, np.unique(s), side="right")
    ok = [s[i - 1] for i in ends if risk[i - 1] <= alpha]
    return float(max(ok)) if ok else None


def evaluate(score: np.ndarray, wrong: np.ndarray, t: float | None, verifier_accuracy: float) -> dict:
    accept = score <= t if t is not None else np.zeros(len(score), bool)
    n_acc = int(accept.sum())
    acc_risk = float(wrong[accept].mean()) if n_acc else None
    # end-to-end correctness: accepted items keep model correctness,
    # verified items are correct with the verifier's accuracy (expectation)
    e2e = float(((~wrong) & accept).sum() + verifier_accuracy * (~accept).sum()) / len(score)
    return {"coverage": n_acc / len(score), "accepted_risk": acc_risk, "verification_rate": 1 - n_acc / len(score),
            "end_to_end_accuracy": e2e}


def repeated_splits(score: np.ndarray, wrong: np.ndarray, alpha: float, grid: np.ndarray, delta: float = 0.1,
                    verifier_accuracy: float = 0.95, reps: int = 1000, cal_frac: float = 0.5,
                    seed: int = 20261217) -> dict:
    rng = np.random.default_rng(seed)
    n = len(score)
    m = int(round(cal_frac * n))
    out = {"ltt": [], "empirical": []}
    for _ in range(reps):
        perm = rng.permutation(n)
        c, e = perm[:m], perm[m:]
        for name, t in (("ltt", ltt_threshold(score[c], wrong[c], alpha, delta, grid)),
                        ("empirical", empirical_threshold(score[c], wrong[c], alpha))):
            r = evaluate(score[e], wrong[e], t, verifier_accuracy)
            r["violation"] = r["accepted_risk"] is not None and r["accepted_risk"] > alpha
            out[name].append(r)
    summary = {}
    for name, rows in out.items():
        risks = [r["accepted_risk"] for r in rows if r["accepted_risk"] is not None]
        summary[name] = {
            "violation_rate": float(np.mean([r["violation"] for r in rows])),
            "mean_coverage": float(np.mean([r["coverage"] for r in rows])),
            "mean_accepted_risk": float(np.mean(risks)) if risks else None,
            "mean_end_to_end_accuracy": float(np.mean([r["end_to_end_accuracy"] for r in rows])),
            "share_no_certified_threshold": float(np.mean([r["coverage"] == 0 for r in rows])),
        }
    return {"alpha": alpha, "delta": delta, "verifier_accuracy": verifier_accuracy, "reps": reps,
            "calibration_n": m, "evaluation_n": n - m, **summary}
