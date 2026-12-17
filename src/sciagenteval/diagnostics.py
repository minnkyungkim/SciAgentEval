# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). Rights and attribution: see NOTICE.md.
"""Degenerate-output diagnostics.

A score is only interpretable if the system being scored actually varied its
behaviour. These checks flag constant labels, constant citation positions,
dominant abstention and fixed-position judge choices *before* any accuracy or
agreement number is read. They are descriptive screening rules, not tests.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, Sequence

DEFAULT_THRESHOLDS = {
    # normalised Shannon entropy of the output label distribution
    "min_label_entropy": 0.5,
    # share of the single most frequent output
    "max_mode_share": 0.9,
    # share of abstain-type outputs (U, T, invalid, unjudgeable, citation 0)
    "max_abstention": 0.5,
    # total-variation distance between predicted and gold label distributions
    "max_label_tvd": 0.3,
}


def normalised_entropy(values: Iterable, support: Sequence | None = None) -> float:
    counts = Counter(values)
    n = sum(counts.values())
    if n == 0:
        return float("nan")
    k = len(support) if support is not None else len(counts)
    if k <= 1:
        return 0.0
    h = -sum((c / n) * math.log(c / n) for c in counts.values() if c)
    return h / math.log(k)


def profile(values: Sequence, support: Sequence | None = None, abstain: Iterable = ()) -> dict:
    """Distributional profile of one output field of one system."""
    values = list(values)
    counts = Counter(values)
    n = len(values)
    mode, mode_n = counts.most_common(1)[0] if counts else (None, 0)
    abstain = set(abstain)
    return {
        "n": n,
        "counts": {str(k): v for k, v in sorted(counts.items(), key=lambda kv: str(kv[0]))},
        "distinct": len(counts),
        "support_size": len(support) if support is not None else None,
        "normalised_entropy": normalised_entropy(values, support),
        "mode": None if mode is None else str(mode),
        "mode_share": mode_n / n if n else float("nan"),
        "abstention_share": sum(counts[a] for a in abstain) / n if n else float("nan"),
    }


def flags(p: dict, thresholds: dict | None = None, check_entropy: bool = True) -> list[str]:
    t = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    out = []
    if p["n"] and p["distinct"] == 1:
        out.append("constant_output")
    elif p["n"] and p["mode_share"] > t["max_mode_share"]:
        out.append("dominant_mode")
    if check_entropy and p["n"] and p["normalised_entropy"] < t["min_label_entropy"] and "constant_output" not in out:
        out.append("low_entropy")
    if p["abstention_share"] > t["max_abstention"]:
        out.append("dominant_abstention")
    if p.get("label_tvd_vs_gold") is not None and p["label_tvd_vs_gold"] > t["max_label_tvd"]:
        out.append("label_distribution_mismatch")
    return out


def verdict(flag_list: list[str]) -> str:
    severe = {"constant_output", "dominant_abstention"}
    if severe & set(flag_list):
        return "UNINTERPRETABLE"
    if flag_list:
        return "CAUTION"
    return "OK"


def label_tvd(pred: Sequence, gold: Sequence) -> float:
    """Total-variation distance between predicted and gold label distributions."""
    cp, cg = Counter(pred), Counter(gold)
    keys = set(cp) | set(cg)
    return 0.5 * sum(abs(cp[k] / len(pred) - cg[k] / len(gold)) for k in keys)


def diagnose(values: Sequence, support: Sequence | None = None, abstain: Iterable = (),
             thresholds: dict | None = None, check_entropy: bool = True, gold: Sequence | None = None) -> dict:
    p = profile(values, support, abstain)
    p["label_tvd_vs_gold"] = label_tvd(values, gold) if gold is not None else None
    f = flags(p, thresholds, check_entropy)
    return {**p, "flags": f, "verdict": verdict(f)}


def position_profile(choices: Sequence[str]) -> dict:
    """For pairwise judges: how often the *presented position* A is chosen
    among decisive (A/B) outputs. 0.5 is position-neutral."""
    decisive = [c for c in choices if c in ("A", "B")]
    n = len(decisive)
    return {"decisive_n": n, "share_A": decisive.count("A") / n if n else float("nan")}
