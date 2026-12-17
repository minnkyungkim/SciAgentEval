# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). Rights and attribution: see NOTICE.md.
"""Citation validity beyond structure.

Structural validity ("the cited section number exists") is satisfied by any
policy that always cites section 1, so it cannot separate grounded from
ungrounded citation. This module adds two evaluation-only references:

* section *role* from PubMedQA's structured-abstract labels (background,
  methods, results, other);
* a *silver* support section: the section most lexically similar (TF-IDF
  cosine) to the held-out author conclusion (LONG_ANSWER). The conclusion is
  never shown to models; it is used here only as an evaluation proxy. Silver
  labels are not expert evidence annotations.

It also provides a claim-level support score for generated claims, usable
when the private raw claims are available locally.
"""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROLE_PATTERNS = [
    ("results", r"RESULT|FINDING|OUTCOME"),
    ("background", r"BACKGROUND|INTRODUCTION|OBJECTIVE|AIM|PURPOSE|CONTEXT|RATIONALE|HYPOTHES|IMPORTANCE"),
    ("methods", r"METHOD|DESIGN|SETTING|PATIENT|PARTICIPANT|MATERIAL|SUBJECT|INTERVENTION|MEASURE|POPULATION|SAMPLE|PROCEDURE"),
]


def section_role(label: str) -> str:
    label = (label or "").upper()
    for role, pattern in ROLE_PATTERNS:
        if re.search(pattern, label):
            return role
    return "other"


class SupportIndex:
    """TF-IDF space fitted on section texts (and conclusions) of a corpus."""

    def __init__(self, texts: Sequence[str]):
        self.vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", ngram_range=(1, 2), min_df=1)
        self.vec.fit(list(texts))

    def similarities(self, query: str, sections: Sequence[str]) -> np.ndarray:
        m = self.vec.transform([query, *sections])
        q, s = m[0], m[1:]
        return (s @ q.T).toarray().ravel()  # rows are L2-normalised -> cosine

    def silver_section(self, conclusion: str, sections: Sequence[str]) -> int:
        """0-based index of the section most similar to the held-out conclusion."""
        return int(np.argmax(self.similarities(conclusion, sections)))

    def claim_support(self, claim: str, sections: Sequence[str], cited: int) -> dict:
        """Support diagnostics for a generated claim with a 0-based cited section.

        rank_of_cited = 1 means the cited section is the best lexical match for
        the claim among the item's sections. A grounded citation policy should
        concentrate near rank 1; a fixed-position policy will not.
        """
        sims = self.similarities(claim, sections)
        if not 0 <= cited < len(sections):
            return {"structurally_valid": False}
        order = np.argsort(-sims, kind="stable")
        rank = int(np.where(order == cited)[0][0]) + 1
        return {
            "structurally_valid": True,
            "cosine_cited": float(sims[cited]),
            "cosine_best": float(sims.max()),
            "rank_of_cited": rank,
            "n_sections": len(sections),
            "normalised_rank": (rank - 1) / max(len(sections) - 1, 1),
            "cited_is_best": rank == 1,
        }


def policy_scores(cited: Sequence[int], silver: Sequence[int], roles: Sequence[Sequence[str]],
                  n_sections: Sequence[int]) -> dict:
    """Score a citation policy (0-based indices) against evaluation references."""
    cited = np.asarray(cited)
    silver = np.asarray(silver)
    ns = np.asarray(n_sections)
    valid = (cited >= 0) & (cited < ns)
    role_of = [roles[i][c] if valid[i] else "invalid" for i, c in enumerate(cited)]
    n = len(cited)
    return {
        "n": n,
        "structural_validity": float(valid.mean()),
        "silver_match": float((valid & (cited == silver)).mean()),
        "cites_results_role": float(np.mean([r == "results" for r in role_of])),
        "cites_background_role": float(np.mean([r == "background" for r in role_of])),
        "distinct_positions": int(len(set(cited.tolist()))),
    }


def random_policy_expectation(silver: Sequence[int], roles: Sequence[Sequence[str]], n_sections: Sequence[int]) -> dict:
    """Closed-form expectation for a uniform-random valid citation."""
    ns = np.asarray(n_sections, dtype=float)
    return {
        "n": len(ns),
        "structural_validity": 1.0,
        "silver_match": float(np.mean(1 / ns)),
        "cites_results_role": float(np.mean([np.mean([r == "results" for r in rr]) for rr in roles])),
        "cites_background_role": float(np.mean([np.mean([r == "background" for r in rr]) for rr in roles])),
        "distinct_positions": None,
    }
