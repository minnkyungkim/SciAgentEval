# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). Rights and attribution: see NOTICE.md.
"""Step-level schema and metrics for multi-step scientific agent trajectories.

Design scaffold for the next study (see docs/AGENT_TRAJECTORY_DESIGN.md). A
trajectory is a sequence of typed steps (search, read, extract, reason,
answer); each step may carry a step-level verdict from a human or a judge.
The metrics answer: where does the first error happen, how often does an early
error propagate to a wrong final answer, and how often does the agent recover.
"""
from __future__ import annotations

from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

StepType = Literal["plan", "search", "read", "extract", "tool_call", "reason", "answer"]
Verdict = Literal["correct", "error", "unverifiable"]


class Step(BaseModel):
    index: int = Field(ge=0)
    type: StepType
    content_sha256: str
    evidence_ids: list[str] = []
    verdict: Optional[Verdict] = None
    error_type: Optional[str] = None  # e.g. wrong_source, misread_number, unsupported_inference


class Trajectory(BaseModel):
    task_id: str
    system: str
    steps: list[Step]
    final_correct: Optional[bool] = None


def first_error(t: Trajectory) -> Optional[int]:
    for s in t.steps:
        if s.verdict == "error":
            return s.index
    return None


def summarise(trajs: list[Trajectory]) -> dict:
    labelled = [t for t in trajs if t.final_correct is not None]
    with_err = [t for t in labelled if first_error(t) is not None]
    clean = [t for t in labelled if first_error(t) is None]
    fe = [first_error(t) / max(len(t.steps) - 1, 1) for t in with_err]
    by_type: dict[str, int] = {}
    for t in with_err:
        s = t.steps[first_error(t)]
        by_type[s.type] = by_type.get(s.type, 0) + 1
    return {
        "n": len(labelled),
        "share_with_step_error": len(with_err) / len(labelled) if labelled else None,
        "propagation_rate": float(np.mean([not t.final_correct for t in with_err])) if with_err else None,
        "recovery_rate": float(np.mean([t.final_correct for t in with_err])) if with_err else None,
        "final_error_without_step_error": float(np.mean([not t.final_correct for t in clean])) if clean else None,
        "mean_relative_first_error_position": float(np.mean(fe)) if fe else None,
        "first_error_step_type_counts": by_type,
    }
