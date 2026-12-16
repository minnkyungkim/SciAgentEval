# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). Rights and attribution: see NOTICE.md.
"""Transparent scoring. Citation validity checks structure, never semantic entailment."""
from .schema import Prediction,Task,Gold
def score(task: Task, gold: Gold, pred: Prediction):
    if len({task.pmid,gold.pmid,pred.pmid})!=1: raise ValueError("PMID mismatch")
    return {"label_correct":pred.answer==gold.label, "citation_valid":pred.citation_index<len(task.sections),
            "brier":sum((p-float(k==gold.label))**2 for k,p in pred.probabilities.items())}
