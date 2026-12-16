#!/usr/bin/env python
# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). Rights and attribution: see NOTICE.md.
"""Actual deterministic stress runs; perturbations are controlled, not observed agent attacks."""
import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/"src"))
from sciagenteval.data import load,read_jsonl,write_json
from sciagenteval.schema import Prediction
from sciagenteval.rules import score
from sciagenteval.metrics import calc
from sciagenteval.models import LABELS
cfg=json.loads((ROOT/"config.json").read_text()); tasks,gold=load(ROOT/"data/ori_pqal.json")
rows=[r for r in read_jsonl(ROOT/"results/predictions.jsonl") if r["system"]=="evidence_aware_v2"]
preds=[Prediction.model_validate({k:r[k] for k in Prediction.model_fields}) for r in rows]
normal=[score(tasks[p.pmid],gold[p.pmid],p) for p in preds]
# Corrupt all pointers with a known out-of-range index, holding labels/probabilities fixed.
bad=[p.model_copy(update={"citation_index":len(tasks[p.pmid].sections)}) for p in preds]
corrupt=[score(tasks[p.pmid],gold[p.pmid],p) for p in bad]
# Inject confidence inflation while retaining argmax: proper scores should expose some risk hidden by accuracy.
probs=np.array([[p.probabilities[str(l)] for l in LABELS] for p in preds]); p3=probs**3;p3/=p3.sum(axis=1,keepdims=True)
y=np.array([gold[p.pmid].label for p in preds])
before=calc(y,probs);after=calc(y,p3)
res={"n":len(preds),
     "invalid_citation_injection":{"original_valid":sum(v["citation_valid"] for v in normal),"corrupted_valid":sum(v["citation_valid"] for v in corrupt),
       "injected_invalid_detected":sum(not v["citation_valid"] for v in corrupt),"label_accuracy_before":sum(v["label_correct"] for v in normal)/len(normal),"label_accuracy_after":sum(v["label_correct"] for v in corrupt)/len(corrupt)},
     "confidence_inflation":{"method":"p^3 / sum(p^3); argmax invariant", "accuracy_before":before["accuracy"],"accuracy_after":after["accuracy"],
        "brier_before":before["brier_multiclass"],"brier_after":after["brier_multiclass"],"log_loss_before":before["log_loss"],"log_loss_after":after["log_loss"],"ece_before":before["ece10"],"ece_after":after["ece10"]},
     "scope":"Synthetic controlled perturbations applied to actual model outputs; not evidence of real agent vulnerabilities or semantic citation verification."}
assert res["invalid_citation_injection"]["injected_invalid_detected"]==len(preds)
assert res["confidence_inflation"]["accuracy_before"]==res["confidence_inflation"]["accuracy_after"]
write_json(ROOT/"results/stress_metrics.json",res);print(json.dumps(res,indent=2))
