# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). Rights and attribution: see NOTICE.md.
import unittest,sys,json
from pathlib import Path
import numpy as np
from pydantic import ValidationError
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from sciagenteval.schema import Task,Gold,Prediction,JudgeTask,Judgment
from sciagenteval.data import load,split,signature,context_signature,sha,read_jsonl
from sciagenteval.metrics import calc,paired,gate,wilson
from sciagenteval.rules import score
from sciagenteval.judge import audit_judgments
class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=json.loads((ROOT/"config.json").read_text())
        cls.tasks,cls.gold=load(ROOT/"data/ori_pqal.json")
        cls.splits,cls.removed=split(cls.tasks,cls.gold,cls.cfg["seed"])
    def test_sha(self): self.assertEqual(sha(ROOT/"data/ori_pqal.json"),self.cfg["data_sha256"])
    def test_split_sizes_and_leakage(self):
        s=self.splits
        self.assertEqual([len(s[x]) for x in ("train","dev","test")],[400,100,500])
        for a,b in [("train","dev"),("train","test"),("dev","test")]:
            self.assertFalse(set(s[a])&set(s[b]))
            for fn in [signature,context_signature]:
                self.assertFalse({fn(self.tasks[i]) for i in s[a]}&{fn(self.tasks[i]) for i in s[b]})
    def test_allowlist(self):
        task=next(iter(self.tasks.values()))
        self.assertEqual(set(task.model_dump()),{"pmid","question","sections","year"})
        self.assertNotIn("label",task.model_dump())
        with self.assertRaises(ValidationError):
            Task.model_validate(dict(task.model_dump(),final_decision="yes"))
    def test_simplex(self):
        with self.assertRaises(ValidationError):
            Prediction(pmid="1",system="x",answer="yes",probabilities={"yes":.9,"no":.9,"maybe":.9},citation_index=0)
        with self.assertRaises(ValidationError):
            Prediction(pmid="1",system="x",answer="no",probabilities={"yes":.8,"no":.1,"maybe":.1},citation_index=0)
    def test_rule_scoring(self):
        t=Task(pmid="1",question="A question",sections=("Evidence",),year="2000")
        g=Gold(pmid="1",label="yes")
        p=Prediction(pmid="1",system="x",answer="yes",probabilities={"yes":1.,"no":0.,"maybe":0.},citation_index=0)
        self.assertEqual(score(t,g,p),{"label_correct":True,"citation_valid":True,"brier":0.})
        self.assertFalse(score(t,g,p.model_copy(update={"citation_index":1}))["citation_valid"])
        with self.assertRaises(ValueError):score(t,Gold(pmid="2",label="yes"),p)
    def test_perfect_metrics(self):
        a=calc(np.array(["maybe","no","yes"]),np.eye(3))
        self.assertEqual(a["accuracy"],1.)
        self.assertEqual(a["macro_f1"],1.)
        self.assertEqual(a["brier_multiclass"],0.)
    def test_paired_identical(self):
        y=["maybe","no","yes"];p=np.eye(3)
        a=paired(y,p,p,30,1)
        self.assertEqual(a["accuracy_delta"],0.)
        self.assertEqual(a["mcnemar_exact_p"],1.)
        self.assertEqual(a["accuracy_delta_paired_bootstrap95"],[0.,0.])
    def test_record_count_and_pairing(self):
        r=read_jsonl(ROOT/"results/predictions.jsonl")
        self.assertEqual(len(r),1500)
        for sysname in ("majority","question_only_v1","evidence_aware_v2"):
            self.assertEqual({row["pmid"] for row in r if row["system"]==sysname},set(self.splits["test"]))
    def test_judge_packet_blind(self):
        r=read_jsonl(ROOT/"results/judge_inputs.private.jsonl")
        self.assertEqual(len(r),24)
        for x in r:
            self.assertNotIn("gold_label",x);self.assertNotIn("pmid",x)
            JudgeTask.model_validate(x)
    def test_judge_completeness(self):
        a,_=audit_judgments(ROOT/"results/judge_inputs.private.jsonl",ROOT/"results/judge_key.jsonl",ROOT/"results/judge_interactive.jsonl")
        self.assertEqual(a["n"],24)
        self.assertEqual(a["correct"],20)
    def test_gate_and_stress(self):
        m=json.loads((ROOT/"results/metrics.json").read_text()); r=json.loads((ROOT/"results/stress_metrics.json").read_text())
        self.assertEqual(m["gate"]["verdict"],"HOLD")
        self.assertEqual(r["invalid_citation_injection"]["injected_invalid_detected"],500)
        self.assertEqual(r["confidence_inflation"]["accuracy_before"],r["confidence_inflation"]["accuracy_after"])
if __name__=="__main__":unittest.main()
