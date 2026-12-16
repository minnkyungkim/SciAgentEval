#!/usr/bin/env python
# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). Rights and attribution: see NOTICE.md.
import os,sys,json,time,argparse,platform
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
import pandas as pd
import sklearn,scipy,pydantic
from sciagenteval.data import fetch,load,split,summary,write_json,write_jsonl,read_jsonl
from sciagenteval.models import TextBaseline, LABELS, build_predictions
from sciagenteval.metrics import calc,risk_coverage,threshold_for_coverage,selective,paired,gate
from sciagenteval.judge import make_pairs,audit_judgments,call_api
from sciagenteval.schema import JudgeTask,Prediction
def run():
    cfg=json.loads((ROOT/"config.json").read_text()); result=ROOT/"results"; result.mkdir(exist_ok=True)
    raw=ROOT/"data"/"ori_pqal.json";fetch(raw,cfg["data_sha256"]); tasks,gold=load(raw); sets,removed=split(tasks,gold,cfg["seed"])
    manifest=summary(tasks,gold,sets,removed,raw,cfg["data_sha256"]);write_json(result/"data_manifest.json",manifest)
    xs={k:[tasks[i] for i in ids] for k,ids in sets.items()}; ys={k:np.array([gold[i].label for i in ids]) for k,ids in sets.items()}
    train,dev,test=xs["train"],xs["dev"],xs["test"]; y=ys["test"]
    t0=time.perf_counter(); majority=np.array([(ys["train"]==v).mean() for v in LABELS])
    probs={"majority":np.tile(majority,(len(test),1))}; devprobs={"majority":np.tile(majority,(len(dev),1))}
    temperatures={}; timings={}
    for name,ctx in [("question_only_v1",False),("evidence_aware_v2",True)]:
        start=time.perf_counter(); model=TextBaseline(ctx,cfg["seed"]).fit(train,ys["train"]).calibrate(dev,ys["dev"])
        timings[name]=time.perf_counter()-start
        temperatures[name]=model.temperature
        probs[name]=model.proba(test); devprobs[name]=model.proba(dev)
        probs[name+"_uncalibrated"]=model.proba(test,False)
    mets={}
    for name,p in probs.items():
        mets[name]=calc(y,p)
        mets[name]["risk_coverage"]=risk_coverage(y,p)
        if name in devprobs:
            mets[name]["selective"]=selective(y,p,threshold_for_coverage(devprobs[name],cfg["dev_target_coverage"]))
    a,b=probs["question_only_v1"],probs["evidence_aware_v2"]
    delta=paired(y,a,b,cfg["bootstrap_replicates"],cfg["seed"])
    release=gate(delta,mets["question_only_v1"],mets["evidence_aware_v2"],cfg["gate"])
    write_json(result/"metrics.json",{"models":mets,"paired_v2_minus_v1":delta,"gate":release,"temperature":temperatures,
        "fit_seconds":timings,"elapsed_seconds_before_trace":time.perf_counter()-t0,
        "environment":{"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,
                       "scipy":scipy.__version__,"sklearn":sklearn.__version__,"pydantic":pydantic.__version__,"platform":platform.platform()}})
    # Trace outputs: input PMID, evidence locator, prediction, and confidence (no raw abstract or gold in model-side data).
    traces=[]; rows=[]
    for name in ("majority","question_only_v1","evidence_aware_v2"):
        for p in build_predictions(test,probs[name],name):
            t=tasks[p.pmid]
            assert p.citation_index < len(t.sections)
            d=p.model_dump(); traces.append({"pmid":p.pmid,"system":name,"events":[{"stage":"input","question_id":p.pmid},{"stage":"evidence_pointer","retriever":"local_tfidf","section_index":p.citation_index},{"stage":"prediction","answer":p.answer,"probabilities":p.probabilities}],"trace_type":"deterministic QA pipeline; not an autonomous-agent trajectory"})
            d.update({"gold":gold[p.pmid].label,"correct":p.answer==gold[p.pmid].label,"year":t.year,"citation_valid":True});rows.append(d)
    write_jsonl(result/"traces.jsonl",traces);write_jsonl(result/"predictions.jsonl",rows)
    # Per-item regression and recoveries; excerpt-free so no abstracts redistributed.
    frame=pd.DataFrame(rows); f=frame[frame.system!="majority"]
    wide=f.pivot(index="pmid",columns="system",values=["answer","correct","citation_index"])
    cases=[]
    for i,r in wide.iterrows():
        before=r[("correct","question_only_v1")];after=r[("correct","evidence_aware_v2")]
        tag="recovered" if not before and after else "regressed" if before and not after else "both_correct" if before and after else "persistent_error"
        cases.append({"pmid":i,"gold":gold[i].label,"v1_answer":r[("answer","question_only_v1")],"v2_answer":r[("answer","evidence_aware_v2")],"change":tag,"pubmed_url":f"https://pubmed.ncbi.nlm.nih.gov/{i}/"})
    pd.DataFrame(cases).to_csv(result/"failure_cases.csv",index=False)
    make_pairs(tasks,gold,sets["test"],cfg["seed"],cfg["pilot_pairs_per_label"],result)
    print({x:{k:round(v,4) for k,v in mets[x].items() if k in ["accuracy","macro_f1","brier_multiclass","ece10"]} for x in mets})
    print("paired",delta,"gate",release)
def audit(path):
    result=ROOT/"results"; metric,rows=audit_judgments(result/"judge_inputs.private.jsonl",result/"judge_key.jsonl",path)
    write_json(result/"judge_metrics.json",metric);write_jsonl(result/"judge_audit.jsonl",rows);print(json.dumps(metric,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["run","audit","judge-api"],default="run",nargs="?");p.add_argument("--judgments");p.add_argument("--model");p.add_argument("--base-url");a=p.parse_args()
    if a.action=="run":run()
    elif a.action=="audit":audit(a.judgments or str(ROOT/"results/judge_interactive.jsonl"))
    else:
        if not a.model or not a.base_url or not os.environ.get("SCIAGENT_API_KEY"):p.error("supply model, HTTPS base URL and SCIAGENT_API_KEY via environment; provider usage may incur cost")
        tasks=[JudgeTask.model_validate(x) for x in read_jsonl(ROOT/"results/judge_inputs.private.jsonl")]
        dest=Path(a.judgments or ROOT/"results/judge_api.jsonl")
        if dest.resolve()==(ROOT/"results/judge_interactive.jsonl").resolve(): p.error("use a separate API output file")
        call_api(tasks,a.model,a.base_url,os.environ["SCIAGENT_API_KEY"],dest)
        audit(dest)
