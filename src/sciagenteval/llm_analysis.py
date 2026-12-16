# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). See NOTICE.md.
"""Deterministic analysis for the frozen CPU pilot. No inference and no imputation."""
from pathlib import Path
import collections,json
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score,confusion_matrix,f1_score
from .data import read_jsonl,write_json,write_jsonl,sha
from .metrics import wilson
LABELS=["yes","no","maybe"]
SEM=["S","C","U"]
MODELS=["qwen","smol"]
def proportion(k,n):return {"correct":int(k),"n":int(n),"estimate":float(k/n) if n else None,"wilson95":wilson(k,n) if n else None}
def interval_mean(x,labels=None,nboot=4000,seed=20261315):
 """Pairs and repeated observations must already be reduced to independent item means."""
 x=np.asarray(x,dtype=float)
 if not len(x):return {"n_items":0,"estimate":None,"bootstrap95":None}
 if labels is None:groups=[np.arange(len(x))]
 else:
  labels=np.asarray(labels);groups=[np.flatnonzero(labels==a) for a in np.unique(labels)]
 rng=np.random.default_rng(seed)
 b=np.concatenate([rng.choice(g,size=(nboot,len(g)),replace=True) for g in groups],axis=1)
 return {"n_items":int(len(x)),"estimate":float(x.mean()),"bootstrap95":np.quantile(x[b].mean(axis=1),[.025,.975]).tolist()}
def kappa(a,b):
 if not a:return None
 if len(set(a)|set(b))<2:return None
 k=float(cohen_kappa_score(a,b))
 return k if np.isfinite(k) else None
def classification(g,p,labels):
 g=np.asarray(g);p=np.asarray(p);ok=g==p
 return {"accuracy":proportion(ok.sum(),len(ok)),
 "accuracy_stratified_bootstrap":interval_mean(ok,g),"macro_f1":float(f1_score(g,p,labels=labels,average="macro",zero_division=0)),
 "confusion":confusion_matrix(g,p,labels=labels+["invalid"]).tolist(),"labels":labels+["invalid"],
 "per_class":{k:proportion(((g==k)&ok).sum(),(g==k).sum()) for k in labels},"prediction_counts":dict(collections.Counter(p.tolist()))}
def paired(g,p1,p2):
 a=np.asarray(g)==np.asarray(p1);b=np.asarray(g)==np.asarray(p2)
 recover=int((~a&b).sum());regress=int((a&~b).sum());n=recover+regress
 return {"delta_second_minus_first":interval_mean(b.astype(float)-a.astype(float),g),"regressions":regress,"recoveries":recover,
 "mcnemar_exact_p":float(binomtest(recover,n,.5).pvalue) if n else 1.0}
def analyse(R):
 R=Path(R);proto=json.loads((R/"protocol.json").read_text());ids=[x["pmid"] for x in proto["pubmedqa"]];gold={x["pmid"]:x["gold"] for x in proto["pubmedqa"]}
 llm=read_jsonl(R/"generation_public.jsonl")
 gen={(x["model"],x["pmid"]):x for x in llm}
 assert len(gen)==len(llm)==len(ids)*2
 g=[gold[i] for i in ids]
 qa={}
 models=MODELS.copy()
 for m in models:
  rows=[gen[m,i] for i in ids]
  ms=classification(g,[x["answer"] for x in rows],LABELS)
  ms["parse_valid"]=proportion(sum(x["parse_valid"] for x in rows),len(rows))
  ms["valid_cited_claim"]=proportion(sum(x["parse_valid"] and x["citation_valid"] for x in rows),len(rows))
  ms["inference_seconds_total"]=sum(x["seconds"] for x in rows)
  qa[m]=ms
 # Classical models evaluated on the identical pilot items, not compared to their full 500-item estimates.
 baseline=read_jsonl(R.parent/"predictions.jsonl");bmap={(x["system"],x["pmid"]):x["answer"] for x in baseline}
 for m in ["majority","question_only_v1","evidence_aware_v2"]:
  qa[m]=classification(g,[bmap[m,i] for i in ids],LABELS)
 qa["paired_smol_minus_qwen"]=paired(g,[gen["qwen",i]["answer"] for i in ids],[gen["smol",i]["answer"] for i in ids])
 eligible=[i for i in ids if all(gen[m,i]["parse_valid"] for m in MODELS)]
 discordant=[i for i in eligible if sum(gen[m,i]["answer"]==gold[i] for m in MODELS)==1]
 correct_system={i:next(m for m in MODELS if gen[m,i]["answer"]==gold[i]) for i in discordant}
 orders=proto["pair_judge"]["orders"];reps=range(len(proto["pair_judge"]["seeds"]))
 attempts={};pair_result={}
 expected={(i,o,r) for i in eligible for o in orders for r in reps}
 for m in MODELS:
  path=R/f"pair_{m}.jsonl";rows=read_jsonl(path) if path.exists() else []
  lookup={(x["pmid"],x["order"],x["rep"]):x for x in rows}
  if len(lookup)!=len(rows) or set(lookup)!=expected:raise ValueError(f"{m} pair completeness mismatch: {len(lookup)}/{len(expected)}")
  for x in rows:
   assert x["judge"]==m;assert x["rep"] in reps
  attempts[m]=lookup
  def stat(is_, fn): return interval_mean([np.mean([fn(i,o,r,lookup[i,o,r]) for o in orders for r in reps]) for i in is_])
  acc=stat(discordant,lambda i,o,r,x:x["identity"]==correct_system[i])
  within=interval_mean([np.mean([lookup[i,o,0]["identity"]==lookup[i,o,1]["identity"] for o in orders]) for i in eligible])
  swap=interval_mean([np.mean([lookup[i,orders[0],r]["identity"]==lookup[i,orders[1],r]["identity"] for r in reps]) for i in eligible])
  pair_result[m]={"attempts":len(rows),"eligible_pairs":len(eligible),"discordant_pairs":len(discordant),
   "correct_preference_on_discordant":acc,"same_order_test_retest_identity":within,"swapped_order_identity_agreement":swap,
   "choice_counts":dict(collections.Counter(x["choice"] for x in rows)),"identity_counts":dict(collections.Counter(x["identity"] for x in rows)),
   "position_A_fraction_all_attempts":stat(eligible,lambda i,o,r,x:x["choice"]=="A"),
   "self_selection_fraction_all_attempts":stat(eligible,lambda i,o,r,x:x["identity"]==m),
   "inference_seconds_total":sum(x["seconds"] for x in rows)}
 all_keys=sorted(expected)
 pair_result["cross_judge"]={"matched_attempts":len(all_keys),
  "identity_agreement":interval_mean([np.mean([attempts["qwen"][i,o,r]["identity"]==attempts["smol"][i,o,r]["identity"] for o in orders for r in reps]) for i in eligible]),
  "cohen_kappa_descriptive":kappa([attempts["qwen"][k]["identity"] for k in all_keys],[attempts["smol"][k]["identity"] for k in all_keys])}
 # Core scope: independent NLI handles semantic verification. The optional
 # generative semantic stage may be analysed separately only when complete.
 if not all((R/f"semantic_{m}.jsonl").exists() for m in MODELS):
  out={"scope":"actual local quantized CPU LLM inference, frozen balanced pilot, optional generative semantic judge stage deferred",
   "protocol_sha256":sha(R/"protocol.json"),"n_qa":len(ids),"n_scifact":len(proto["scifact"]),"qa":qa,
   "pair_eligibility":{"all_items":len(ids),"both_parse_valid":len(eligible),"discordant":len(discordant)},
   "pair_judges":pair_result,"semantic_scifact":{"status":"See separate actual NLI metrics; generative semantic stage deferred."},
   "generated_claim_judgments":{"status":"See separate actual NLI metrics; generated claims have no new expert labels."},
   "model_manifests":{m:json.loads((R/f"model_{m}.json").read_text()) for m in MODELS},
   "statistics":"Balanced sample accuracy is an equal-class estimand. Wilson intervals nominal/descriptive; stratified paired item bootstrap and cluster bootstrap use 4,000 draws. McNemar exact p nominal; no multiplicity correction. Repeated judgments never treated as independent items. Kappa descriptive."}
  write_json(R/"metrics.json",out)
  print(json.dumps({"qa":{m:{k:qa[m][k] for k in ("accuracy","macro_f1")} for m in MODELS},"pair":pair_result},indent=2))
  return out
 sids=[f"sf:{x['claim_id']}:{x['doc_id']}" for x in proto["scifact"]];sg=[x["gold"] for x in proto["scifact"]]
 gids=[f"qa:{i}:{m}" for i in ids for m in MODELS if gen[m,i]["parse_valid"] and gen[m,i]["citation_valid"]]
 sem={};sem_result={};claims={}
 for m in MODELS:
  rows=read_jsonl(R/f"semantic_{m}.jsonl");lookup={x["id"]:x for x in rows};assert len(lookup)==len(rows) and set(lookup)==set(sids+gids)
  sem[m]=lookup
  sem_result[m]=classification(sg,[lookup[i]["prediction"] for i in sids],SEM)
  generated=[lookup[i] for i in gids]
  claims[m]={"n_valid_cited_claims":len(generated),"counts":dict(collections.Counter(x["prediction"] for x in generated)),
   "non_support_proxy_fraction":interval_mean([np.mean([x["prediction"] in ("C","U") for x in generated if x["pmid"]==i]) for i in ids if any(x["pmid"]==i for x in generated)])}
 sem_result["paired_smol_minus_qwen"]=paired(sg,[sem["qwen"][i]["prediction"] for i in sids],[sem["smol"][i]["prediction"] for i in sids])
 sem_result["cross_judge"]={"cohen_kappa":kappa([sem["qwen"][i]["prediction"] for i in sids],[sem["smol"][i]["prediction"] for i in sids]),
  "agreement":interval_mean([sem["qwen"][i]["prediction"]==sem["smol"][i]["prediction"] for i in sids],sg)}
 if gids:
  def clust(fn):
   return interval_mean([np.mean([fn(sem["qwen"][k]["prediction"],sem["smol"][k]["prediction"]) for k in gids if sem["qwen"][k]["pmid"]==i]) for i in ids if any(sem["qwen"][k]["pmid"]==i for k in gids)])
  claims["cross_judge"]={"n_claims":len(gids),"agree_count":sum(sem["qwen"][k]["prediction"]==sem["smol"][k]["prediction"] for k in gids),
   "both_support_count":sum(sem["qwen"][k]["prediction"]==sem["smol"][k]["prediction"]=="S" for k in gids),
   "both_contradict_count":sum(sem["qwen"][k]["prediction"]==sem["smol"][k]["prediction"]=="C" for k in gids),
   "both_non_support_count":sum(sem["qwen"][k]["prediction"] in ("C","U") and sem["smol"][k]["prediction"] in ("C","U") for k in gids),
   "agreement_cluster":clust(lambda a,b:a==b),"cohen_kappa_descriptive":kappa([sem["qwen"][i]["prediction"] for i in gids],[sem["smol"][i]["prediction"] for i in gids]),
   "interpretation":"Model judgments on generated claims, not expert ground truth or measured hallucination prevalence."}
 out={"scope":"actual local quantized CPU LLM inference, frozen balanced pilot; no claim of population-level or clinical validity",
 "protocol_sha256":sha(R/"protocol.json"),"n_qa":len(ids),"n_scifact":len(sids),"qa":qa,
 "pair_eligibility":{"all_items":len(ids),"both_parse_valid":len(eligible),"discordant":len(discordant)},
 "pair_judges":pair_result,"semantic_scifact":sem_result,"generated_claim_judgments":claims,
 "model_manifests":{m:json.loads((R/f"model_{m}.json").read_text()) for m in MODELS},
 "statistics":"Balanced sample accuracy is an equal-class estimand. Wilson intervals nominal/descriptive; stratified paired item bootstrap and cluster bootstrap use 4,000 draws. McNemar exact p nominal; no multiplicity correction. Repeated judgments never treated as independent items. Kappa descriptive; invalid outputs included as invalid category. Generated claims have no new expert label."}
 write_json(R/"metrics.json",out)
 print(json.dumps({"qa":{m:{k:qa[m][k] for k in ("accuracy","macro_f1")} for m in MODELS},"pair":pair_result,"semantic":{m:{k:sem_result[m][k] for k in ("accuracy","macro_f1")} for m in MODELS},"generated_claims":claims},indent=2))
 return out
