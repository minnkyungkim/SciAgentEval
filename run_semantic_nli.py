#!/usr/bin/env python
# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). See NOTICE.md.
"""Independent discriminative NLI baseline on frozen SciFact and generated claims.
Uses original model config class mapping and quantized ONNX CPU inference.
"""
from pathlib import Path
import argparse, hashlib, json, sys, time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))
from sciagenteval.data import load,read_jsonl,write_json,write_jsonl,sha
from sciagenteval.llm_analysis import classification,interval_mean,kappa
import numpy as np
R=ROOT/"results/llm_extension";SC=ROOT/"data/scifact_private"
REPO="cross-encoder/nli-MiniLM2-L6-H768";REV="b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"
EXPECTED_FILES={"config.json":"8b0e41caff7567c0f53e6983f35591c3dec59507c9173ab125c5823394fb57f3","tokenizer.json":"82139106e603ee4e1d5bc99d056ccbed5a92bc24848b1b5a7137c26e00d0dbf6","model.onnx":"44391a5241a62e0083c1a8899a71e69a092b95aea5ba89e14062925468eceac7"}
def freeze():
 p=R/"semantic_nli_protocol.json"
 if p.exists():return
 write_json(p,{"frozen_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"parent_protocol_sha256":sha(R/"protocol.json"),
  "scope":"additional comparator fixed before NLI inference; no LLM semantic scores viewed",
  "repo":REPO,"revision":REV,"model_filename":"onnx/model_quint8_avx2.onnx","training_data":"SNLI and MultiNLI per model card",
  "model_card":f"https://huggingface.co/{REPO}",
  "preset":"argmax logits; C=contradiction, S=entailment, U=neutral; context first, claim second; max 512 tokens, truncate evidence only, retain claim; track truncation; no threshold tuning",
  "samples":"same frozen SciFact 24 items and same parse-valid generated claims with valid citation; full abstract for SciFact, cited section for generated claim",
  "statistics":"benchmark accuracy, nominal Wilson/stratified bootstrap, macro-F1, confusion matrix; generated claim labels are proxy only"})
 print("NLI protocol frozen",sha(p))
def main():
 a=argparse.ArgumentParser();a.add_argument('action',choices=['freeze','scifact','generated','analyse']);a.add_argument('--model-dir',default=str(ROOT.parent/"model_cache/nli-minilm"));args=a.parse_args()
 if args.action=="freeze":freeze();return
 if args.action=="analyse":analyse();return
 import onnxruntime as ort
 from tokenizers import Tokenizer
 md=Path(args.model_dir);proto=json.loads((R/"protocol.json").read_text());nli_protocol=json.loads((R/"semantic_nli_protocol.json").read_text())
 if nli_protocol["parent_protocol_sha256"]!=sha(R/"protocol.json"):raise ValueError("Protocol mismatch")
 if not all(sha(md/n)==digest for n,digest in EXPECTED_FILES.items()):raise ValueError("Pinned NLI artifact checksum mismatch")
 config=json.loads((md/"config.json").read_text())
 labelmap={int(k):{"entailment":"S","contradiction":"C","neutral":"U"}[v] for k,v in config["id2label"].items()}
 token=Tokenizer.from_file(str(md/"tokenizer.json"))
 opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
 sess=ort.InferenceSession(str(md/"model.onnx"),sess_options=opts,providers=["CPUExecutionProvider"])
 manifest={"repo":REPO,"revision":REV,"runtime":"onnxruntime "+ort.__version__,"tokenizers":__import__("tokenizers").__version__,"files":{n:sha(md/n) for n in ["config.json","tokenizer.json","model.onnx"]},"label_map":labelmap}
 man=R/"model_nli.json"
 if man.exists() and json.loads(man.read_text())["files"]!=manifest["files"]:raise ValueError("NLI model changed")
 write_json(man,manifest)
 jobs=[]
 if args.action=="scifact":
  if sha(SC/"data/claims_dev.jsonl")!=proto["dataset_sha256"]["scifact_dev"] or sha(SC/"data/corpus.jsonl")!=proto["dataset_sha256"]["scifact_corpus"]:raise ValueError("SciFact data changed")
  claims={x["id"]:x for x in read_jsonl(SC/"data/claims_dev.jsonl")};corp={str(x["doc_id"]):x for x in read_jsonl(SC/"data/corpus.jsonl")}
  for x in proto["scifact"]:
   jobs.append(({"id":f"sf:{x['claim_id']}:{x['doc_id']}","source":"scifact","claim_id":x["claim_id"],"doc_id":x["doc_id"],"gold":x["gold"]}," ".join(corp[x["doc_id"]]["abstract"]),claims[x["claim_id"]]["claim"]))
 else:
  if sha(ROOT/"data/ori_pqal.json")!=proto["dataset_sha256"]["pubmedqa"]:raise ValueError("PubMedQA data changed")
  tasks,_=load(ROOT/"data/ori_pqal.json")
  for m in ["qwen","smol"]:
   rows=read_jsonl(R/f"generation_{m}.private.jsonl")
   if len(rows)!=len(proto["pubmedqa"]):raise ValueError("Generation incomplete")
   for x in rows:
    if x["parse_valid"] and x["citation_valid"]:
     jobs.append(({"id":f"qa:{x['pmid']}:{m}","source":"generated","pmid":x["pmid"],"generator":m,"citation":x["citation"],"claim_sha256":hashlib.sha256(x["claim"].encode()).hexdigest()},tasks[x["pmid"]].sections[x["citation"]-1],x["claim"]))
 path=R/f"nli_{args.action}.jsonl";out=[]
 for row,premise,hyp in jobs:
  token.no_truncation();encoding=token.encode(premise,hyp);before=len(encoding.ids)
  token.enable_truncation(max_length=512,strategy="only_first")
  encoding=token.encode(premise,hyp)
  vals={"input_ids":encoding.ids,"attention_mask":encoding.attention_mask,"token_type_ids":encoding.type_ids}
  feed={x.name:np.asarray([vals[x.name]],dtype=np.int64) for x in sess.get_inputs()}
  t=time.perf_counter()
  logits=sess.run(None,feed)[0][0].astype(float)
  dt=time.perf_counter()-t
  assert logits.shape==(3,)
  probs=np.exp(logits-logits.max());probs/=probs.sum()
  out.append(row|{"prediction":labelmap[int(logits.argmax())],"logits":{labelmap[i]:float(x) for i,x in enumerate(logits)},"probabilities":{labelmap[i]:float(x) for i,x in enumerate(probs)},"truncated":before>len(encoding.ids),"tokens_before":before,"tokens":len(encoding.ids),"seconds":dt,"input_sha256":hashlib.sha256(json.dumps([premise,hyp],ensure_ascii=False).encode()).hexdigest()})
 write_jsonl(path,out);print("actual nli",args.action,len(out),"truncated",sum(x["truncated"] for x in out),flush=True)
def analyse():
 sf=read_jsonl(R/"nli_scifact.jsonl");pr=json.loads((R/"protocol.json").read_text());assert len(sf)==len(pr["scifact"])
 assert {x["id"] for x in sf}=={f"sf:{x['claim_id']}:{x['doc_id']}" for x in pr["scifact"]}
 out={"scifact":classification([x["gold"] for x in sf],[x["prediction"] for x in sf],["S","C","U"]),"scifact_truncations":sum(x["truncated"] for x in sf),"nli_protocol_sha256":sha(R/"semantic_nli_protocol.json"),"scope":"real frozen NLI inference; output about generated claims is not expert-confirmed truth"}
 if (R/"nli_generated.jsonl").exists():
  from collections import Counter
  rows=read_jsonl(R/"nli_generated.jsonl");out["generated"]={"n":len(rows),"counts":dict(Counter(x["prediction"] for x in rows)),"n_truncated":sum(x["truncated"] for x in rows)}
  if (R/"generation_public.jsonl").exists():
   expected={f"qa:{x['pmid']}:{x['model']}":x['claim_sha256'] for x in read_jsonl(R/"generation_public.jsonl") if x["parse_valid"] and x["citation_valid"]}
   assert len(rows)==len(expected) and {x["id"]:x["claim_sha256"] for x in rows}==expected
  out["generated"]["by_generator"]={m:{"n":sum(x["generator"]==m for x in rows),"counts":dict(Counter(x["prediction"] for x in rows if x["generator"]==m))} for m in ("qwen","smol")}
  if (R/"semantic_qwen.jsonl").exists() and (R/"semantic_smol.jsonl").exists():
   l={m:{x["id"]:x for x in read_jsonl(R/f"semantic_{m}.jsonl")} for m in ["qwen","smol"]}
   if all(all(x["id"] in l[m] for x in rows) for m in l):
    out["generated"]["compare_llm_judges"]={m:{"agree":sum(x["prediction"]==l[m][x["id"]]["prediction"] for x in rows),"n":len(rows),"kappa_descriptive":kappa([x["prediction"] for x in rows],[l[m][x["id"]]["prediction"] for x in rows])} for m in l}
    out["generated"]["all_three_non_support_count"]=sum(x["prediction"] in ("C","U") and all(l[m][x["id"]]["prediction"] in ("C","U") for m in l) for x in rows)
    out["generated"]["all_three_support_count"]=sum(x["prediction"]=="S" and all(l[m][x["id"]]["prediction"]=="S" for m in l) for x in rows)
 write_json(R/"nli_metrics.json",out);print(json.dumps(out,indent=2))
if __name__=="__main__":main()
