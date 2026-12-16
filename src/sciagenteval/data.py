# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). Rights and attribution: see NOTICE.md.
from pathlib import Path
import json, hashlib, re, random, math, urllib.request
from collections import Counter
from sklearn.model_selection import train_test_split
from .schema import Task, Gold
URL = "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json"
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path, obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
def write_jsonl(path, records):
    Path(path).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records),encoding="utf-8")
def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
def fetch(path, expected):
    path=Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        with urllib.request.urlopen(URL,timeout=45) as r:
            payload=r.read()
        if hashlib.sha256(payload).hexdigest()!=expected: raise ValueError("upstream hash mismatch")
        path.write_bytes(payload)
    if sha(path)!=expected: raise ValueError("raw data hash mismatch")
def load(path):
    raw=json.loads(Path(path).read_text())
    tasks={}; gold={}
    for pmid,row in raw.items():
        # Explicit allow-list: LONG_ANSWER, annotation predictions, MESHES and labels never enter the model.
        tasks[pmid]=Task(pmid=pmid,question=row["QUESTION"],sections=tuple(row["CONTEXTS"]),year=str(row["YEAR"]))
        gold[pmid]=Gold(pmid=pmid,label=row["final_decision"])
    return tasks,gold
def upstream_half_split(gold):
    # Reimplementation of the official PQA-L 500 CV / 500 test split, seed 0.
    # Preserve source insertion order and the upstream label iteration order.
    rng=random.Random(0); a=[]; b=[]
    for label in ["yes","no","maybe"]:
        ids=[i for i,g in gold.items() if g.label==label]; rng.shuffle(ids)
        n=math.ceil(len(ids)/2); a.extend(ids[:n]); b.extend(ids[n:])
    if len(a)!=len(b):
        picked=rng.choice(a); a.remove(picked); b.append(picked)
    return a,b
def norm(text):
    return re.sub(r"\W+"," ",text.casefold()).strip()
def signature(task): return hashlib.sha256(norm(task.question).encode()).hexdigest()
def context_signature(task): return hashlib.sha256(norm(" ".join(task.sections)).encode()).hexdigest()
def split(tasks,gold,seed):
    cv,test=upstream_half_split(gold)
    train,dev=train_test_split(cv,test_size=0.20,random_state=seed,stratify=[gold[i].label for i in cv])
    # Purge fit/validation duplicates against test by normalized question OR context.
    seenq={signature(tasks[i]) for i in test}; seenc={context_signature(tasks[i]) for i in test}
    removed=[]
    def purge(ids, q, c):
        keep=[]
        for i in ids:
            s,t=signature(tasks[i]),context_signature(tasks[i])
            if s in q or t in c: removed.append(i)
            else: keep.append(i); q.add(s); c.add(t)
        return keep
    dev=purge(dev,seenq,seenc); train=purge(train,seenq,seenc)
    sets={"train":sorted(train),"dev":sorted(dev),"test":sorted(test)}
    assert not set(sets["train"])&set(sets["dev"]) and not set(sets["train"])&set(sets["test"]) and not set(sets["dev"])&set(sets["test"])
    for s1,s2 in [("train","dev"),("train","test"),("dev","test")]:
        for fn in [signature,context_signature]:
            assert not {fn(tasks[i]) for i in sets[s1]} & {fn(tasks[i]) for i in sets[s2]}
    return sets,removed
def summary(tasks,gold,sets,removed,path,expected):
    return {"source":URL,"raw_sha256":expected,"input_count":len(tasks),"upstream_cv_test_seed":0,
            "dev_seed":20261216,"exact_duplicate_purge_ids":removed,"splits":{
                k:{"n":len(v),"label_counts":dict(Counter(gold[i].label for i in v)),"ids":v} for k,v in sets.items()},
            "test_duplicate_questions":len(sets["test"])-len({signature(tasks[i]) for i in sets["test"]}),
            "test_duplicate_contexts":len(sets["test"])-len({context_signature(tasks[i]) for i in sets["test"]}),
            "excluded_fields":["LONG_ANSWER","reasoning_required_pred","reasoning_free_pred","MESHES","LABELS","final_decision"],
            "limitation":"Exact normalized duplicate checks, not semantic deduplication or LLM pretraining contamination detection."}
