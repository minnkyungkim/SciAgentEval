#!/usr/bin/env python3
"""Validate published manifest; optionally reanalyse frozen v2 records in a clean copy."""
from pathlib import Path, PurePosixPath
import argparse, hashlib, os, shutil, subprocess, sys, tempfile
ROOT=Path(__file__).resolve().parents[1]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def private(path):
    p=PurePosixPath(path); parts=p.parts; name=p.name.lower()
    return (any(x in (".git","__pycache__","scifact_private","model_cache","models",".venv","venv","node_modules") for x in parts)
        or ".private." in name or "technical_report" in name or name.startswith("build_report")
        or "private_inference_evidence" in name or name in ("ori_pqal.json","interview_notes.md","requirements-report-ko.txt")
        or name.startswith(".env") or name.endswith((".pdf",".gguf",".onnx",".safetensors",".pem",".key",".zip",".pyc"))
        or (name.startswith("judge_api") and name.endswith(".jsonl")))
def verify(root,strict=False):
    manifest=root/"SHA256SUMS.txt";records={}
    for line in manifest.read_text().splitlines():
        digest,sep,path=line.partition("  ")
        p=PurePosixPath(path)
        if len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest) or not sep or p.is_absolute() or ".." in p.parts or path in records or private(path):
            raise ValueError(f"Invalid manifest entry: {path}")
        f=root/path
        if not f.is_file() or f.is_symlink() or sha(f)!=digest:raise ValueError(f"Missing or changed file: {path}")
        records[path]=digest
    required={".gitignore",".github/workflows/ci.yml","docs/.nojekyll","docs/index.html","SciAgentEval_Dashboard.html","CITATION.cff","NOTICE.md","results/llm_extension/metrics.json","results/llm_extension/nli_metrics.json"}
    if not required<=records.keys():raise ValueError(f"Required files absent: {required-records.keys()}")
    if strict:
        actual={str(p.relative_to(root).as_posix()) for p in root.rglob("*") if p.is_file()}
        unlisted=actual-(records.keys()|{"SHA256SUMS.txt"})
        if unlisted:raise ValueError(f"Unlisted files in clean release: {sorted(unlisted)}")
    return records
def replay(root,records):
    paths=["results/llm_extension/metrics.json","results/llm_extension/nli_metrics.json"]
    with tempfile.TemporaryDirectory(prefix="scieval-audit-") as td:
        work=Path(td)
        for rel in records:
            f=work/rel;f.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/rel,f)
        env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
        for command in ("run_llm_extension.py","run_semantic_nli.py"):
            subprocess.run([sys.executable,command,"analyse"],cwd=work,env=env,check=True,stdout=subprocess.DEVNULL)
        for path in paths:
            if sha(work/path)!=records[path]:raise ValueError(f"Metric replay changed {path}; possible environment/numerical differences")
    print("PASS: clean-copy public reanalysis; both metric JSON SHA-256 values match")
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--strict",action="store_true",help="Use only for a clean extracted archive (no unlisted local files).");ap.add_argument("--reanalyse",action="store_true");a=ap.parse_args()
    rec=verify(ROOT,a.strict);print(f"PASS: verified {len(rec)} public manifest entries")
    if a.reanalyse:replay(ROOT,rec)
