#!/usr/bin/env python
# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). Rights and attribution: see NOTICE.md.
"""Run independent, cross-assigned pairwise judges on private generation records.

Example config (keep API keys in the environment, never in the file):

{
  "generations": ["results/llm_extension/generation_qwen.private.jsonl",
                  "results/llm_extension/generation_smol.private.jsonl"],
  "output": "results/followup/judges.private.jsonl",
  "seeds": [1103, 2909],
  "judges": [
    {"name": "llama70b", "type": "openai", "base_url": "https://YOUR_PROVIDER/v1",
     "model": "YOUR_MODEL_ID", "api_key_env": "JUDGE1_API_KEY"},
    {"name": "qwen7b_local", "type": "llamacpp", "model_path": "../model_cache/qwen2.5-7b-instruct-q4_k_m.gguf"}
  ]
}

Generation records must contain pmid, model, answer, citation, claim.
Usage: python run_judges.py run CONFIG.json   |   python run_judges.py analyse CONFIG.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from sciagenteval import judges
from sciagenteval.data import fetch, read_jsonl, write_json


def load(cfg_path: str):
    cfg = json.loads(Path(cfg_path).read_text())
    files = cfg["generations"] if isinstance(cfg["generations"], list) else [cfg["generations"]]
    gens = [g for f in files for g in read_jsonl(ROOT / f)]
    # v2 private records carry no gold label; take it from the public derived records
    public = ROOT / "results" / "llm_extension" / "generation_public.jsonl"
    if public.exists():
        gold = {(g["model"], g["pmid"]): g["gold"] for g in read_jsonl(public)}
        for g in gens:
            g.setdefault("gold", gold.get((g["model"], g["pmid"])))
    generations = {(g["model"], g["pmid"]): g for g in gens if g.get("parse_valid", True)}
    pmids = sorted({p for _, p in generations})
    models = sorted({m for m, _ in generations})
    # keep only items where every generator produced a parse-valid record
    pmids = [p for p in pmids if all((m, p) in generations for m in models)]
    return cfg, generations, pmids, models


def main():
    action, cfg_path = sys.argv[1], sys.argv[2]
    cfg, generations, pmids, models = load(cfg_path)
    out = ROOT / cfg["output"]
    if action == "run":
        conf = json.loads((ROOT / "config.json").read_text())
        fetch(ROOT / "data" / "ori_pqal.json", conf["data_sha256"])
        raw = json.loads((ROOT / "data" / "ori_pqal.json").read_text())
        tasks = {p: {"question": raw[p]["QUESTION"], "sections": raw[p]["CONTEXTS"]} for p in pmids}
        backends = {}
        for j in cfg["judges"]:
            if j["type"] == "openai":
                key = os.environ.get(j["api_key_env"])
                if not key:
                    sys.exit(f"set {j['api_key_env']} in the environment")
                backends[j["name"]] = judges.OpenAICompatibleBackend(j["name"], j["base_url"], j["model"], key)
            elif j["type"] == "llamacpp":
                backends[j["name"]] = judges.LlamaCppBackend(j["name"], j["model_path"])
            else:
                sys.exit(f"unknown judge type {j['type']}")
        rows = judges.plan(pmids, models, list(backends), cfg.get("seeds", [1103, 2909]))
        judges.run(rows, backends, tasks, generations, out)
    correct = {(m, p): g["answer"] == g["gold"] for (m, p), g in generations.items() if g.get("gold")}
    summary = judges.analyse(read_jsonl(out), correct or None)
    write_json(out.with_name(out.stem.replace(".private", "") + "_summary.json"), summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
