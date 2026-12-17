# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). Rights and attribution: see NOTICE.md.
"""Minimal client for a local Ollama server (http://localhost:11434).

Ollama runs GGUF models with the Apple-Silicon GPU (Metal) and supports
JSON-schema-constrained output through the `format` field of /api/chat, so
generators and judges can be forced into the same structured outputs that
llama.cpp grammars gave in v2. Only the standard library is used.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

DEFAULT_URL = "http://localhost:11434"


class OllamaClient:
    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = 600, retries: int = 3):
        self.base_url, self.timeout, self.retries = base_url.rstrip("/"), timeout, retries

    def _post(self, path: str, payload: dict) -> dict:
        data = json.dumps(payload).encode()
        delay = 2.0
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(self.base_url + path, data=data,
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())
            except (urllib.error.URLError, TimeoutError):
                if attempt == self.retries:
                    raise
                time.sleep(delay); delay *= 2
        raise RuntimeError("unreachable")

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(self.base_url + path, timeout=30) as r:
            return json.loads(r.read())

    def version(self) -> str:
        return self._get("/api/version").get("version", "unknown")

    def digests(self) -> dict:
        """{model_tag: sha256 digest} for locally available models."""
        return {m["name"]: m.get("digest") for m in self._get("/api/tags").get("models", [])}

    def chat(self, model: str, system: str, user: str, schema: dict, *, temperature: float = 0.0,
             seed: int = 0, num_ctx: int = 4096, num_predict: int = 160) -> dict:
        start = time.perf_counter()
        res = self._post("/api/chat", {
            "model": model, "stream": False, "format": schema,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": temperature, "seed": seed, "num_ctx": num_ctx, "num_predict": num_predict},
        })
        return {"raw": res["message"]["content"], "done_reason": res.get("done_reason"),
                "prompt_tokens": res.get("prompt_eval_count"), "completion_tokens": res.get("eval_count"),
                "seconds": time.perf_counter() - start}


JUDGE_SCHEMA = {"type": "object", "properties": {"choice": {"type": "string", "enum": ["A", "B", "T", "U"]}},
                "required": ["choice"]}


class OllamaJudgeBackend:
    """judges.Backend implementation: one constrained letter per call."""

    def __init__(self, name: str, model: str, client: OllamaClient | None = None, temperature: float = 0.2):
        self.name, self.model, self.temperature = name, model, temperature
        self.client = client or OllamaClient()

    def judge(self, system: str, user: str, seed: int) -> str:
        out = self.client.chat(self.model, system, user, JUDGE_SCHEMA, temperature=self.temperature,
                               seed=seed, num_predict=12)
        try:
            return str(json.loads(out["raw"])["choice"]).strip().upper()[:1]
        except (ValueError, KeyError, TypeError):
            return "invalid"
