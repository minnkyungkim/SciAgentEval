"""End-to-end test of run_local_v3.py against a mock Ollama server (needs data/ori_pqal.json; fetched if absent)."""
import json
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["qwen2.5:3b", "llama3.2:3b", "mistral:7b", "gemma2:9b"]


class MockOllama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/version":
            return self._send({"version": "mock-0.0"})
        if self.path == "/api/tags":
            return self._send({"models": [{"name": m, "digest": f"sha-{k}"} for k, m in enumerate(MODELS)]})
        self.send_response(404); self.end_headers()

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        user = req["messages"][1]["content"]
        props = req["format"]["properties"]
        if "choice" in props:
            # position-biased mock judge for mistral, content-sensitive for gemma
            if req["model"].startswith("mistral"):
                content = {"choice": "A"}
            else:
                content = {"choice": "A" if 'A: {"answer":"yes"' in user else "B"}
        else:
            secs = re.findall(r"^\[(\d+)\] (.*)$", user, re.M)
            n = int(props["citation"]["maximum"])
            cite = n if req["model"].startswith("qwen") else 1
            ans = "yes" if req["model"].startswith("qwen") else "no"
            content = {"answer": ans, "citation": cite, "claim": " ".join(secs[cite - 1][1].split()[:12])}
        self._send({"message": {"content": json.dumps(content)}, "done_reason": "stop",
                    "prompt_eval_count": 100, "eval_count": 20})


class LocalPipeline(unittest.TestCase):
    def test_smoke_run(self):
        srv = HTTPServer(("127.0.0.1", 0), MockOllama)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        with tempfile.TemporaryDirectory() as td:
            cmd = [sys.executable, str(ROOT / "run_local_v3.py"), "all", "--limit", "6", "--ollama-url", url, "--out", td]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            # resumability: a second run must not duplicate records
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            out = Path(td)
            m = json.loads((out / "metrics.json").read_text())
            proto = json.loads((out / "protocol.json").read_text())
            self.assertEqual(proto["items"]["n"], 6)
            self.assertEqual(len((out / "generation_qwen3b.private.jsonl").read_text().splitlines()), 6)
            self.assertEqual(len((out / "judgments.jsonl").read_text().splitlines()), 6 * 2 * 2 * 2)
            self.assertEqual(m["verdicts"]["qwen3b:answer"], "UNINTERPRETABLE")  # constant mock answers
            self.assertEqual(m["screen"]["judge:mistral7b"]["position"]["share_A"], 1.0)
            self.assertEqual(m["judges"]["mistral7b"]["order_swap_agreement"], 0.0)
            self.assertEqual(m["judges"]["gemma9b"]["order_swap_agreement"], 1.0)
            self.assertEqual(m["citation"]["llama3b"]["distinct_positions"], 1)
            pub = (out / "annotation_frame_public.csv").read_text()
            priv = (out / "annotation_frame.private.csv").read_text()
            self.assertEqual(len(pub.splitlines()), 13)
            self.assertGreater(len(priv), len(pub))
        srv.shutdown()

    def test_rejects_same_family(self):
        r = subprocess.run([sys.executable, str(ROOT / "run_local_v3.py"), "freeze", "--limit", "2",
                            "--generators", "a=qwen2.5:3b", "b=llama3.2:3b", "--judges", "c=qwen2.5:7b",
                            "--out", tempfile.mkdtemp(), "--ollama-url", "http://127.0.0.1:9"],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("different model families", r.stderr)


if __name__ == "__main__":
    unittest.main()
