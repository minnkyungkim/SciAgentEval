#!/usr/bin/env bash
# SciAgentEval v3 local study on macOS (Apple Silicon) with Ollama.
# Usage:  bash scripts/run_local_v3.sh smoke   # 5 items, ~5 minutes, checks everything works
#         bash scripts/run_local_v3.sh full    # 500 items, several hours; safe to stop and rerun (resumes)
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-smoke}"
GEN_MODELS=("qwen2.5:3b" "llama3.2:3b")
JUDGE_MODELS=("mistral:7b" "gemma2:9b")

command -v ollama >/dev/null || { echo "Ollama not found. Install from https://ollama.com/download and open it once."; exit 1; }
if ! curl -sf http://localhost:11434/api/version >/dev/null; then
  echo "Starting Ollama..."; (open -a Ollama 2>/dev/null || (ollama serve >/tmp/ollama.log 2>&1 &)); sleep 5
  curl -sf http://localhost:11434/api/version >/dev/null || { echo "Ollama server is not responding."; exit 1; }
fi

PY=""
for c in python3.13 python3.12 python3.11 python3; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "Python 3.11+ is required (e.g. brew install python@3.12)."; exit 1; }
if [ ! -d .venv ]; then "$PY" -m venv .venv; fi
source .venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt

for m in "${GEN_MODELS[@]}" "${JUDGE_MODELS[@]}"; do
  ollama list | awk 'NR>1{print $1}' | grep -qx "$m" || ollama pull "$m"
done

case "$MODE" in
  smoke) python run_local_v3.py all --limit 5 ;;
  full)  caffeinate -i python run_local_v3.py all ;;   # caffeinate keeps the Mac awake while running
  analyse) python run_local_v3.py analyse ;;
  *) echo "mode must be smoke, full or analyse"; exit 1 ;;
esac
