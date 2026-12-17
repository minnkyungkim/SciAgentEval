# v3 local study on a laptop (Ollama)

**Status.** Pipeline implemented and tested end-to-end against a mock Ollama server (`tests/test_local_v3.py`); the real run is executed on the maintainer's laptop.

## Design (frozen by `run_local_v3.py freeze`)

| | v2 pilot | v3 local study |
|---|---|---|
| Items | 24 balanced | **500**: the fixed PubMedQA test split at natural prevalence (yes 276 / no 169 / maybe 55), paired with the v1/v2 TF-IDF baselines on the same items |
| Generators | Qwen2.5-0.5B, SmolLM2-360M | **Qwen2.5-3B, Llama-3.2-3B** (two families) |
| Output | answer, citation (0 allowed), claim | answer, citation **forced to 1…n_sections**, claim paraphrased from the cited section |
| Judges | the two generators themselves | **Mistral-7B, Gemma-2-9B**: two further families, no self- or same-family judging |
| Judge design | 2 orders × 2 seeds | same, all items with two parse-valid answers |
| Screens | none | degeneracy screen on answers, citations and judge choices before any score is read |
| Human labels | none | annotation frame (100 claims per generator, 30% double) per `docs/ANNOTATION_PROTOCOL.md` |

Minimum detectable paired difference at n = 500 is about 6 pp for the discordance seen between the v1/v2 baselines. Smaller effects will not be resolved, and the report should say so.

## Run

```bash
cd SciAgentEval_v3_local
bash scripts/run_local_v3.sh smoke    # 5 items: checks Python, Ollama, models, whole pipeline (~5–10 min incl. downloads)
bash scripts/run_local_v3.sh full     # 500 items; resumable; keeps the Mac awake with caffeinate
```

The script checks for Python 3.11+ and Ollama, creates `.venv`, installs requirements, pulls the four models (about 14 GB in total) and runs `run_local_v3.py`. Stopping (Ctrl-C) and rerunning continues where it left off. Do not change models or prompts after `freeze`; start a new `--out` folder instead.

Rough wall-clock on an Apple-Silicon laptop: generation 30–60 min, judging 1–3 h per judge. Speed depends heavily on the chip and memory, so check the smoke run's timings.

## Outputs (`results/local_v3/`)

| File | Public? | Content |
|---|---|---|
| `protocol.json` | yes | items, model tags **and local digests**, prompts, seeds, analysis plan |
| `generation_<model>.private.jsonl` | **no** (git-ignored) | raw output and claim text per item |
| `judgments.jsonl` | yes | one constrained letter per decision, identities, prompt hashes |
| `metrics.json` | yes | accuracy, paired comparison, baselines on same items, screens, citation grounding, judge reliability |
| `annotation_frame.private.csv` | **no** | claims to label |
| `annotation_frame_public.csv` | yes | same rows without claim text |

Interpretation rules: read `metrics.json → verdicts` first. Anything UNINTERPRETABLE is reported as a failure of measurement, not as a model score. Correct-label preference is an answer-label proxy, not a human quality judgment; human labels and PPI come next.
