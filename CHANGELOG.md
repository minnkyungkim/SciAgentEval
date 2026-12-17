# Changelog

## 2.1.0 — 2026-12-17 (v3 follow-up analyses)

### Added
- Degenerate-output screen (`diagnostics`) applied to all published output streams; constant and abstaining policies are flagged as uninterpretable.
- Citation policy baselines and section-role analysis (`citation`), including a claim-support scorer for private generated claims.
- Independent, cross-assigned pairwise judge runner with OpenAI-compatible, llama.cpp and mock backends (`judges`, `run_judges.py`); not yet run with real judges.
- Power and sample-size planning (`power`), prediction-powered inference with simulation study (`ppi`), human annotation protocol and pilot sample frame.
- Evaluator-aware three-valued release gate (`judge_gate`) and risk-controlled selective verification with Learn-then-Test (`selective`), evaluated on the real 500 predictions.
- Laptop study pipeline with Ollama (`run_local_v3.py`, `scripts/run_local_v3.sh`, `docs/LOCAL_V3.md`): 500 test items, Qwen2.5-3B and Llama-3.2-3B generators, Mistral-7B and Gemma-2-9B judges; tested with a mock server.
- Trajectory schema and step-level metrics for multi-step agents (`trajectory`), with design document.
- `run_followup.py`, `results/followup/`, `results/figures/followup_v3.png`, `docs/FOLLOWUP_V3.md`, 17 unit tests.

- Laptop study results (`results/local_v3/`, `docs/LOCAL_V3_RESULTS.md`) and stratified/balanced correct-label preference in `judges.analyse`.

### Clarified
- README notes that v2's Qwen accuracy and SmolLM2 citation validity reflect constant policies.

### Retained
- All v1/v2 protocols, records and metric files are unchanged; no new model inference was run.

## 2.0.1 — 2026-12-17

### Changed

- Generalized project documentation and attribution.
- Removed company-specific references.
- Refined AI-assistance disclosures.
- Updated the live dashboard and CI documentation.
- Updated citation and package version metadata.
- Preserved evaluation protocols and experimental results.

## 2.0.0 — 2026-12-17

### Added
- Frozen balanced PubMedQA and SciFact pilot protocols, 48 actual local LLM outputs, 192 repeated judge decisions, and 48 independent NLI predictions.
- Public derived artifact records, pinned model manifests, item-cluster/paired reanalysis and verification.
- Recruiter-focused results overview, figures, responsive offline dashboard with generation, judge, and NLI record explorers, Pages-ready entrypoint.
- Public artifact regression tests, manifest verification, automated GitHub Actions CI configuration and release instructions.

### Clarified
- Version 1.0.0's interactive judge audit remains separate from actual v2 repeated judgments.
- NLI flags are unvalidated on generated claims; independent expert annotations and larger models remain future work.
- No full independent inference rerun or GitHub Actions/Pages deployment has been claimed in this package.

### Retained
- Original reference results, code and metadata; no report PDFs, raw scientific inputs, raw generated text, weights or credentials are distributed.

## 1.0.0 — 2026-12-16
- Reference CPU baselines and paired evaluation on 500 PubMedQA items.
- Exploratory reference-derived interactive judge pilot, synthetic integrity stress tests, offline dashboard, recorded reproducibility checks.
