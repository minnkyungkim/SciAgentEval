# Reference experiment (v1)
**A reproducible statistical evaluation prototype for scientific AI systems**  
- **Project owner and maintainer:** Minnkyung Kim
- **Development:** December 2026
- **Attribution and rights:** [NOTICE.md](../NOTICE.md) · [CITATION.cff](../CITATION.cff)

Independent research portfolio; not affiliated with Risorius or NOE. Implementation, reference experiments and documentation were developed with ChatGPT assistance. The recorded results are AI-assisted project artifacts and are not a claim that Minnkyung Kim personally authored every line or independently ran every experiment.

The employer-facing technical reports are intentionally kept private. This public repository provides the implementation, reproducibility instructions, derived evaluation artifacts and dashboard.

## Result in one minute

On 500 fixed expert-annotated PubMedQA test questions, adding abstract evidence to a small TF-IDF logistic baseline increased accuracy from **54.2% to 56.2%** but decreased macro-F1 from **0.349 to 0.290**. The paired accuracy improvement was uncertain (95% paired bootstrap interval: -2.2 to +6.2 percentage points). Minority-label recall fell substantially. The configured offline regression gate therefore returned **HOLD**, despite higher average accuracy.

A separate **interactive ChatGPT judge pilot** selected the expert-reference-consistent option on 20 of 24 randomized two-answer comparison tasks (83.3%, Wilson 95% CI 64.1–93.3%; Cohen's κ 0.667). It used evidence sections without access to the answer key during scoring. Candidates were constructed from the expert label and a randomly selected wrong label; this is *not* a dataset of actual agent outputs. The pilot did not use an API, pinned endpoint/model ID, independent domain raters or repeated blind sessions. Judge reasons, choices, protocol, reference key and packet hashes are recorded. Style/position subgroups are exploratory. The optional API runner is implemented but has not been exercised with a live endpoint.

Two stress tests on the actual 500 v2 predictions show (1) all deliberately invalid evidence pointers are detected without changing answer accuracy; (2) artificial confidence inflation leaves accuracy unchanged while worsening proper scoring rules. These are controlled perturbations, not real clinical incidents.

## What is implemented

- Pydantic task, reference, prediction and judgment schemas; explicit feature allow-list that excludes conclusions and answer/annotator fields.
- Public-data SHA-256 verification, official PubMedQA 500 CV / 500 test split reproduction, stratified 400 train / 100 dev partition, PMID and exact normalized question/context leakage audits.
- Three real CPU baselines: empirical majority; question-only TF-IDF + logistic regression (v1); question + supplied abstract TF-IDF + logistic regression (v2). Temperature fit on dev only. No external model weights or API keys needed for these experiments.
- Fixed paired test evaluation, Wilson intervals, 2,000 paired PMID bootstrap replications, exact McNemar comparison, macro-F1 and per-class recall, multiclass Brier/log loss/ECE, risk–coverage and dev-selected confidence threshold.
- Versioned per-question predictions and evidence-pointer/execution events; failure cases (recoveries, regressions and persistent errors). Pointer validity is structural, not semantic grounding. These are traces of a QA pipeline, **not** autonomous-agent trajectories.
- Randomized balanced-label preference audit; recorded interactive judge results; optional OpenAI-compatible HTTPS JSON API runner with schema validation, bounded retries, resumable append-only output. No keys embedded; no network paid calls were made.
- Synthetic integrity/calibration perturbation tests; offline illustrative regression gate. 11 automated unit/integration tests passed in the reference environment.
- Offline interactive HTML review dashboard, evaluation plots and reproducibility artifacts.

## Reproduce

Python 3.12 reference environment. Commands from package root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_eval.py run
python run_eval.py audit
python run_stress.py
python build_figures.py
python build_portfolio_figures.py
python build_dashboard.py
python -m unittest discover -s tests -v
```

The first command that runs the evaluation downloads the original PQA-L JSON from the official GitHub repository if absent; expected SHA-256 is in `config.json`. If networking fails, manually download it from https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json into `data/ori_pqal.json`; the program verifies the hash before loading. Do not substitute a different dataset silently. The raw PubMed abstracts and full judge input packets are not redistributed in this submission; `run_eval.py run` reconstructs exact packets locally. The distribution includes derived predictions, IDs, metrics, brief original judge reasons and checksums only. Original dataset repository includes an MIT license (included in `data/upstream_LICENSE.txt`); individual abstracts may have rights held by their publishers. Cite the benchmark and use the source terms.

The CPU run fit 400 rows and used 100 dev rows for calibration, 500 test rows for scoring. Scores and splits should be reproducible on the pinned versions; elapsed time and platform fields vary. The interactive judge output is a frozen recorded observation, not deterministically reproducible inference. `audit` deterministically recomputes metrics against its reference key; `run` re-creates input packets and keys. No expert raters were newly recruited. The original dashboard was limited to the reference experiment; the v2 portfolio dashboard is generated from both the archived reference results and the v2 pilot artifacts. The original figure builder describes the reference run. See the current README for UI verification status.

### Optional new live judge experiment (not run in the reference experiment)

Only if you have permission, API access and budget; the input is public abstract content but review your provider's data terms. Supply credentials via local environment, never commit them. Use a new output path for each provider/model/prompt run. Generated output may differ.

```bash
# Set SCIAGENT_API_KEY in environment using your secret manager.
python run_eval.py judge-api --base-url https://YOUR_AUTHORIZED_PROVIDER/v1 \
  --model YOUR_MODEL_ID --judgments results/judge_api_new.jsonl
```

The endpoint must accept Chat Completions JSON including response_format and temperature. The runner retries transient HTTP errors, validates every judgment and resumes completed pair IDs; keep a separate output per model and configuration. The API runner then audits its output (overwrites judge_metrics.json and judge_audit.jsonl; reference interactive output remains intact; rerun `python run_eval.py audit` to restore reference metrics). In production, make run manifests/outputs immutable and record actual provider model fingerprint, usage, latency, request IDs and retry outcomes.

## Experimental protocol / interpretation

**Task:** infer yes/no/maybe decision from biomedical abstract sections (excluding conclusion), with expert reference for scoring. PubMedQA is research QA, not clinical guidance. Exact duplicate checks rule out exact cross-split PMID/question/context overlaps in this split, not paraphrases, publication-family overlap, or public-data pretraining contamination. Test is fixed and public; this is not a new benchmark leaderboard submission.

**Metrics:** Macro-F1 gives equal weight to the three labels. Multiclass Brier = mean sum over labels of squared probability error (unscaled, lower better); ECE uses 10 equal-width bins and top-label confidence, and is only a coarse descriptive measure. Paired bootstrap resamples the same 500 PMID indices for both systems; assumes questions are exchangeable and ignores publication/author clustering. No new tuning on test; model choices are deliberately simple and not SOTA. Selective threshold chosen on dev to target 70% coverage; ties can exceed target; test risk is not certified. Coverage curves break equal-confidence ties by PMID ordering: majority curve is not meaningful within its tied block. McNemar is two-sided exact; intervals are exploratory, not adjusted for multiple comparisons.

**Gate:** v2 versus v1 must have 95% paired accuracy interval lower bound ≥ -3 pp, nonnegative macro-F1 point difference, and no per-class recall drop >5 pp. Thresholds were selected before running comparisons for illustration; not clinical safety limits. HOLD correctly flags trade-off.

**Judge audit:** blinded to key during interactive scoring, one session in 3 batches of eight. 8 items per expert label, 12 items with gold option at A vs B, 12 with gold option verbose vs concise; assignments randomized. The padding contains no additional biomedical evidence. A/B preference accuracy counts abstentions as wrong; κ compares A/B/abstain selections with expert-consistent option. Gold labels are expert annotations of the *question*, not human rubric scores for the candidate response. A single response per item, no within-item position swap or same-model sensitivity replication, equal-label sampling is not population-weighted. Four disagreements are useful review examples rather than confirmed judge defects. Model familiarity/pretraining and knowledge of this audit design could affect results.

**Stress tests:** deterministic out-of-range pointer injection and `p' = p^3 / sum(p^3)`. They evaluate sensitivity of metrics, not the frequency of real-world faults.

## File map

| Path | Purpose |
|---|---|
| `config.json` | Declared experiment configuration and dataset checksum |
| `run_eval.py`, `run_stress.py` | Fit/score/model comparison and controlled perturbations |
| `src/sciagenteval/` | Validated data, baselines, metrics, rules, judge |
| `tests/` | Unit and integration tests |
| `build_dashboard.py`, `build_figures.py` | Reference-run dashboard and evaluation plot builders |
| `results/data_manifest.json` | All split IDs, label sizes, leakage checks and source checksum |
| `results/metrics.json`, `results/stress_metrics.json` | Machine-readable outcomes, calibration and gate |
| `results/predictions.jsonl`, `results/traces.jsonl` | 1,500 paired model predictions and minimal QA traces |
| `results/failure_cases.csv` | 500 matched items; target for error analysis |
| `results/judge_protocol.json`, `results/judge_key.jsonl` | Prompt, sample metadata, packet hashes, references |
| `results/judge_interactive.jsonl`, `results/judge_audit.jsonl` | Frozen real interactive output and scored audit |
| `results/judge_metrics.json` | Judge agreement, subgroup results and limitations |
| `results/test_log.txt`, `results/reproducibility_check.json` | Actual verification runs |
| `SciAgentEval_Dashboard.html` | Offline review dashboard with filters and PubMed links |

## Citation and use

Please cite the project using [CITATION.cff](../CITATION.cff) (also accessible through GitHub's citation feature after publication). A suggested citation is:

> Kim, Minnkyung. (2026). *SciAgentEval: A reproducible statistical evaluation prototype for scientific AI systems* (Version 1.0.0) [Software portfolio; AI-assisted implementation and experiments].

See [NOTICE.md](../NOTICE.md) for attribution, scope of rights and third-party materials. No general open-source license is granted by this repository. Public visibility is provided for review and reproducibility; do not misrepresent the work or results as your own. GitHub's applicable platform terms and third-party licenses remain in effect.

## References

1. Jin, Q., Dhingra, B., Liu, Z., Cohen, W. W., & Lu, X. (2019). PubMedQA: A Dataset for Biomedical Research Question Answering. EMNLP-IJCNLP, 2567–2577. https://aclanthology.org/D19-1259/ ; https://github.com/pubmedqa/pubmedqa
2. Zheng, L., et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. NeurIPS Datasets and Benchmarks. https://arxiv.org/abs/2306.05685
3. FutureHouse. LAB-Bench (2024), scientific research capability benchmark. https://github.com/Future-House/LAB-Bench — relevant extension, not evaluated here.
4. Risorius. AI Evaluation Engineer listing and NOE description (reviewed Dec 16, 2026). https://www.wanted.co.kr/wd/403242 ; https://www.risorius.kr/ — motivation only; no internal data or proprietary system access.

