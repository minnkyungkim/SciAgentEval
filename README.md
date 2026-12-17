# SciAgentEval

**A statistical evaluation framework for trustworthy scientific AI**

SciAgentEval investigates whether automated evaluation is reliable enough to support model decisions. It separates **answer accuracy**, **evaluator reliability**, and **semantic evidence validity**, and makes uncertainty and failure modes visible rather than treating a single score as proof of trustworthiness.

**Minnkyung Kim** · Independent research project · v2.1.0 · December 2026

[Open the evaluation dashboard](https://minnkyungkim.github.io/SciAgentEval/) · [Reproduce results](#reproduce) · [Experiment protocols](docs/LLM_EXTENSION.md) · [v3 follow-up analyses](docs/FOLLOWUP_V3.md) · [Release notes](CHANGELOG.md)

The dashboard also works offline: download [SciAgentEval_Dashboard.html](SciAgentEval_Dashboard.html) using GitHub's download control and open it in a local browser. The GitHub file viewer itself displays HTML source, not the running dashboard.

## Findings at a glance

| Evaluation question | Observed result | Interpretation |
|---|---|---|
| Does accuracy alone justify a release? | **54.2% → 56.2%** accuracy; macro-F1 **0.349 → 0.290** on 500 fixed PubMedQA questions | Paired accuracy difference +2.0 pp (95% CI −2.2 to +6.2 pp); illustrative regression gate **HOLD** |
| Do valid outputs imply reliable scientific QA? | **48 actual generated responses**; Qwen returned maybe on all 24, with zero valid citation pointers | JSON compliance is not evidence validity; failure patterns matter |
| Do repeated LLM judges agree? | **192 actual decisions**; cross-judge identity agreement **12.5%**, descriptive κ −0.034 | Repeatability, position stability, and gold-label preference are distinct |
| Does an NLI judge establish hallucination rates? | **10/24** correct on frozen SciFact; 24 eligible generated claims scored by NLI | Low benchmark validity; generated-claim predictions are review flags, not expert-confirmed hallucinations |

The previous pilot used reference-derived candidate answers. Version 2 adds actual local CPU inference, a frozen balanced QA sample, repeated evaluation by two open-weight LLMs, and independently trained NLI. These experiments are **exploratory**, not a leaderboard or production-grade safety claim.

![Evaluation pipeline: fixed data, CPU models, statistical and semantic evaluation, decision and audit](results/figures/evaluation_pipeline.png)

## Version 3 follow-up: what the v2 scores did and did not measure

v3 reanalyses the published artifacts (no new inference) and adds tooling for the next round. Full methods and tables: [docs/FOLLOWUP_V3.md](docs/FOLLOWUP_V3.md).

- **Several v2 scores describe degenerate policies, not model competence.** A new screen flags Qwen's answers (`maybe` 24/24) and citations (0 on 24/24), SmolLM2's citations (section 1 on 24/24), and the Qwen judge (U on 64/96, and all 29 decisive choices were position A) as *uninterpretable*.
- **Structural citation validity cannot separate grounded from ungrounded citation.** Every fixed or random policy scores 100%. SmolLM2 cited a RESULTS section on 0/24 items, against 33% expected at random. A cheap lexical "silver" reference would itself reward always citing section 1.
- **The pilot was far too small.** Minimum detectable paired difference at n = 24 is about 38 pp. Detecting 5 pp needs about 700 items at the v1/v2 discordance rate.
- **Judge-only rates are confidently wrong; a few human labels fix that.** In simulation, prediction-powered inference restores 95% coverage. With a strong judge, 50 human labels match about 150 human-only labels. With the current NLI model the judge adds almost nothing.
- **Decisions should account for evaluator error.** A judge-scored release gate blocked a truly non-inferior update in 44–83% of simulated audits and blamed the model. An evaluator-aware gate reports INCONCLUSIVE instead. For selective verification on the real 500 predictions, the baseline's confidence (AUROC 0.55 for its own errors) certifies no safe automation. Uncertified thresholds breach their error target in 25–68% of splits.

![v3 follow-up overview](results/figures/followup_v3.png)

### v3 local study (500 items, laptop, Ollama)

Two 3B generators (Llama-3.2, Qwen2.5) and two judges from other families (Gemma-2-9B, Mistral-7B) ran on all 500 test items. Details: [docs/LOCAL_V3_RESULTS.md](docs/LOCAL_V3_RESULTS.md).

- Neither generator beats the majority or TF-IDF baselines (Llama 54.2%, Qwen 27.8%). Qwen answered "maybe" on 76% of items and "no" once, so the v2 maybe-collapse recurs at 3B.
- With citations forced to real sections, Llama cites a RESULTS section 86% of the time and Qwen 30%, against a 31% base rate.
- Both judges look 79% "correct" on pooled answer labels. Stratified by which model is right, they are at chance (balanced 53–54%, CI includes 50%): they mostly prefer the stronger, results-citing model, not the gold label.

## Evidence and evaluation results

![Actual CPU pilot: matched QA accuracy, judge consistency, SciFact confusion matrix, and generated-claim NLI flags](results/figures/v2_overview.png)

### 1. Reference benchmark (500 fixed questions)

| System | Accuracy | Macro-F1 |
|---|---:|---:|
| Majority | 55.2% | 0.237 |
| Question-only TF-IDF logistic regression | 54.2% | 0.349 |
| Question + abstract sections TF-IDF logistic regression | 56.2% | 0.290 |

![Per-class recall on the fixed 500-question test split: evidence-aware model gains yes recall but loses no and maybe recall](results/figures/recall.png)

The evidence-aware model regressed on minority classes. A preconfigured offline gate returned **HOLD**; the accuracy gain is uncertain (exact McNemar p = 0.395). The 500-item split is imbalanced; results are not directly comparable with the balanced 24-item pilot. See [reference details](docs/REFERENCE_EXPERIMENT.md), [calibration and risk–coverage plots](results/figures/calibration_coverage.png), and [reference metrics](results/metrics.json).

![Reference risk–coverage and calibration curves](results/figures/calibration_coverage.png)

Controlled perturbations detected 500/500 deliberately invalid evidence pointers and verified that artificial confidence inflation worsened proper scoring rules without changing accuracy. The perturbations do not estimate real incident prevalence.

### 2. Actual local generation (24 matched questions)

| System (same balanced 24-item sample) | Exact accuracy | Macro-F1 | Valid cited claim |
|---|---:|---:|---:|
| Majority | 8/24 (33.3%) | 0.167 | — |
| Question only | 7/24 (29.2%) | 0.254 | — |
| Evidence aware | 7/24 (29.2%) | 0.151 | — |
| Qwen2.5-0.5B Q4_K_M | 8/24 (33.3%) | 0.167 | 0/24 |
| SmolLM2-360M Q8_0 | 10/24 (41.7%) | 0.415 | 24/24 |

*v3 note:* Qwen's 8/24 equals a constant `maybe` policy, and SmolLM2's 24/24 valid citations all point to section 1. Both are flagged as uninterpretable by the v3 degeneracy screen.

SmolLM2 − Qwen accuracy difference: +8.3 pp (95% stratified paired bootstrap CI −12.5 to +29.2 pp; exact McNemar p = 0.774). Neither model is established as superior. Both models generated valid JSON on all 24 items; all Qwen answers were maybe and no Qwen claim had an eligible citation. Model sizes, quantization, and prompt conditions differ.

### 3. Repeated judge audit (actual generated candidate pairs)

| Metric | Qwen judge | SmolLM2 judge |
|---|---:|---:|
| Total judgments | 96 | 96 |
| Correct-label preference* | 20.8% | 54.2% |
| Same-order repeat identity agreement | 87.5% | 20.8% |
| Order-swapped identity agreement | 47.9% | 33.3% |

*12 items where exactly one candidate has the correct gold answer (48 repeated decisions per judge). Repeat/position agreement uses all 24 eligible item clusters. Correct-label preference is not an expert overall-quality score. Qwen abstained as unjudgeable 64 times out of 96, so high repeatability does not imply validity. Full cluster-bootstrap intervals and decision counts: [v2 metrics](results/llm_extension/metrics.json).

### 4. Independent evidence verification

On 24 frozen balanced SciFact items, the independently trained NLI evaluator scored 10/24 (41.7%) exact accuracy, macro-F1 0.358. Six abstracts were truncated by the token limit. Of the 24 eligible SmolLM2 generated claims, NLI labeled 8 supported, 6 contradicted, and 10 insufficient. No Qwen claim had an eligible citation. **These are unvalidated model flags, not measured hallucination counts.** See [NLI metrics](results/llm_extension/nli_metrics.json).

## Engineering and statistical design

- **Data integrity:** verified PubMedQA hash, official 500 CV / 500 test split, 400 train / 100 dev partition, exact cross-split leakage audit and label-balanced frozen pilot IDs.
- **Evaluation:** typed schemas, constrained JSON, held-out calibration, exact class metrics, proper scoring rules, 2,000 paired baseline resamples, 4,000 pilot item-level or stratified paired resamples, Wilson intervals and exact McNemar tests.
- **Judge reliability:** anonymous A/B, two presentation orders, two seeds, identity mapping, abstention and tie accounting; repeats analyzed at item-cluster level.
- **Semantic validation:** fixed NLI predictions, SciFact gold independent benchmark, valid-section gating, truncation tracking; generated claims lack expert labels.
- **Auditability:** public per-item predictions, judge choices, frozen protocol hashes, pinned model revisions, deterministic reanalysis, verification logs, automated tests and offline dashboard.
- **Operational relevance:** regression gate, failure-case review, separate measures of coverage, correctness, evaluation quality and evidence support.

## Reproduce

Reference environment: **Python 3.12**. CPU inference requires separate model weights; the following quick audit performs no inference or downloads of datasets/weights.

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# Verify file hashes before any experiment
python scripts/verify_release.py
# Recompute v2 metric JSON from the published derived records (no models)
python scripts/verify_release.py --reanalyse
# Public artifact tests require no private input files
python -m unittest discover -s tests -p "test_public_artifacts.py" -v
python -m unittest discover -s tests -p "test_followup.py" -v
python build_dashboard.py --check
node tests/dashboard_static.cjs
```

Full baseline refit/test (only in a **separate copy** of the reference release; this regenerates outputs and local private input packets):

```bash
python run_eval.py run
python run_eval.py audit
python run_stress.py
python build_figures.py
python build_portfolio_figures.py
python build_dashboard.py
python run_followup.py   # v3 reanalysis (~1 min, no model inference)
python -m unittest discover -s tests -v
```

The baseline runner downloads the original PubMedQA dataset if it is absent, and verifies the pinned SHA-256 before use. No API key is required. To rerun full actual LLM and NLI inference, follow [the pinned v2 protocol and CPU execution guide](docs/LLM_EXTENSION.md); this requires downloading source datasets and model artifacts. The reference pilot's full independent inference replay has not been performed. Do not mix output records from different runs.

**Interactive dashboard:** open the standalone HTML or the deployed GitHub Pages site. Dashboard rendering uses only published derived artifacts; no model inference, network fetches, or API keys are needed. `python build_dashboard.py` regenerates both standalone HTML and the identical `docs/index.html` Pages entrypoint. [Dashboard and release setup](docs/GITHUB_SETUP.md).

**Local release verification:** 21 Python tests, simulated DOM tests, and real Chromium checks of both dashboard entrypoints at desktop and mobile sizes passed. [Verification record](results/portfolio_verification.json). The public [GitHub Actions CI](https://github.com/minnkyungkim/SciAgentEval/actions/workflows/ci.yml) and [GitHub Pages dashboard](https://minnkyungkim.github.io/SciAgentEval/) are active and have passed verification.

## Repository map

| Path | Purpose |
|---|---|
| `src/sciagenteval/` | Data, typed schemas, baselines, scoring, evaluator and inference analysis |
| `run_eval.py`, `run_stress.py` | Reference baseline and deliberate stress tests |
| `run_llm_extension.py`, `run_semantic_nli.py` | Actual CPU LLM generation, repeated judges and fixed NLI inference |
| `results/` | Frozen reference results, derived prediction records, figures |
| `results/llm_extension/` | v2 frozen protocols, hashes, model manifests, public inference records and metric JSON |
| `dashboard/`, `build_dashboard.py` | HTML/CSS/JS source, deterministic dashboard builder |
| `tests/`, `scripts/verify_release.py` | Unit, artifact and dashboard interaction tests; hash checks |
| `.github/workflows/ci.yml` | Automatic public artifact audits and baseline integration tests |
| `docs/` | Detailed methods, Pages entrypoint and publication setup |
| `run_followup.py`, `results/followup/` | v3 reanalysis: degeneracy screen, citation baselines, power, PPI simulation, evaluator-aware gate, selective verification |
| `run_judges.py` | Independent, cross-assigned pairwise judges (API or local GGUF) for the next inference round |
| `run_local_v3.py`, `scripts/run_local_v3.sh`, `results/local_v3/` | v3 laptop study with Ollama: 500 items, two 3B generators, two 7–9B judges from other families ([guide](docs/LOCAL_V3.md), [results](docs/LOCAL_V3_RESULTS.md)) |
| `src/sciagenteval/{diagnostics,citation,judges,power,ppi,judge_gate,selective,trajectory}.py` | v3 modules (tests: `tests/test_followup.py`) |

## Limitations and next research steps

This is a small independent portfolio prototype, not a clinical tool or autonomous-agent benchmark. Exact duplicate audits do not exclude paraphrases or pretraining overlap. Balanced pilot metrics are not population prevalence estimates. Small quantized models and shared generator/judge identities limit generalization; nominal intervals are exploratory and not multiplicity-adjusted. NLI is general-domain and used at cited-section granularity, not validated expert claim truth. Optional generative semantic judging was deferred due to compute scope before judge/NLI outcomes were inspected.

Next (tooling now in place, see [v3](docs/FOLLOWUP_V3.md)): run independent judges and larger generators with `run_judges.py`; collect human claim labels under the [annotation protocol](docs/ANNOTATION_PROTOCOL.md) and use them for PPI estimates and per-system judge validation; size the next holdout with `sciagenteval.power`; find uncertainty signals informative enough for certified selective verification; and evaluate multi-step agents with the [trajectory design](docs/AGENT_TRAJECTORY_DESIGN.md). Do not mistake reproducible metric reanalysis for an independent rerun of model inference.

## Attribution, citation and data sources

Maintained by **Minnkyung Kim**. AI assistance was used for implementation, experimental execution, and documentation. This is an independent research project focused on the statistical evaluation, reliability, and reproducibility of scientific AI systems.

Please cite [CITATION.cff](CITATION.cff). See [NOTICE.md](NOTICE.md) for copyright, attribution scope and upstream rights. Public access is for review and reproduction; no general open-source license is granted for original repository content. Private reports, raw abstracts, full judge input packets, raw generated claims, model weights and credentials are excluded.

- Jin et al. (2019), [PubMedQA](https://aclanthology.org/D19-1259/).
- Wadden et al. (2020), [SciFact](https://aclanthology.org/2020.emnlp-main.609/).
- Zheng et al. (2023), [Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685).
- Pinned Qwen, SmolLM2 and NLI model revisions and licenses are documented in [LLM_EXTENSION.md](docs/LLM_EXTENSION.md) and model manifests.
