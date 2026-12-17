# Version 3: follow-up analyses

**Project owner and maintainer:** Minnkyung Kim. Implemented with AI assistance (ChatGPT for v1–v2, Claude for v3). See NOTICE and CITATION.

Version 3 adds **no new model inference**. It reanalyses the published v1/v2 artifacts to answer three questions that v2 left open, and adds tooling for the next inference round:

1. **Measurement validity.** Were the v2 scores measuring model behaviour at all?
2. **Statistical planning.** How large must the next study be, and how can a few human labels correct an imperfect judge?
3. **Decisions.** How should a release gate and a verification policy behave when the evaluator itself is uncertain?

Reproduce: `python run_followup.py` (≈1 min on CPU; fetches and hash-checks PubMedQA). Outputs: `results/followup/*.json`, `results/figures/followup_v3.png`. Tests: `python -m unittest tests/test_followup.py`.

![v3 follow-up overview](../results/figures/followup_v3.png)

## Stage 1 — Measurement validity

### 1a. Degenerate-output screening (`sciagenteval.diagnostics`)

Before any accuracy or agreement number is read, each output stream is screened for a constant output, a dominant mode (over 90%), low normalised entropy (under 0.5), dominant abstention (over 50%), and a large gap between the predicted and gold label distributions (total-variation distance over 0.3). These are screening rules, not tests.

| Output stream | Verdict | What happened |
|---|---|---|
| Qwen2.5-0.5B answers (pilot) | **UNINTERPRETABLE** | `maybe` on 24/24 items |
| Qwen2.5-0.5B citations | **UNINTERPRETABLE** | citation 0 ("unavailable") on 24/24 |
| SmolLM2-360M citations | **UNINTERPRETABLE** | section 1 on 24/24 |
| Qwen pairwise judge | **UNINTERPRETABLE** | U on 64/96; all 29 decisive choices were position **A** |
| SmolLM2 pairwise judge | CAUTION | never used tie/abstain (A 42, B 54) |
| NLI on SciFact | CAUTION | U on 19/24 against a balanced gold set (TVD 0.46) |
| Evidence-aware TF-IDF baseline (500) | CAUTION | `yes` 94.6%, never `maybe` (TVD 0.39 from gold) |
| Majority baseline | UNINTERPRETABLE | constant by construction (expected) |

**Consequence for v2's claims.** "Qwen accuracy 33.3%" is the score of a constant policy, not of the model. "Valid cited claim 24/24" for SmolLM2 is the score of an always-cite-section-1 policy. The Qwen judge's "87.5% repeat agreement" is the repeatability of abstaining or choosing A. None of these numbers was wrong, but none measured what its label suggests.

### 1b. Citation baselines (`sciagenteval.citation`)

PubMedQA abstracts are structured, so each section has a role (background, methods, results). In the pilot, 23/24 first sections are background or objective.

| Citation policy (pilot, n=24) | Structural validity | Cites a RESULTS section | Distinct positions |
|---|---:|---:|---:|
| SmolLM2 (generated) | 100% | **0%** | 1 |
| Always section 1 | 100% | 0% | 1 |
| Uniform random (expectation) | 100% | 33% | — |
| TF-IDF question retriever (v1/v2) | 100% | 8% | 4 |
| Always last section | 100% | 96% | 4 |

Structural validity cannot separate grounded from ungrounded citation: every fixed or random policy scores 100%. Section role and position diversity can. On the 500 test items, the TF-IDF retriever cites a results section only 9% of the time.

**A cautionary negative result.** The obvious cheap "silver" reference, the section most lexically similar to the held-out author conclusion, picks section 1 for 54% (pilot) and 58% (test) of items, because conclusions echo the objective. That reference would *reward* the degenerate always-section-1 policy. Automatic support references need human validation before they are used as labels (Stage 2).

`SupportIndex.claim_support()` scores a generated claim against its cited section (rank of the cited section among all sections). It needs the private raw claims, so it is ready for the next run but was not applied to the public records.

### 1c. Independent, cross-assigned judges (`sciagenteval.judges`, `run_judges.py`)

v2 used each generator as a judge of its own outputs. The new runner separates the roles. Any number of judges (an OpenAI-compatible endpoint or a local GGUF model) score every generator pair in both presentation orders over several seeds. Self-judging rows are marked, excluded from the primary validity analysis, and used only to estimate self-preference. Resumable, append-only output. Tested with deterministic mock judges; **not yet run with real judges.** This needs model weights or API access, which the v3 environment did not have.

## Stage 2 — Statistical planning

### 2a. Power (`sciagenteval.power`)

Connor's (1987) McNemar approximation, two-sided α = 0.05, 80% power. The discordance rate is borrowed from earlier runs. Exact-test simulation gives 75–80% power at these n, so **add about 10%** in practice.

| Discordance source | Δ = 2 pp | 3 pp | 5 pp | 10 pp |
|---|---:|---:|---:|---:|
| v1 vs v2 baselines (22.4% discordant) | 4,394 | 1,952 | 701 | 174 |
| Qwen vs SmolLM2 pilot (50% discordant) | 9,809 | 4,359 | 1,568 | 391 |

Minimum detectable difference: **38 pp at n = 24** (pilot discordance) and **5.9 pp at n = 500** (baseline discordance). The v2 pilot could only have detected enormous differences. Wilson ±5 pp precision for a proportion needs n = 381 at p = 0.5 and n = 245 at p = 0.8.

PubMedQA's labelled set has 1,000 items, so comparisons finer than about 5 pp need either the 211k artificially labelled PQA-A items (with a label-noise caveat) or an additional benchmark.

### 2b. Prediction-powered inference (`sciagenteval.ppi`)

Goal: estimate a rate such as "share of generated claims supported by their cited evidence" from N = 2,000 judge-scored claims plus n human-labelled claims. Simulation with a true rate of 30% and i.i.d. judge errors, 1,000 replications:

| Judge (Se / Sp) | Judge-only CI coverage | PPI++ coverage, n=50/100/200 | PPI++ half-width vs human-only, n=50 / 100 / 200 |
|---|---:|---:|---|
| Observed NLI on SciFact (0.13 / 1.00) | 0% (bias −26 pp) | 0.92 / 0.92 / 0.94 | ±12.2 vs ±12.7 · ±8.6 vs ±9.0 · ±6.1 vs ±6.3 |
| Moderate (0.80 / 0.80) | 0% (bias +8 pp) | 0.94 / 0.94 / 0.95 | ±10.4 vs ±12.7 · ±7.4 vs ±9.0 · ±5.3 vs ±6.3 |
| Strong (0.95 / 0.90) | 0% (bias +5.5 pp) | 0.92 / 0.94 / 0.94 | ±7.4 vs ±12.7 · ±5.4 vs ±9.0 · ±4.0 vs ±6.3 |

Reading: a judge-only rate is confidently wrong even for a strong judge. PPI++ restores coverage, and it saves human labels **only when the judge is informative**. With a strong judge, 50 human labels give roughly the precision of 150 human-only labels. With the current NLI model, the judge adds almost nothing. Coverage at n = 50 is slightly below nominal (CLT), so prefer n ≥ 100.

### 2c. Human annotation (`docs/ANNOTATION_PROTOCOL.md`)

A pilot annotation frame (`results/followup/annotation_frame_pilot.csv`, 48 rows, randomised order, all double-annotated) is generated without claim text. Claims are filled locally from the private records.

## Stage 3 — Decisions under evaluator uncertainty

### 3a. Evaluator-aware release gate (`sciagenteval.judge_gate`)

With judge sensitivity Se and specificity Sp, the judge-observed accuracy difference is shrunk by the factor (Se + Sp − 1). The gate corrects for this (Rogan–Gladen). It bootstraps jointly over evaluation items and the human-validation sample, and returns **PASS / HOLD / INCONCLUSIVE**. INCONCLUSIVE means the evaluator evidence is insufficient. It does not mean the model is fine.

Simulation: judge noise is layered on the **real gold-scored correctness** of the 500 v1/v2 predictions, with 200 audits per cell and a non-inferiority margin of 3 pp. The gold-label gate says PASS for the real update (+2.0 pp) and HOLD for a semi-synthetic regression (30 correct v2 answers flipped, −4.0 pp).

| Judge (Se/Sp) | Real update: naive judge gate HOLDs | Real update: aware gate PASS / INCONCLUSIVE | Regression: naive false PASS | Regression: aware false PASS |
|---|---:|---:|---:|---:|
| strong (0.95/0.90) | 44–57% | 32–45% / 55–68% | 0% | 0% |
| moderate (0.80/0.75) | 67–76% | 8–11% / 89–92% | 1–4% | 0–2% |
| weak (0.70/0.60) | 79–83% | 0% / 100% | 8–9% | 0–1% |

(Ranges are over human-validation sizes 24, 100 and 300.) With a judge in place of gold labels, the naive gate blocks a genuinely acceptable update most of the time and attributes the block to the model. The evaluator-aware gate attributes the uncertainty to the evaluator. It also lowers false passes of a real regression. Larger validation samples help only modestly here, because the 500-item evaluation set is itself the binding constraint (Stage 2a).

### 3b. Risk-controlled selective verification (`sciagenteval.selective`)

Policy: accept the evidence-aware model's answer automatically if its trigger score is at or below t; otherwise route the item to a verifier. The threshold is certified by Learn-then-Test: an exact binomial test at each point of a fixed 41-point grid, Bonferroni over the grid, δ = 0.1. This guarantees P(accepted-error rate > α) ≤ 0.1. The comparison is the uncertified "empirical" threshold. Results come from 500 random 250/250 calibration/evaluation splits of the **real 500 predictions**.

| Trigger | AUROC for errors | Certified automation (α = 0.25–0.45) | Uncertified threshold: automation / violation of α |
|---|---:|---|---|
| v2 confidence | 0.55 | **≈0%** at every α (≤1% at α = 0.45) | 6–96% / **25–68%** of splits |
| confidence + v1/v2 disagreement | 0.55 | ≈0% | 5–97% / 28–66% |
| positive control (real errors, synthetic informative score) | 0.89 | **49–84%**, violation ≤ 1% | 68–99% / 26–49% |

The baseline's confidence carries almost no information about its own errors. Its error rate is 41.8% when v1 and v2 agree and 50.0% when they disagree. The honest certified policy is therefore "verify everything", while an uncertified threshold would appear to automate up to 59% of items at α = 0.40 and breach the target in over half of deployments. The positive control shows the procedure does certify substantial automation once the trigger score is informative. **Better uncertainty signals, not better thresholds, are the bottleneck.**

### 3c. Agent trajectories (`sciagenteval.trajectory`, `docs/AGENT_TRAJECTORY_DESIGN.md`)

A typed step schema and step-level metrics (first error, propagation, recovery) for the move from single-turn QA to multi-step literature agents. Design and tests only.

## What v3 does not establish

- No new generation, judge or NLI inference was run. Stage 1c is code awaiting judges.
- Judge-noise and PPI results are simulations with independent, system-independent judge errors. Real judges can err differently per system, per label and per item difficulty, so validate per system.
- The regression scenario and the positive-control score are semi-synthetic by design.
- Section roles come from the abstracts' own structure labels, not expert evidence annotations.

## References

- Connor, R. J. (1987). Sample size for testing differences in proportions for the paired-sample design. *Biometrics* 43(1), 207–211.
- Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I., & Zrnic, T. (2023). Prediction-powered inference. *Science* 382(6671), 669–674.
- Angelopoulos, A. N., Duchi, J. C., & Zrnic, T. (2023). PPI++: Efficient prediction-powered inference. arXiv:2311.01453.
- Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., & Lei, L. (2021). Learn then test: Calibrating predictive algorithms to achieve risk control. arXiv:2110.01052.
- Rogan, W. J., & Gladen, B. (1978). Estimating prevalence from the results of a screening test. *American Journal of Epidemiology* 107(1), 71–76.
