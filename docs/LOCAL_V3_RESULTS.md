# v3 local study: results (17 Dec 2026)

Run on the maintainer's Apple-Silicon laptop with Ollama 0.40.21, under the protocol frozen in `results/local_v3/protocol.json` (model digests included). All 500 PubMedQA test items; 1,000 generations and 4,000 judge decisions, with no parse failures and no truncation. Wall-clock time was about 40 minutes. Design: [LOCAL_V3.md](LOCAL_V3.md). Public outputs: `results/local_v3/{protocol.json, judgments.jsonl, metrics.json, annotation_frame_public.csv}`. Raw generations stay private.

## 1. Answers

| | Llama-3.2-3B | Qwen2.5-3B | Majority / TF-IDF v1 / v2 (same items) |
|---|---:|---:|---:|
| Accuracy | **54.2%** (49.8–58.5) | **27.8%** (24.1–31.9) | 55.2% / 54.2% / 56.2% |
| Predictions yes / no / maybe | 284 / 70 / 146 | 119 / **1** / **380** | gold: 276 / 169 / 55 |
| Recall yes / no / maybe | 75% / 30% / 22% | 34% / **0.6%** / 78% | |
| Screen | OK | CAUTION (label-distribution gap 0.65) | |

- Paired difference Llama − Qwen: **+26.4 pp** (paired bootstrap 95% CI 21.2 to 31.6), exact McNemar p < 10⁻¹⁹. Discordant items: 173 only Llama correct, 41 only Qwen correct.
- **Neither 3B model beats the majority baseline or the v1/v2 TF-IDF classifiers.** Free-form 3B generators are not yet useful answerers on this task.
- **The "maybe" collapse seen in v2 recurs at 3B.** Qwen answered maybe on 76% of items and "no" exactly once. Llama over-uses maybe too (146 against 55 gold). Over-prediction of maybe is a model-family-independent failure mode under this prompt and deserves its own study.

## 2. Citations

| | Llama-3.2-3B | Qwen2.5-3B | Base rate of section roles |
|---|---:|---:|---:|
| Cites a RESULTS section | **86%** | 30% | 31% |
| Cites a background section | 3% | 32% | 31% |
| Distinct positions used | 8 | 7 | |
| Claim best matches the cited section (lexical) | 79% | 85% | 32% by chance |
| Accuracy when citing RESULTS / background | 57% / 6% | 35% / 24% | |

Forcing a real section number removed v2's degenerate citation policies (no constant positions). The two models then differ sharply. Llama grounds its answers in results. Qwen's claims are faithful to the section it cites, but it cites background or methods sections in 69% of cases, so it is internally consistent but often anchored on non-evidential text. Citing a results section goes with higher accuracy for both models.

## 3. Judges

| | Gemma-2-9B | Mistral-7B |
|---|---:|---:|
| Same-order repeat agreement | 98.7% | 98.8% |
| Order-swap agreement | **82.5%** | **65.5%** |
| Position A among decisive choices | 54% | **65%** (screen: CAUTION) |
| Tie / abstain | 2.7% | 0.6% |
| Pooled correct-label preference (856 decisions) | 78.3% | 79.0% |
| …when Llama is the correct one (692) | 93.6% | 94.7% |
| …when Qwen is the correct one (164) | **13.4%** | **12.8%** |
| **Balanced correct-label preference** (item-cluster 95% CI) | **53.5%** (49.6–58.0) | **53.7%** (49.7–58.4) |

Cross-judge identity agreement: 79.0% (2,000 matched decisions).

**The headline judge validity number is an artefact of base rates.** Both judges appear to pick the correct answer about 79% of the time. But Llama is the correct candidate in 81% of the pairs where exactly one answer is correct, and the judges prefer Llama almost regardless. Stratified by which model is right, their ability to pick the correct label is **indistinguishable from chance** (balanced 53–54%, CIs include 50%). `judges.analyse` now reports the stratified and balanced rates alongside the pooled one.

**What the judges do track is citation grounding.** When both models gave the same answer, Gemma preferred the candidate citing a results section in 92% of cases where only Llama did, and in 100% (16/16) of cases where only Qwen did. Mistral shows the same direction more weakly, with a stronger position bias. In the 41 items where only Qwen was right, 34 had gold "maybe": Qwen's near-constant maybe happened to be right, while Llama gave a decisive, results-grounded answer. Seen this way, the judges are rewarding evidence use, as their rubric asks, rather than the gold label. The two are different constructs, and the pooled metric hides that.

## 4. What this establishes, and what it does not

- Established: on 500 items with stronger, cross-family models, (a) maybe-collapse persists, (b) structured citation is measurable and differs strongly between models, and (c) LLM-judge "accuracy" against answer labels can be almost entirely a stronger-model preference. The degeneracy screen and stratified metrics catch these; pooled metrics do not.
- Not established: whether Llama's claims are actually supported. Lexical claim-to-section matching is not entailment. The next step is human labels on `annotation_frame` (200 claims, 30% double-annotated) under `docs/ANNOTATION_PROTOCOL.md`, then PPI estimates of supported-claim rates and per-generator judge validity.
- Single prompt, single decoding setting (temperature 0), 3B generators, two judges. Maybe over-prediction may be prompt-sensitive; a prompt-variation study is the natural follow-up.
