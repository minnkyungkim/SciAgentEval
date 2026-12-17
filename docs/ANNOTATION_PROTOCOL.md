# Human annotation protocol for generated claims (v3 draft)

**Purpose.** Provide the human labels that v2 lacked, so that (a) the judge and NLI evaluators can be validated (sensitivity, specificity, per-system error rates), and (b) claim-support rates can be estimated with prediction-powered inference (`sciagenteval.ppi`).

**Status.** Protocol and pilot sample frame only; no annotation has been performed yet.

## Unit and sample

- Unit: one generated record = (PubMedQA item, generator, answer, cited section, claim).
- Pilot frame: `results/followup/annotation_frame_pilot.csv`, 48 rows (24 items × 2 generators), randomised presentation order, all rows double-annotated. Claim text is blank in the public file; fill it locally from the private generation records (`*.private.jsonl`, never committed).
- Main study (after new generations): sample uniformly at random from the judge-scored pool, stratified by generator. Use n ≥ 100 per generator for PPI (Stage 2b); double-annotate at least 30% for agreement.

## Annotators

Two annotators with biomedical or life-science reading experience; a third adjudicates disagreements. Annotators see the question, all numbered evidence sections and one record at a time. They do **not** see the gold PubMedQA label, the generator identity or any judge/NLI output.

## Labels (in order)

1. `claim_checkable`: yes / no. "No" if the claim is not a factual statement (empty, a restatement of the question, or a hedge with no content). If no, skip 2–3.
2. `support_label` (against **all** evidence sections): SUPPORTED / CONTRADICTED / NOT_ENOUGH_INFO.
   - SUPPORTED: every factual element of the claim is stated or directly entailed by the evidence. Numbers must match.
   - CONTRADICTED: at least one element conflicts with the evidence.
   - NOT_ENOUGH_INFO: neither of the above; includes plausible but unstated claims and causal claims made from associational evidence.
3. `citation_supports_claim` (against the **cited section only**): yes / partly / no / invalid-citation.
4. `answer_supported_by_evidence`: is the yes/no/maybe answer a defensible reading of the evidence? yes / no / unsure. This is separate from the PubMedQA gold label, which annotates the question, not the response.

## Quality control

- Calibration round: 10 shared practice items (not in the analysis set) with discussion before the pilot.
- Agreement: Cohen's κ and raw agreement per label, reported with item-bootstrap intervals; target κ ≥ 0.6 on `support_label` before scaling up. If not reached, revise the guideline and re-run a new calibration round. Do not relabel analysed items.
- Adjudicated labels are the reference; both raw labels are kept.
- Record time per item, and the annotator's free-text note for every CONTRADICTED and NOT_ENOUGH_INFO.

## Analysis plan (fixed before labelling)

- Evaluator validity: per evaluator (each judge, NLI) and **per generator**, sensitivity and specificity for SUPPORTED vs not, with Wilson intervals. A per-generator difference of more than 10 pp invalidates the system-independent error assumption used by `judge_gate`.
- Prevalence: share of SUPPORTED claims per generator via PPI++ (judge-scored pool + human sample), alongside the classical human-only estimate.
- Citation grounding: share of `citation_supports_claim = yes`, compared with the fixed-position and random baselines of `results/followup/stage1_citation.json`.

## Filling claim text locally (not committed)

```python
import csv, json
gen = {(r["pmid"], r["model"]): r for r in map(json.loads, open("results/llm_extension/generation.private.jsonl"))}
rows = list(csv.DictReader(open("results/followup/annotation_frame_pilot.csv")))
for r in rows:
    r["claim_text"] = gen[(r["pmid"], r["generator"])]["claim"]
with open("results/followup/annotation_frame_pilot.private.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
```

Adjust the private file name to the one your v2 run produced.
