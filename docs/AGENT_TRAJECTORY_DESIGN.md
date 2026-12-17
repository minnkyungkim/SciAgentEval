# Design: evaluating multi-step scientific agent trajectories (v3 draft)

**Status.** Design and schema only (`sciagenteval.trajectory`, tested on toy data). No agent has been run.

## Why

SciAgentEval so far scores single-turn QA over supplied evidence. A scientific agent searches, reads, extracts and reasons over several steps, and a final-answer score cannot tell *where* it went wrong or whether an early mistake was later caught. The v1–v3 findings carry over directly: evaluator validity, degenerate behaviour and decision rules under uncertainty all become per-step questions.

## Questions

1. **Localisation.** At which step type does the first error occur (search, read, extract, reason)?
2. **Propagation.** Given an early step error, how often is the final answer wrong? How often does the agent recover?
3. **Evaluator validity per step.** Do step-level judges agree with humans equally across step types? (Extraction errors such as a misread number are easier to verify than reasoning errors.)
4. **Selective verification over steps.** Which steps should be verified to bound final-answer risk at the lowest verification cost? (This extends `sciagenteval.selective` from items to steps.)

## Data and tasks (candidates)

- LAB-Bench LitQA2 (FutureHouse): literature questions that need retrieval beyond the abstract.
- PubMedQA items converted to open retrieval: the agent must find the abstract itself (gold PMID known), so search-step correctness is checkable.
- SciFact claims with open retrieval over the SciFact corpus: retrieval and verdict both have gold labels.

## Schema

`Trajectory(task_id, system, steps[], final_correct)`, where each `Step` has a type (plan, search, read, extract, tool_call, reason, answer), a content hash (raw text stays private), the evidence IDs it touched, and an optional verdict (correct, error, unverifiable) with an error type.

## Metrics (implemented in `trajectory.summarise`)

- share of trajectories with any step error
- propagation rate: P(final wrong | some step error)
- recovery rate: P(final right | some step error)
- final error without any marked step error (shows missed step errors or unmarked failure modes)
- relative position and step type of the first error

## Planned protocol

1. Fix tasks, agent scaffolds and tool budget; freeze the protocol and hashes (as in v2).
2. Run at least two agent systems; log full traces.
3. Step labels: humans on a random subset (Stage 2 protocol extended to steps); an independent judge on all steps; validate the judge per step type; estimate step-error rates with PPI++.
4. Report final accuracy with paired intervals sized by `sciagenteval.power`. Use the evaluator-aware gate for any system-comparison decision.
5. Screen trajectories with `sciagenteval.diagnostics` (for example, constant tool choice or always stopping after one search) before reading any score.
