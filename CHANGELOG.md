# Changelog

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
