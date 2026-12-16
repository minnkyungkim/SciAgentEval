# Version 2: local open-weight CPU pilot

**Project owner and maintainer:** Minnkyung Kim. The software, inference runs, and documentation were developed with ChatGPT assistance. See NOTICE and CITATION.

## Frozen protocol and scope

The existing 500-item reference experiment is retained unchanged. The extension is a deliberately small CPU feasibility pilot: 24 fixed held-out PubMedQA questions (8 per true class) and 24 fixed SciFact development claims (8 per relation; one unambiguous annotated abstract or one cited abstract for NEI, with distinct document IDs). The protocol was frozen locally before inference; this is NOT an externally timestamped preregistration. No item replacement, no model/prompt tuning on results, and no imputation. All generated labels are counted, invalid outputs as incorrect; pair judging includes both parse-valid outputs even if the citation is invalid. Gold labels are not provided in the model prompts. All QA models see the same evidence sections, excluding the answer/conclusion metadata. Both generators also judge the same anonymized pair, a deliberate resource-limited audit, not a fully independent judge experiment.

The full proposed protocol includes optional generative semantic judgments. Before judge or NLI results were examined, measured CPU latency motivated `execution_scope.json`: preserve all generation and all pairwise 2-order × 2-seed judgments; use independently trained NLI for the semantic stage. The optional *generative* semantic comparison was deferred. The original frozen protocol is unchanged. All final scope metrics are generated from recorded inference; the previous interactive judge audit is a separate experiment.

- Two distinct small CPU LLMs (Qwen2.5 0.5B Q4_K_M, SmolLM2 360M Q8_0); constrained JSON, temperature 0, seed 20261216, context 4096.
- Each judge sees every eligible pair twice per orientation, with seeds 1103 and 2909, temperature 0.2, A/B/tie/unjudgeable constrained output. Orientations are mapped back to candidate identity. Item and orientation order randomized; consecutive repeats share identical prompt prefix KV cache, not prior answer tokens.
- Correct-preference denominator: only pairs with exactly one gold-answer-correct candidate; tie/unjudgeable/invalid not counted correct. This is an answer-label proxy, NOT a gold human quality ranking; the judge rubric also asks for evidence.
- Same-order test–retest and swapped-order agreement compare identities (including tie/abstain), while between-judge agreement and descriptive Cohen's kappa quantify consistency. Always report repeat count and *independent item* count. A deterministic constant choice can show high repeat agreement without validity. Position A and same-family preference are descriptive and not proof of causal bias.
- Independent NLI uses cross-encoder/nli-MiniLM2-L6-H768, quantized AVX2 ONNX, trained on general SNLI/MultiNLI per model card; fixed argmax, 512-token maximum, evidence-side truncation, no threshold tuning. SciFact gold labels provide one out-of-domain validity check. For generated claims, evaluate only a valid numbered cited section; record unsupported, contradicted, and uncertain independently of the QA label. These are model predictions, not expert-confirmed hallucination rates.
- 95% nominal Wilson and stratified bootstrap intervals; 4,000 stratified paired resamples for accuracy differences, item-cluster bootstrap for repeated judgments. Exact McNemar test with no multiple-comparison correction; no generalization to normal label prevalence or to larger models, clinical use or long-horizon agents. Small-cluster bootstrap intervals can be unstable or degenerate; interpret descriptively.

## Sources and artifact retrieval

Run from package root. Python 3.12, x86-64 CPU, around 1 GB model files plus data/runtime. The CPU build can take hours if a binary wheel is unavailable. Install a compatible llama-cpp-python wheel/build; ONNX artifact requires AVX2. Hardware/build variations may affect exact logits and sampled outputs.

```sh
python -m pip install -r requirements.txt
python -m pip install -r requirements-llm.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python run_eval.py run
mkdir -p ../model_cache/nli-minilm data/scifact_private
curl -fL 'https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz' -o data/scifact_private/data.tar.gz
tar -xzf data/scifact_private/data.tar.gz -C data/scifact_private
curl -fL 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf' -o ../model_cache/qwen-0.5b-q4km.gguf
curl -fL 'https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/593b5a2e04c8f3e4ee880263f93e0bd2901ad47f/smollm2-360m-instruct-q8_0.gguf' -o ../model_cache/smollm2-360m-q8.gguf
NLI='https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768/resolve/b95119ce93d3e065de6214e38cd4a97b0f2f2c6d'
curl -fL "$NLI/config.json" -o ../model_cache/nli-minilm/config.json
curl -fL "$NLI/tokenizer.json" -o ../model_cache/nli-minilm/tokenizer.json
curl -fL "$NLI/onnx/model_quint8_avx2.onnx" -o ../model_cache/nli-minilm/model.onnx
```

Verify dataset archive and weight hashes before running; see `results/llm_extension/{protocol,model_qwen,model_smol,model_nli,artifact_integrity}.json`. The runners verify pinned model checksums; the QA prompt hashes are checked on each item. See `data/README.md` for PubMedQA retrieval. Do not commit weights, downloaded datasets, or private generated text.

## Reanalyse the published reference outputs without running models

After installing baseline requirements:

```sh
python run_llm_extension.py analyse
python run_semantic_nli.py analyse
```

The reference output tables use `results/llm_extension/generation_public.jsonl` (labels, parse and citation flags, hashes, runtime); paired judge JSONL files contain answer choices, not full candidate claims; NLI JSONL contains logits, labels and hashes. All original claims are omitted from public source; reproducing judge prompts from scratch requires regenerating candidates or privately retaining raw generation logs. Both report PDFs and their sources are intentionally omitted.

## Rerun inference from scratch

Make a separate working copy of the reference package; retain protocol and model manifests, but archive/remove `generation_*.jsonl`, `pair_*.jsonl`, and `nli_*.jsonl` (not protocol/metrics JSON) from results/llm_extension before rerun. No need to invoke prepare, which refuses to replace the frozen protocol. Each generator and judge supports resume from completed row logs. Do NOT mix runs after changing model, prompt, or runtime. For comparison with archived outputs, first check row keys and hashes.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python run_llm_extension.py generate --model qwen
python run_llm_extension.py generate --model smol
python run_llm_extension.py judge --model qwen --stage remaining
python run_llm_extension.py judge --model smol --stage remaining
python run_llm_extension.py analyse
python run_semantic_nli.py scifact
python run_semantic_nli.py generated
python run_semantic_nli.py analyse
python -m unittest discover -s tests -v
```

To run the optional expanded generative semantic assessment (not part of v2 core results), use `judge --stage all` for both models; then reanalyse. This is a separate extension and must be distinguished from reference results.

### References

1. Jin et al., PubMedQA (EMNLP-IJCNLP, 2019), https://aclanthology.org/D19-1259/
2. Wadden et al., Fact or Fiction: Verifying Scientific Claims (EMNLP, 2020), https://aclanthology.org/2020.emnlp-main.609/ — SciFact.
3. Zheng et al., Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena (NeurIPS, 2023), https://arxiv.org/abs/2306.05685
4. Model cards: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF ; https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF ; https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768
