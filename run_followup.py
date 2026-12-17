#!/usr/bin/env python
# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). Rights and attribution: see NOTICE.md.
"""v3 follow-up analyses on published artifacts (no new model inference).

Stage 1  measurement validity: degenerate-output diagnostics, citation policy baselines
Stage 2  statistical planning: power / sample size, prediction-powered inference simulation,
         human-annotation sample frame
Stage 3  decisions: evaluator-aware release gate, risk-controlled selective verification

Requires data/ori_pqal.json (fetched and hash-checked automatically) for the
citation analysis. Writes results/followup/*.json and a figure.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from sciagenteval import citation, diagnostics, judge_gate, power, ppi, selective
from sciagenteval.data import fetch, read_jsonl, write_json

R, X, OUT = ROOT / "results", ROOT / "results" / "llm_extension", ROOT / "results" / "followup"
SEED = 20261217
LABELS = ["yes", "no", "maybe"]


# ---------------------------------------------------------------- Stage 1
def stage1_degeneracy() -> dict:
    gen = read_jsonl(X / "generation_public.jsonl")
    preds = read_jsonl(R / "predictions.jsonl")
    nli_sf = read_jsonl(X / "nli_scifact.jsonl")
    nli_gen = read_jsonl(X / "nli_generated.jsonl")
    out = {"thresholds": diagnostics.DEFAULT_THRESHOLDS, "systems": {}}
    s = out["systems"]
    for m in ("qwen", "smol"):
        rows = [r for r in gen if r["model"] == m]
        s[f"generator:{m}:answer"] = diagnostics.diagnose([r["answer"] for r in rows], LABELS,
                                                          gold=[r["gold"] for r in rows])
        # citation 0 = "unavailable"; citation entropy is not required to be high (one section can be right)
        s[f"generator:{m}:citation"] = diagnostics.diagnose([r["citation"] for r in rows], None, abstain=[0],
                                                            check_entropy=False)
    for j in ("qwen", "smol"):
        rows = read_jsonl(X / f"pair_{j}.jsonl")
        d = diagnostics.diagnose([r["choice"] for r in rows], ["A", "B", "T", "U"], abstain=["U"])
        d["position"] = diagnostics.position_profile([r["choice"] for r in rows])
        s[f"pair_judge:{j}"] = d
    legacy = read_jsonl(R / "judge_interactive.jsonl")
    d = diagnostics.diagnose([r["choice"] for r in legacy], ["A", "B"], abstain=["abstain", "U"])
    d["position"] = diagnostics.position_profile([r["choice"] for r in legacy])
    s["interactive_judge:chatgpt_v1"] = d
    # For NLI, U (not enough info) is a real class, so it is compared with the gold distribution instead
    s["nli:scifact"] = diagnostics.diagnose([r["prediction"] for r in nli_sf], ["S", "C", "U"],
                                            gold=[r["gold"] for r in nli_sf])
    s["nli:generated_claims"] = diagnostics.diagnose([r["prediction"] for r in nli_gen], ["S", "C", "U"])
    for sys_ in ("majority", "question_only_v1", "evidence_aware_v2"):
        rows = [r for r in preds if r["system"] == sys_]
        s[f"baseline:{sys_}:answer"] = diagnostics.diagnose([r["answer"] for r in rows], LABELS,
                                                            gold=[r["gold"] for r in rows])
    out["uninterpretable"] = sorted(k for k, v in s.items() if v["verdict"] == "UNINTERPRETABLE")
    out["caution"] = sorted(k for k, v in s.items() if v["verdict"] == "CAUTION")
    out["note"] = ("Screening rules, not tests. 'UNINTERPRETABLE' means a score computed on these outputs "
                   "describes a constant or abstaining policy, not model competence or judge validity.")
    return out


def stage1_citation(raw: dict) -> dict:
    gen = read_jsonl(X / "generation_public.jsonl")
    preds = read_jsonl(R / "predictions.jsonl")
    test_ids = sorted({r["pmid"] for r in preds})
    pilot_ids = sorted({r["pmid"] for r in gen})
    corpus = [t for row in raw.values() for t in (*row["CONTEXTS"], row["LONG_ANSWER"])]
    idx = citation.SupportIndex(corpus)

    def frame(ids):
        secs = [raw[i]["CONTEXTS"] for i in ids]
        roles = [[citation.section_role(l) for l in raw[i]["LABELS"]] for i in ids]
        silver = [idx.silver_section(raw[i]["LONG_ANSWER"], raw[i]["CONTEXTS"]) for i in ids]
        return secs, roles, silver, [len(s) for s in secs]

    res = {"silver_reference": "section with highest TF-IDF cosine to the held-out author conclusion (LONG_ANSWER); "
                               "evaluation-only proxy, not expert evidence annotation"}
    for name, ids in (("pilot_24", pilot_ids), ("test_500", test_ids)):
        secs, roles, silver, ns = frame(ids)
        rng = np.random.default_rng(SEED)
        pol = {
            "always_first_section": [0] * len(ids),
            "always_last_section": [n - 1 for n in ns],
            "uniform_random_expectation": None,
            "oracle_results_role_first": [next((k for k, r in enumerate(rr) if r == "results"), n - 1)
                                          for rr, n in zip(roles, ns)],
        }
        by_pmid = {(r["system"], r["pmid"]): r for r in preds}
        pol["tfidf_question_retriever_v1v2"] = [by_pmid[("evidence_aware_v2", i)]["citation_index"] for i in ids]
        if name == "pilot_24":
            g = {(r["model"], r["pmid"]): r for r in gen}
            pol["smollm2_generated"] = [g[("smol", i)]["citation"] - 1 for i in ids]  # 1-based -> 0-based
            pol["qwen_generated"] = [g[("qwen", i)]["citation"] - 1 for i in ids]
        table = {}
        for k, v in pol.items():
            table[k] = (citation.random_policy_expectation(silver, roles, ns) if v is None
                        else citation.policy_scores(v, silver, roles, ns))
        res[name] = {"n_items": len(ids), "mean_sections": float(np.mean(ns)),
                     "share_first_section_background_role": float(np.mean([rr[0] == "background" for rr in roles])),
                     "policies": table}
    res["interpretation"] = ("Every fixed or random policy is 100% structurally valid, so structural validity cannot "
                             "distinguish grounded from ungrounded citation. Section role and position diversity do. "
                             "Caution: the lexical silver reference (similarity to the author conclusion) itself favours "
                             "the first, background/objective section, so it rewards the same fixed policy; it should "
                             "not be used as a support label without human validation.")
    for name in ("pilot_24", "test_500"):
        secs, roles, silver, ns = frame(pilot_ids if name == "pilot_24" else test_ids)
        res[name]["share_silver_is_first_section"] = float(np.mean([s_ == 0 for s_ in silver]))
    return res


# ---------------------------------------------------------------- Stage 2
def stage2_power() -> dict:
    m = json.loads((R / "metrics.json").read_text())["paired_v2_minus_v1"]
    disc500 = (m["regressions"] + m["recoveries"]) / 500
    gen = read_jsonl(X / "generation_public.jsonl")
    g = {(r["model"], r["pmid"]): r["answer"] == r["gold"] for r in gen}
    ids = sorted({p for _, p in g})
    disc24 = float(np.mean([g[("qwen", i)] != g[("smol", i)] for i in ids]))
    rows = []
    for label, disc in (("v1_vs_v2_baselines_500", disc500), ("qwen_vs_smol_pilot_24", disc24)):
        for d in (0.02, 0.03, 0.05, 0.10):
            if d < disc:
                n = power.mcnemar_n(disc, d)
                rows.append({"source_discordance": label, "discordance": disc, "delta": d, "n_required_80pct": n,
                             "simulated_power_exact_mcnemar": power.mcnemar_power_sim(n, disc, d, reps=3000)})
    return {
        "method": "Connor (1987) McNemar sample size, two-sided alpha 0.05, power 0.80; exact-test simulation check",
        "paired_comparison": rows,
        "minimum_detectable_delta": {
            "n24_disc_pilot": power.detectable_delta(24, disc24),
            "n500_disc_baselines": power.detectable_delta(500, disc500),
        },
        "proportion_precision_wilson": [
            {"p": p, "half_width": h, "n_required": power.wilson_n(p, h)}
            for p in (0.5, 0.8) for h in (0.10, 0.05, 0.03)],
        "note": "Discordance rates are borrowed from earlier runs; a new model pair may differ. Fix n before scoring.",
    }


def stage2_ppi() -> dict:
    sf = read_jsonl(X / "nli_scifact.jsonl")
    y = np.array([r["gold"] == "S" for r in sf]); f = np.array([r["prediction"] == "S" for r in sf])
    se, sp = judge_gate.sens_spec(y, f)
    judges = {"observed_nli_on_scifact_binarised": (max(se, 0.05), sp), "moderate_judge": (0.80, 0.80),
              "strong_judge": (0.95, 0.90)}
    sims = []
    for jname, (s, p) in judges.items():
        for n in (50, 100, 200):
            sims.append({"judge": jname, "sensitivity": s, "specificity": p, "true_rate": 0.3, "n_human": n,
                         "N_judge_only": 2000, **ppi.simulate(0.3, s, p, n, 2000, reps=1000)})
    return {"observed_nli_binarised_supported": {"sensitivity": se, "specificity": sp, "n": len(sf)},
            "simulations": sims,
            "note": "Synthetic labels with i.i.d. judge errors, true rate 0.3; coverage target 0.95. The naive judge mean "
                    "is biased whenever Se*p + (1-Sp)*(1-p) != p; PPI restores coverage, and narrows the interval "
                    "relative to human labels alone only when the judge is informative."}


def stage2_annotation_frame() -> dict:
    gen = read_jsonl(X / "generation_public.jsonl")
    rows = [{"item_id": f"{r['pmid']}:{r['model']}", "pmid": r["pmid"], "generator": r["model"],
             "cited_section_1based": r["citation"], "claim_sha256": r["claim_sha256"],
             "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{r['pmid']}/",
             "claim_text": "", "annotator_id": "", "claim_checkable": "", "support_label": "",
             "citation_supports_claim": "", "answer_supported_by_evidence": "", "notes": ""}
            for r in gen if r["parse_valid"]]
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(rows))
    rows = [rows[i] for i in order]
    for k, r in enumerate(rows):
        r["double_annotate"] = "yes"  # pilot: everything double-annotated to estimate agreement
        r["presentation_order"] = k + 1
    path = OUT / "annotation_frame_pilot.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return {"path": str(path.relative_to(ROOT)), "n_rows": len(rows),
            "claim_text": "left blank in the public file; fill locally from the private generation records",
            "protocol": "docs/ANNOTATION_PROTOCOL.md"}


# ---------------------------------------------------------------- Stage 3
def _correctness():
    preds = read_jsonl(R / "predictions.jsonl")
    ids = sorted({r["pmid"] for r in preds})
    by = {(r["system"], r["pmid"]): r for r in preds}
    c1 = np.array([by[("question_only_v1", i)]["correct"] for i in ids])
    c2 = np.array([by[("evidence_aware_v2", i)]["correct"] for i in ids])
    return ids, by, c1, c2


def stage3_gate() -> dict:
    ids, _, c1, c2 = _correctness()
    rng = np.random.default_rng(SEED)
    # Semi-synthetic regression: flip 30 v2-correct items to wrong (true delta -4 pp vs v1)
    c2_reg = c2.copy()
    flip = rng.choice(np.where(c2)[0], 30, replace=False)
    c2_reg[flip] = False
    scenarios = {"real_v2_vs_v1": (c1, c2), "semi_synthetic_regression": (c1, c2_reg)}
    judges = {"strong": (0.95, 0.90), "moderate": (0.80, 0.75), "weak": (0.70, 0.60)}
    reps = 200
    rows = []
    for sname, (old, new) in scenarios.items():
        true_delta = float(new.mean() - old.mean())
        for jname, (se, sp) in judges.items():
            for m in (24, 100, 300):
                verdicts, naive = [], []
                for r in range(reps):
                    def judge(c):
                        u = rng.random(len(c))
                        return np.where(c, u < se, u >= sp)
                    f_old, f_new = judge(old), judge(new)
                    # validation sample: human labels drawn from the evaluation pool (both systems)
                    pool = np.concatenate([old, new])
                    pick = rng.choice(len(pool), m, replace=False)
                    y_h = pool[pick]
                    f_h = np.where(y_h, rng.random(m) < se, rng.random(m) >= sp)
                    verdicts.append(judge_gate.gate(f_old, f_new, y_h, f_h, nboot=800, seed=int(rng.integers(1e9)))["verdict"])
                    naive.append(judge_gate.naive_gate(f_old, f_new, nboot=800, seed=int(rng.integers(1e9))))
                rows.append({"scenario": sname, "true_delta": true_delta, "judge": jname, "sensitivity": se,
                             "specificity": sp, "n_validation": m, "reps": reps,
                             "aware_gate": {v: verdicts.count(v) / reps for v in ("PASS", "HOLD", "INCONCLUSIVE")},
                             "naive_judge_gate": {v: naive.count(v) / reps for v in ("PASS", "HOLD")}})
    gold = {s: judge_gate.naive_gate(o, n) for s, (o, n) in scenarios.items()}
    return {"margin": 0.03, "gold_label_gate_accuracy_noninferiority": gold, "results": rows,
            "note": ("Judge noise is simulated on top of real gold-scored correctness of the 500 test predictions. "
                     "The regression scenario flips 30 correct v2 answers to incorrect (semi-synthetic). "
                     "Only the accuracy non-inferiority check is modelled here.")}


def _auroc(score: np.ndarray, wrong: np.ndarray) -> float:
    from scipy.stats import rankdata
    r = rankdata(score)
    n1, n0 = wrong.sum(), (~wrong).sum()
    return float((r[wrong].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def stage3_selective() -> dict:
    ids, by, c1, c2 = _correctness()
    p2 = np.array([[by[("evidence_aware_v2", i)]["probabilities"][l] for l in LABELS] for i in ids])
    a1 = np.array([by[("question_only_v1", i)]["answer"] for i in ids])
    a2 = np.array([by[("evidence_aware_v2", i)]["answer"] for i in ids])
    wrong = ~c2
    triggers = {"confidence": 1 - p2.max(1),
                "confidence_plus_disagreement": (1 - p2.max(1)) + (a1 != a2).astype(float)}
    # Positive control: same real error labels, synthetic informative trigger (AUROC ~0.9), to show the
    # procedure certifies automation when the score carries signal.
    rng = np.random.default_rng(SEED)
    triggers["positive_control_synthetic_score"] = np.where(wrong, rng.beta(4, 2, len(wrong)), rng.beta(2, 4, len(wrong)))
    grid = np.linspace(0.0, 1.0, 41)  # fixed before calibration
    rows = []
    for tname, score in triggers.items():
        for alpha in (0.25, 0.30, 0.35, 0.40, 0.45):
            for vacc in (0.95, 0.80):
                rows.append({"trigger": tname, **selective.repeated_splits(score, wrong, alpha, grid, delta=0.1,
                                                                           verifier_accuracy=vacc, reps=500)})
    base = {"model_accuracy_no_verification": float(c2.mean()),
            "disagreement_rate_v1_v2": float((a1 != a2).mean()),
            "error_rate_when_disagree": float(wrong[a1 != a2].mean()),
            "error_rate_when_agree": float(wrong[a1 == a2].mean()),
            "auroc_error_detection": {k: _auroc(v, wrong) for k, v in triggers.items()}}
    return {"system": "evidence_aware_v2", "n": len(ids), "grid": "41 points on [0,1], fixed in advance",
            "baseline": base, "results": rows,
            "note": ("Real gold-scored predictions; verifier accuracy is an assumed parameter. 'ltt' certifies "
                     "accepted-error <= alpha with probability >= 0.9; 'empirical' has no guarantee. The positive "
                     "control uses the real error labels with a synthetic informative score.")}


def figure(d1, d2p, d3g, d3s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid_c = "#1f2933", "#6b7280", "#e5e7eb"
    c_main, c_alt, c_warn, c_neutral = "#2563eb", "#d97706", "#b91c1c", "#9ca3af"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted,
                         "ytick.color": muted, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))

    # A: citation policies on pilot
    pol = d1["pilot_24"]["policies"]
    names = ["smollm2_generated", "always_first_section", "uniform_random_expectation", "always_last_section",
             "tfidf_question_retriever_v1v2", "oracle_results_role_first"]
    pretty = ["SmolLM2 (generated)", "Always §1", "Uniform random", "Always last §", "TF-IDF retriever", "First RESULTS §"]
    y = np.arange(len(names))
    a = ax[0, 0]
    a.barh(y + 0.2, [pol[n]["structural_validity"] for n in names], 0.4, color=c_neutral, label="Structural validity")
    a.barh(y - 0.2, [pol[n]["cites_results_role"] for n in names], 0.4, color=c_main, label="Cites a RESULTS section")
    a.set_yticks(y, pretty); a.invert_yaxis(); a.set_xlim(0, 1.05); a.xaxis.grid(True, color=grid_c); a.set_axisbelow(True)
    a.set_title("A  Citation policies, pilot items (n=24)", loc="left", color=ink, fontsize=10)
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)

    # B: PPI coverage vs width
    b = ax[0, 1]
    sims = [s for s in d2p["simulations"] if s["judge"] == "moderate_judge"]
    ns = [s["n_human"] for s in sims]
    for key, col, lab in (("classical", c_neutral, "Human labels only"), ("naive_judge", c_warn, "Judge only (naive)"),
                          ("ppi_pp", c_main, "PPI++")):
        b.plot(ns, [s[key]["coverage"] for s in sims], marker="o", color=col, label=lab)
    b.axhline(0.95, color=muted, lw=0.8, ls="--"); b.set_ylim(0, 1.02)
    b.set_xlabel("Human-labelled items (N judge-only = 2000)"); b.set_ylabel("95% CI coverage")
    b.set_title("B  Estimating a 30% rate with a judge (Se = Sp = 0.80)", loc="left", color=ink, fontsize=10)
    b.yaxis.grid(True, color=grid_c); b.legend(frameon=False, loc="center right")
    for s, n in zip(sims, ns):
        b.annotate(f"CI ±{s['ppi_pp']['mean_width']/2*100:.1f}pp\n(human only ±{s['classical']['mean_width']/2*100:.1f}pp)",
                   (n, s["ppi_pp"]["coverage"]), textcoords="offset points", xytext=(0, -30), ha="center",
                   fontsize=7, color=muted)

    # C: gate verdicts when the new model is truly non-inferior (gold-label gate: PASS)
    c = ax[1, 0]
    rows = [r for r in d3g["results"] if r["scenario"] == "real_v2_vs_v1"]
    labels = [f"{r['judge']}\n{r['n_validation']}" for r in rows]
    x = np.arange(len(rows))
    c.bar(x - 0.2, [r["naive_judge_gate"]["HOLD"] for r in rows], 0.4, color=c_warn,
          label="Naive judge gate: HOLD (blames the model)")
    bottom = np.zeros(len(rows))
    for v, col in (("PASS", c_main), ("INCONCLUSIVE", c_neutral), ("HOLD", c_alt)):
        vals = np.array([r["aware_gate"][v] for r in rows])
        c.bar(x + 0.2, vals, 0.4, bottom=bottom, color=col, label=f"Evaluator-aware: {v}")
        bottom += vals
    c.set_xticks(x, labels, fontsize=7); c.set_ylim(0, 1.02); c.set_ylabel("Share of 200 simulated audits")
    c.set_title("C  Gate verdicts on a truly non-inferior update", loc="left", color=ink, fontsize=10)
    c.set_xlabel("Judge quality / human-validation sample size")
    c.yaxis.grid(True, color=grid_c); c.set_axisbelow(True); c.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))

    # D: selective verification
    d = ax[1, 1]
    auc = d3s["baseline"]["auroc_error_detection"]
    for trig, col, lab in (("confidence", c_main, "v2 confidence"),
                           ("positive_control_synthetic_score", c_alt, "positive control")):
        rs = [r for r in d3s["results"] if r["trigger"] == trig and r["verifier_accuracy"] == 0.95]
        d.plot([r["alpha"] for r in rs], [r["ltt"]["mean_coverage"] for r in rs], marker="o", color=col,
               label=f"Certified coverage · {lab} (AUROC {auc[trig]:.2f})")
        d.plot([r["alpha"] for r in rs], [r["empirical"]["violation_rate"] for r in rs], marker="x", ls=":", color=col,
               label=f"Uncertified threshold: violation rate · {lab}")
        d.plot([r["alpha"] for r in rs], [r["ltt"]["violation_rate"] for r in rs], ls="-", lw=0.8, color=col, alpha=0.5)
    d.axhline(0.1, color=c_warn, lw=0.8, ls="--")
    d.text(0.25, 0.115, "δ = 0.10 (allowed violation rate)", color=c_warn, fontsize=7)
    d.axvline(1 - d3s["baseline"]["model_accuracy_no_verification"], color=muted, lw=0.8, ls="--")
    d.text(1 - d3s["baseline"]["model_accuracy_no_verification"] - 0.003, 0.95, "model error rate",
           color=muted, fontsize=7, ha="right", va="top")
    d.set_xlabel("Target accepted-error rate α"); d.set_ylabel("Automation coverage / violation rate")
    d.set_ylim(0, 1.0); d.yaxis.grid(True, color=grid_c)
    d.set_xticks([0.25, 0.30, 0.35, 0.40, 0.45])
    d.set_title("D  Selective verification, 500 real predictions", loc="left", color=ink, fontsize=10)
    d.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
    fig.tight_layout()
    path = R / "figures" / "followup_v3.png"
    fig.savefig(path, dpi=160)
    return path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "config.json").read_text())
    fetch(ROOT / "data" / "ori_pqal.json", cfg["data_sha256"])
    raw = json.loads((ROOT / "data" / "ori_pqal.json").read_text())
    d1a = stage1_degeneracy(); write_json(OUT / "stage1_degeneracy.json", d1a)
    d1b = stage1_citation(raw); write_json(OUT / "stage1_citation.json", d1b)
    d2a = stage2_power(); write_json(OUT / "stage2_power.json", d2a)
    d2b = stage2_ppi(); write_json(OUT / "stage2_ppi_simulation.json", d2b)
    d2c = stage2_annotation_frame(); write_json(OUT / "stage2_annotation_frame.json", d2c)
    d3a = stage3_gate(); write_json(OUT / "stage3_evaluator_aware_gate.json", d3a)
    d3b = stage3_selective(); write_json(OUT / "stage3_selective_verification.json", d3b)
    print("figure:", figure(d1b, d2b, d3a, d3b))
    print("uninterpretable:", d1a["uninterpretable"]); print("caution:", d1a["caution"])


if __name__ == "__main__":
    main()
