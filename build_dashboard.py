#!/usr/bin/env python3
"""Build an offline and Pages-ready dashboard from public recorded artifacts only.

No model calls, downloads, credentials, raw abstracts, or raw candidate claims.
The HTML and docs/index.html are byte-identical. --check detects stale builds.
"""
from pathlib import Path
from string import Template
import argparse, base64, csv, html, json
ROOT=Path(__file__).resolve().parent
R=ROOT/"results"; X=R/"llm_extension"; D=ROOT/"dashboard"
def read(path):return json.loads(path.read_text())
def rows(path):return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
def esc(x):return html.escape(str(x),quote=True)
def pct(x):return f"{100*x:.1f}%"
def f3(x):return f"{x:.3f}"
def pp(x):return f"{x*100:+.1f} pp"
def interval(x,p= pct):return f"[{p(x[0])}, {p(x[1])}]"
def ratio(x):return f"{x['correct']}/{x['n']} ({pct(x['estimate'])})"
def panel(title,body):return f'<article class="panel"><h3>{esc(title)}</h3>{body}</article>'
def note(x):return f'<p class="note">{esc(x)}</p>'
def para(x):return f'<p>{esc(x)}</p>'
def call(text,warning=False):return f'<div class="callout{" warning" if warning else ""}">{esc(text)}</div>'
def table(head,body,cls=""):
    return '<div class="tablewrap"><table class="'+cls+'"><thead><tr>'+''.join(f'<th scope="col">{esc(h)}</th>' for h in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<{"th scope=\"row\"" if i==0 else "td"}>{esc(v)}</{"th" if i==0 else "td"}>' for i,v in enumerate(row))+'</tr>' for row in body)+'</tbody></table></div>'
def bar(label,x,color="teal",display=None):
    return f'<div class="barrow"><span>{esc(label)}</span><div class="bar" aria-hidden="true"><span class="{color}" style="width:{max(0,min(1,x))*100:.4f}%"></span></div><b>{esc(display or pct(x))}</b></div>'
def kpi(label,value,caption,warning=False):
    return f'<article class="kpi{" warning" if warning else ""}"><span>{esc(label)}</span><strong>{esc(value)}</strong><p>{esc(caption)}</p></article>'
def pick(seq, keys):return [{k:x[k] for k in keys if k in x} for x in seq]
def create():
    m=read(R/"metrics.json");j=read(R/"judge_metrics.json");s=read(R/"stress_metrics.json");x=read(X/"metrics.json");n=read(X/"nli_metrics.json");p=read(X/"protocol.json")
    m0=m["models"];q=x["qa"];pairs=x["pair_judges"];sc=n["scifact"];g=n["generated"];delta=m["paired_v2_minus_v1"];d=q["paired_smol_minus_qwen"];dci=d["delta_second_minus_first"]["bootstrap95"]
    v1=m0["question_only_v1"];v2=m0["evidence_aware_v2"];ref_n=v2["n"]
    modelnames={"majority":"Majority","question_only_v1":"Question only","evidence_aware_v2":"Evidence aware","qwen":"Qwen2.5-0.5B","smol":"SmolLM2-360M"}
    with (R/"failure_cases.csv").open() as fh:cases=list(csv.DictReader(fh))
    legacy=rows(R/"judge_audit.jsonl");generations=rows(X/"generation_public.jsonl");judgments=rows(X/"pair_qwen.jsonl")+rows(X/"pair_smol.jsonl");nli=rows(X/"nli_scifact.jsonl")+rows(X/"nli_generated.jsonl")
    assert len(generations)==2*x["n_qa"] and len(judgments)==sum(pairs[k]["attempts"] for k in ("qwen","smol")) and len(nli)==sc["accuracy"]["n"]+g["n"]
    payload={"cases":pick(cases,["pmid","gold","v1_answer","v2_answer","change"]),"legacy":pick(legacy,["pmid","pair_id","choice","correct_choice","correct","confidence","evidence_index","reason"]),"generations":pick(generations,["pmid","model","gold","answer","parse_valid","citation_valid"]),"pairs":pick(judgments,["pmid","judge","candidate_A","candidate_B","choice","identity","order","rep","seed"]),"nli":pick(nli,["id","source","claim_id","pmid","generator","gold","prediction","tokens","tokens_before","truncated"])}
    kpis="".join([kpi("Reference benchmark",str(ref_n),"Fixed test items; traditional CPU models"),kpi("Actual LLM responses",str(len(generations)),f'{x["n_qa"]} balanced items × two generators'),kpi("Repeated judge decisions",str(len(judgments)),"24 items; two judges, two orders, two seeds"),kpi("Independent NLI decisions",str(len(nli)),f'{sc["accuracy"]["n"]} SciFact + {g["n"]} generated claims')])
    overview=panel("Reference model trade-off",bar("Question only",v1["accuracy"],"blue")+bar("Evidence aware",v2["accuracy"])+table(["Metric","Question only","Evidence aware"],[["Macro-F1",f3(v1["macro_f1"]),f3(v2["macro_f1"])],["Gate","—",m["gate"]["verdict"]]])+call(f"Paired accuracy change {pp(delta['accuracy_delta'])}; 95% interval {interval(delta['accuracy_delta_paired_bootstrap95'],pp)}. Do not decide from accuracy alone.",True))
    overview+=panel("Actual LLM and judge pilot",bar("Qwen QA",q["qwen"]["accuracy"]["estimate"],"blue",ratio(q["qwen"]["accuracy"]).split(" (")[1].rstrip(")"))+bar("SmolLM2 QA",q["smol"]["accuracy"]["estimate"])+bar("Cross-judge agreement",pairs["cross_judge"]["identity_agreement"]["estimate"],"amber")+call(f"Independent NLI: {ratio(sc['accuracy'])} on SciFact. Generated-claim flags are not expert-confirmed hallucinations."))
    baseline=panel("Model comparison",table(["System","Accuracy","Macro-F1","Brier ↓","Log loss ↓","ECE ↓"],[[modelnames[k],pct(m0[k]["accuracy"]),f3(m0[k]["macro_f1"]),f3(m0[k]["brier_multiclass"]),f3(m0[k]["log_loss"]),pct(m0[k]["ece10"])] for k in ("majority","question_only_v1","evidence_aware_v2")])+note(f"McNemar exact p = {f3(delta['mcnemar_exact_p'])}; {delta['bootstrap_n']} paired item resamples. Macro-F1 change {delta['macro_f1_delta']:+.3f}, 95% interval {interval(delta['macro_f1_delta_paired_bootstrap95'],f3)}.")+call(f"Illustrative gate: {m['gate']['verdict']}. Not clinical or deployment certification.",True))
    baseline+=panel("Per-label recall",'<div class="legend"><span><i class="swatch blue"></i>Question only</span><span><i class="swatch teal"></i>Evidence aware</span></div>'+''.join(f'<h4>{label.capitalize()}</h4>'+bar("Question only",v1["recall"][label],"blue")+bar("Evidence aware",v2["recall"][label]) for label in ("yes","no","maybe"))+note("Original test set is imbalanced; macro-F1 gives equal weight to classes."))
    si=s["invalid_citation_injection"];st=s["confidence_inflation"]
    stress=panel("Calibration and selective risk",table(["Metric","Question only","Evidence aware"],[["Brier",f3(v1["brier_multiclass"]),f3(v2["brier_multiclass"])],["ECE (10 bins)",pct(v1["ece10"]),pct(v2["ece10"])],["Coverage",pct(v1["selective"]["coverage"]),pct(v2["selective"]["coverage"])],["Error on accepted items",pct(v1["selective"]["selective_risk"]),pct(v2["selective"]["selective_risk"])]])+note("Selective thresholds chosen on calibration (dev) split. Coverage can exceed the target due to ties.")+'<img class="embedded-plot" alt="Risk–coverage and observed calibration curves for both reference models" src="data:image/png;base64,'+base64.b64encode((R/"figures/calibration_coverage.png").read_bytes()).decode()+'">')
    stress+=panel("Controlled integrity stress tests",para(f"Synthetic invalid citations detected: {si['injected_invalid_detected']}/{s['n']}. Accuracy unchanged.")+table(["Metric","Original","Inflated confidence"],[[k,f3(st[a]),f3(st[b])] for k,a,b in [("Brier","brier_before","brier_after"),("Log loss","log_loss_before","log_loss_after"),("ECE","ece_before","ece_after")]])+note("Deliberately injected perturbations, not observed real-world incident frequencies."))
    legacy_html=para(f"Recorded ChatGPT pilot: {j['correct']}/{j['n']} ({pct(j['accuracy_including_abstentions'])}), Wilson 95% {interval(j['wilson95'])}. Candidates were constructed from the expert label, not actual LLM outputs; single interactive session, no pinned endpoint or newly recruited experts.")
    generation=panel("Matched 24-item QA comparison",table(["Model","Exact label accuracy","Macro-F1","Valid cited claim"],[[modelnames[k],ratio(q[k]["accuracy"]),f3(q[k]["macro_f1"]),ratio(q[k]["valid_cited_claim"]) if "valid_cited_claim" in q[k] else "—"] for k in modelnames])+note("Qwen and SmolLM2 are small differently quantized models. Valid pointers are structural, not semantic validity.")+call(f"SmolLM2 − Qwen accuracy: {pp(d['delta_second_minus_first']['estimate'])}, 95% stratified paired interval {interval(dci,pp)}, McNemar p={f3(d['mcnemar_exact_p'])}. No demonstrated superiority."))
    generation+=panel("Response pattern and citation eligibility",'<div class="legend"><span><i class="swatch blue"></i>Qwen</span><span><i class="swatch teal"></i>SmolLM2</span></div>'+''.join(f'<h4>{label.capitalize()} predictions</h4>'+bar("Qwen",q["qwen"]["prediction_counts"].get(label,0)/x["n_qa"],"blue",str(q["qwen"]["prediction_counts"].get(label,0)))+bar("SmolLM2",q["smol"]["prediction_counts"].get(label,0)/x["n_qa"],"teal",str(q["smol"]["prediction_counts"].get(label,0))) for label in ("yes","no","maybe"))+note("Counts out of 24 per model; both parse-valid in all observed responses.")+call("All Qwen answers were maybe and none had a valid cited section in this frozen run. No semantic comparison for that model.",True))
    fields=[("Correct-label preference*", "correct_preference_on_discordant"),("Same-order repeat identity","same_order_test_retest_identity"),("Order-swapped identity","swapped_order_identity_agreement")]
    judge_rows=[]
    for text,key in fields:
        judge_rows.append([text,f"{pct(pairs['qwen'][key]['estimate'])} {interval(pairs['qwen'][key]['bootstrap95'])}",f"{pct(pairs['smol'][key]['estimate'])} {interval(pairs['smol'][key]['bootstrap95'])}"])
    judges=panel("Reliability and proxy validity",table(["Metric (95% item-cluster CI)","Qwen","SmolLM2"],judge_rows)+note(f"*{x['pair_eligibility']['discordant']} items with exactly one correct candidate; other agreement measures use {x['pair_eligibility']['both_parse_valid']} eligible items. Repetitions are not independent questions.")+call("Gold-answer preference is a proxy, not an overall human quality rating. High repeat consistency may reflect persistent abstention.",True))
    judges+=panel("Decision distribution",table(["Choice","Qwen","SmolLM2"],[[label,pairs["qwen"]["choice_counts"].get(key,0),pairs["smol"]["choice_counts"].get(key,0)] for key,label in [("A","Candidate A"),("B","Candidate B"),("T","Tie"),("U","Unjudgeable"),("invalid","Invalid")]])+para(f"Cross-judge identity agreement: {pct(pairs['cross_judge']['identity_agreement']['estimate'])}; descriptive κ = {f3(pairs['cross_judge']['cohen_kappa_descriptive'])}.")+note("Judges are also generators. Position and same-family preference are descriptive, confounded observations."))
    labels=["S","C","U"];clabels=["Support","Contradict","Insufficient"]
    grounding=panel("SciFact validity check",para(f"{ratio(sc['accuracy'])} exact relation accuracy; macro-F1 {f3(sc['macro_f1'])}.")+table(["Gold / prediction"]+clabels+["Invalid","Recall"],[[clabels[i]]+sc["confusion"][i]+[ratio(sc["per_class"][k])] for i,k in enumerate(labels)])+note(f"{n['scifact_truncations']}/{sc['accuracy']['n']} abstracts truncated. General-domain NLI transferred to scientific evidence; performance is limited."))
    grounding+=panel("Generated-citation flags",''.join(bar(label,g["counts"].get(k,0)/g["n"],color,str(g["counts"].get(k,0))) for k,label,color in zip(labels,clabels,["teal","amber","gray"]))+para(f"{g['n']} valid cited claims scored (SmolLM2); Qwen had 0 eligible claims. No expert ratings for generated claims.")+call("NLI predictions are review signals only. Contradiction and insufficient evidence must not be combined into a measured hallucination rate.",True))
    base="https://github.com/minnkyungkim/SciAgentEval/blob/main/"
    provenance='<div class="grid">'+panel("Frozen artifacts",table(["Artifact","Reference"],[["PubMedQA SHA-256",p["dataset_sha256"]["pubmedqa"]],["Protocol SHA-256",x["protocol_sha256"]],["NLI protocol SHA-256",n["nli_protocol_sha256"]],["Bootstrap","4,000 item-cluster / stratified resamples"]])+f'<p><a href="{base}docs/LLM_EXTENSION.md">Full v2 protocol and inference commands </a><br><a href="{base}results/llm_extension/verification.json">Reference verification record </a></p>')+panel("Scope and next decision gate",'<p>Fixed balanced pilot; original baseline is a separate 500-item imbalanced test. No external preregistration, no new expert ratings, no population-level superiority or clinical/deployment claim.</p><p>Optional generative semantic classification was deferred due to CPU latency; independent NLI covers core semantic evaluation. Full independent inference replay was not performed.</p><p><b>Next step:</b> larger models, broader held-out samples, expert adjudication, explicitly powered comparison.</p>'+f'<p><a href="{base}README.md">Source, data references, and limitations </a></p>')+'</div>'
    built=Template((D/"template.html").read_text()).substitute(style=(D/"style.css").read_text(),script=(D/"app.js").read_text(),payload=json.dumps(payload,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026"),kpis=kpis,overview=overview,baseline=baseline,stress=stress,legacy=legacy_html,generation=generation,judges=judges,grounding=grounding,provenance=provenance)
    return built
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--check",action="store_true");a=ap.parse_args()
    result=create()
    for path in [ROOT/"SciAgentEval_Dashboard.html",ROOT/"docs/index.html"]:
        if a.check:
            if not path.is_file() or path.read_text()!=result:raise SystemExit(f"Stale dashboard: {path.name}")
        else:
            path.parent.mkdir(exist_ok=True);path.write_text(result)
    print("Dashboard outputs match the public artifacts." if a.check else "Built standalone dashboard and byte-identical Pages entrypoint.")
