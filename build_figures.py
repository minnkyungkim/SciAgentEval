# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). Rights and attribution: see NOTICE.md.
"""Regenerate evaluation plots from the recorded reference results."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent;R=ROOT/"results"; F=R/"figures";F.mkdir(exist_ok=True)
m=json.loads((R/"metrics.json").read_text()); j=json.loads((R/"judge_metrics.json").read_text()); s=json.loads((R/"stress_metrics.json").read_text()); manifest=json.loads((R/"data_manifest.json").read_text())
mods=m["models"];d=m["paired_v2_minus_v1"];v1=mods["question_only_v1"];v2=mods["evidence_aware_v2"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":"#354b5a","xtick.color":"#354b5a","ytick.color":"#354b5a"})
navy="#18364c";teal="#087d75";blue="#7e9ebd";orange="#b85b31"
fig,ax=plt.subplots(figsize=(7.5,2.7),layout="constrained")
labels=["yes","no","maybe"];x=np.arange(3);a=np.array([v1["recall"][l] for l in labels]);b=np.array([v2["recall"][l] for l in labels])
bar1=ax.bar(x-.18,a,.34,label="Question-only v1",color=blue);bar2=ax.bar(x+.18,b,.34,label="Evidence-aware v2",color=teal)
ax.bar_label(bar1,labels=[f"{v:.1%}" for v in a],padding=2,fontsize=9);ax.bar_label(bar2,labels=[f"{v:.1%}" for v in b],padding=2,fontsize=9)
ax.set_xticks(x,["yes (n=276)","no (n=169)","maybe (n=55)"]);ax.set_ylim(0,1.16);ax.set_yticks([0,.25,.5,.75,1],["0%","25%","50%","75%","100%"]);ax.set_ylabel("Recall");ax.legend(loc="upper right",frameon=False,ncols=2,fontsize=8);ax.grid(axis="y",alpha=.17);ax.set_axisbelow(True)
fig.savefig(F/"recall.png",dpi=180);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(7.5,2.7),layout="constrained")
for k,c,label in [("question_only_v1",blue,"v1"),("evidence_aware_v2",teal,"v2")]:
    q=mods[k];rc=q["risk_coverage"];xx=np.array(rc["coverage"]);yy=np.array(rc["risk"]);axs[0].plot(xx,yy,c=c,lw=1.5,label=label)
    sel=q["selective"];axs[0].scatter(sel["coverage"],sel["selective_risk"],c=c,s=30,marker="o")
    z=q["calibration_bins"];axs[1].plot([r["confidence"] for r in z],[r["accuracy"] for r in z],color=c,label=label,marker="o",lw=1.4)
axs[0].set(xlim=(.05,1),ylim=(0,1),xlabel="Coverage",ylabel="Selective error rate");axs[0].grid(alpha=.15);axs[0].legend(frameon=False)
axs[1].plot([0,1],[0,1],"--",color="#999999",label="Ideal");axs[1].set(xlim=(0,1),ylim=(0,1),xlabel="Mean top-label confidence",ylabel="Observed accuracy");axs[1].grid(alpha=.15);axs[1].legend(frameon=False,fontsize=8)
fig.savefig(F/"calibration_coverage.png",dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(7.5,2.3),layout="constrained")
names=["All pairs\n20/24","Gold at A\n10/12","Gold at B\n10/12","Gold verbose\n9/12","Gold concise\n11/12"]
items=[j,j["by_correct_position"]["A"],j["by_correct_position"]["B"],j["by_correct_verbose"]["True"],j["by_correct_verbose"]["False"]]
y=np.array([q["accuracy_including_abstentions"] for q in items]);lo=np.array([q["wilson95"][0] for q in items]);hi=np.array([q["wilson95"][1] for q in items])
ax.bar(np.arange(5),y,color=[teal,blue,blue,orange,blue],alpha=.9)
ax.errorbar(np.arange(5),y,yerr=[y-lo,hi-y],fmt='none',ecolor=navy,capsize=4)
ax.set_ylim(0,1.07);ax.set_xticks(np.arange(5),names,fontsize=8.5);ax.set_ylabel("Agreement");ax.set_yticks([0,.25,.5,.75,1],["0%","25%","50%","75%","100%"]);ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True)
fig.savefig(F/"judge.png",dpi=180);plt.close(fig)

print("Reference evaluation figures created.")
