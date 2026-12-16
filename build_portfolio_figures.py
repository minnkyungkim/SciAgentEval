"""Draw recruiter-facing figures from the frozen public reference artifacts."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
OUT = R / "figures"
OUT.mkdir(exist_ok=True)
m = json.loads((R / "llm_extension/metrics.json").read_text())
n = json.loads((R / "llm_extension/nli_metrics.json").read_text())
v1 = json.loads((R / "metrics.json").read_text())
NAVY, TEAL, BLUE, AMBER, GRAY = "#18364c", "#087d75", "#557b9d", "#b85b31", "#9eabb3"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10,"text.color":NAVY,"axes.labelcolor":NAVY,
 "axes.spines.top":False,"axes.spines.right":False,"xtick.color":NAVY,"ytick.color":NAVY,
 "axes.titleweight":"bold","axes.titlecolor":NAVY,"axes.facecolor":"white","figure.facecolor":"white"})
def save(fig,name):
    fig.savefig(OUT/name,dpi=180,bbox_inches="tight",pad_inches=.2,metadata={"Software":"SciAgentEval"})
    plt.close(fig)
def pct_axis(ax):
    ax.set_xlim(0,1.05);ax.set_xticks([0,.25,.5,.75,1],["0%","25%","50%","75%","100%"])
    ax.grid(axis="x",alpha=.17);ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False);ax.tick_params(axis="y",length=0)
fig,ax=plt.subplots(figsize=(11.4,2.6));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis("off")
stages=[
 ("01","Frozen inputs","PubMedQA 500 / 24\nSciFact 24"),
 ("02","Prediction","3 CPU baselines\n2 local LLMs"),
 ("03","Evaluation","Accuracy + calibration\n2 LLM judges + NLI"),
 ("04","Decision & audit","Paired CIs / errors\nGate, logs, dashboard")
]
for i,(_,title,detail) in enumerate(stages):
    x=.025+i*.25
    box=FancyBboxPatch((x,.22),.204,.54,boxstyle="round,pad=.012,rounding_size=.025",facecolor="#edf5f7",edgecolor="#b9d1d7",lw=1.2)
    ax.add_patch(box)
    ax.text(x+.014,.65,title,fontsize=12,weight="bold",ha="left",va="center")
    ax.text(x+.014,.43,detail,fontsize=9.4,va="center",ha="left",linespacing=1.45)
    if i<3: ax.annotate("",xy=(x+.245,.49),xytext=(x+.218,.49),arrowprops={"arrowstyle":"->","lw":1.5,"color":TEAL})
ax.text(.025,.91,"Evaluation pipeline",weight="bold",fontsize=16)
ax.text(.025,.08,"Frozen protocols • No test-set retuning • Raw text and model weights excluded from public artifacts",color="#47616e",fontsize=10)
save(fig,"evaluation_pipeline.png")

fig,axs=plt.subplots(2,2,figsize=(11.5,7.2),layout="constrained")
qa=m["qa"]; keys=["majority","question_only_v1","evidence_aware_v2","qwen","smol"]
labels=["Majority","Question only","Evidence-aware","Qwen 0.5B","SmolLM2 360M"]
ax=axs[0,0]; y=np.arange(len(keys)); values=[qa[k]["accuracy"]["estimate"] for k in keys]
ax.barh(y,values,color=[GRAY,GRAY,GRAY,BLUE,TEAL],height=.55)
ax.set_yticks(y,labels);ax.invert_yaxis();pct_axis(ax)
for i,k in enumerate(keys):ax.text(values[i]+.018,i,f'{qa[k]["accuracy"]["correct"]}/24',va="center",fontsize=9)
ax.set_title("A  |  QA accuracy (same 24 items)",loc="left");ax.set_xlabel("Balanced-sample accuracy")
ax=axs[0,1]; keys2=["correct_preference_on_discordant","same_order_test_retest_identity","swapped_order_identity_agreement"]
labs=["Correct-label preference*","Same-order repeat","Order-swapped identity"]; yy=np.arange(3)
for name,color,dy in [("qwen",BLUE,-.18),("smol",TEAL,.18)]:
    vals=[m["pair_judges"][name][k]["estimate"] for k in keys2]
    ax.barh(yy+dy,vals,height=.30,color=color,label="Qwen" if name=="qwen" else "SmolLM2")
    for i,z in enumerate(vals):ax.text(z+.015,yy[i]+dy,f"{z:.1%}",fontsize=8,va="center")
ax.set_yticks(yy,labs,fontsize=9);ax.invert_yaxis();pct_axis(ax);ax.legend(loc="lower right",frameon=False,fontsize=9)
ax.set_title("B  |  Judge reliability (192 decisions)",loc="left");ax.set_xlabel("*12 discordant items; other metrics use 24 items")
ax=axs[1,0];cm=np.array(n["scifact"]["confusion"])[:3,:3];im=ax.imshow(cm,cmap="Blues",vmin=0,vmax=8)
ax.set_xticks(range(3),["Support","Contradict","Insufficient"]);ax.set_yticks(range(3),["Support","Contradict","Insufficient"])
ax.set_xlabel("NLI prediction");ax.set_ylabel("SciFact gold")
for i in range(3):
    for k in range(3):ax.text(k,i,int(cm[i,k]),ha="center",va="center",weight="bold",color="white" if cm[i,k]>4 else NAVY)
ax.set_title(f'C  |  SciFact NLI: {n["scifact"]["accuracy"]["correct"]}/24 correct',loc="left");ax.spines[:].set_visible(False)
ax=axs[1,1]; counts=n["generated"]["counts"]; vals=[counts.get(x,0) for x in ["S","C","U"]]; colors=[TEAL,AMBER,GRAY]
ax.barh(range(3),vals,color=colors,height=.52);ax.set_yticks(range(3),["Support","Contradict","Insufficient"]);ax.invert_yaxis()
ax.set_xlim(0,24);ax.set_xticks([0,6,12,18,24]);ax.grid(axis="x",alpha=.17);ax.set_axisbelow(True)
for i,z in enumerate(vals):ax.text(z+.45,i,str(z),va="center",weight="bold")
ax.set_title("D  |  NLI flags on eligible generated claims",loc="left")
ax.set_xlabel("24 SmolLM2 claims; no expert truth labels")
fig.suptitle("Actual CPU pilot: accuracy, judge stability and evidence validity are distinct",weight="bold",fontsize=15)
save(fig,"v2_overview.png")
print("Generated portfolio pipeline and v2 overview from recorded public metrics.")
