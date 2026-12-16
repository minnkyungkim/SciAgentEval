# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). Rights and attribution: see NOTICE.md.
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score,confusion_matrix,cohen_kappa_score
from .models import LABELS
def interval(x): return [float(v) for v in np.quantile(x,[.025,.975])]
def wilson(k,n):
    if not n:return [None,None]
    z=1.959963984540054; p=k/n; d=1+z*z/n
    center=(p+z*z/(2*n))/d
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [float(max(0,center-radius)),float(min(1,center+radius))]
def calc(y,p):
    y=np.asarray(y); p=np.asarray(p); pred=LABELS[p.argmax(1)]
    correct=pred==y; c=p.max(1)
    yi=np.array([np.where(LABELS==g)[0][0] for g in y])
    hot=np.eye(len(LABELS))[yi]
    groups=[]; ece=0.
    for i in range(10):
        keep=(c>=i/10)&(c<(i+1)/10 if i<9 else c<=1)
        if keep.any():
            a=float(correct[keep].mean()); conf=float(c[keep].mean()); n=int(keep.sum())
            ece+=n/len(y)*abs(a-conf)
            groups.append({"bin":i,"n":n,"confidence":conf,"accuracy":a})
    cm=confusion_matrix(y,pred,labels=LABELS)
    recall={l:float(cm[i,i]/max(cm[i].sum(),1)) for i,l in enumerate(LABELS)}
    return {"n":len(y),"accuracy":float(correct.mean()),"accuracy_wilson95":wilson(int(correct.sum()),len(y)),
            "macro_f1":float(f1_score(y,pred,labels=LABELS,average="macro",zero_division=0)),
            "brier_multiclass":float(np.mean(np.sum((p-hot)**2,axis=1))),"log_loss":float(-np.log(np.maximum(p[np.arange(len(y)),yi],1e-12)).mean()),
            "ece10":float(ece),"recall":recall,"confusion_matrix":cm.tolist(),"label_order":LABELS.tolist(),
            "calibration_bins":groups}
def risk_coverage(y,p):
    correct=LABELS[p.argmax(1)]==np.asarray(y)
    order=np.argsort(-p.max(1),kind="stable")
    risk=1-np.cumsum(correct[order])/np.arange(1,len(y)+1)
    return {"coverage":(np.arange(1,len(y)+1)/len(y)).tolist(),"risk":risk.tolist(),"aurc":float(risk.mean())}
def threshold_for_coverage(p,coverage):
    return float(np.quantile(p.max(1),1-coverage,method="lower"))
def selective(y,p,threshold):
    mask=p.max(1)>=threshold; n=int(mask.sum())
    correct=(LABELS[p.argmax(1)]==np.asarray(y))
    return {"threshold":threshold,"n_accepted":n,"coverage":n/len(y),"selective_risk":float(1-correct[mask].mean()) if n else None,
            "risk_wilson95":wilson(int((~correct[mask]).sum()),n),"marginal_abstentions":int((~mask).sum())}
def paired(y,p0,p1,nboot,seed):
    y=np.asarray(y); a=LABELS[p0.argmax(1)]; b=LABELS[p1.argmax(1)]; ca=a==y; cb=b==y
    diff=cb.astype(float)-ca.astype(float)
    rng=np.random.default_rng(seed); i=rng.integers(0,len(y),size=(nboot,len(y)))
    acc_boot=diff[i].mean(axis=1)
    def macro_fast(t,p):
        values=[]
        for lab in LABELS:
            tp=np.sum((t==lab)&(p==lab)); den=np.sum(t==lab)+np.sum(p==lab)
            values.append(2*tp/den if den else 0.)
        return np.mean(values)
    f1s=[macro_fast(y[j],b[j])-macro_fast(y[j],a[j]) for j in i]
    regress=int((ca&~cb).sum()); recover=int((~ca&cb).sum())
    return {"accuracy_delta":float(diff.mean()),"accuracy_delta_paired_bootstrap95":interval(acc_boot),
            "macro_f1_delta":float(macro_fast(y,b)-macro_fast(y,a)),"macro_f1_delta_paired_bootstrap95":interval(f1s),
            "regressions":regress,"recoveries":recover,"mcnemar_exact_p":float(binomtest(recover,regress+recover,.5).pvalue) if regress+recover else 1.,
            "bootstrap_n":nboot,"bootstrap_unit":"paired PMID"}
def gate(report,base,new,cfg):
    checks={"accuracy_noninferiority":report["accuracy_delta_paired_bootstrap95"][0]>=-cfg["accuracy_noninferiority_margin"],
            "macro_f1_nonnegative_point_delta":report["macro_f1_delta"]>=cfg["macro_f1_min_delta"],
            "per_class_recall":all(new["recall"][lab]-base["recall"][lab]>=-cfg["per_class_recall_tolerance"] for lab in LABELS)}
    return {"checks":checks,"verdict":"PASS" if all(checks.values()) else "HOLD","criteria":cfg,"scope":"illustrative offline gate; not clinical/deployment validation"}
