# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). Rights and attribution: see NOTICE.md.
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from .schema import Prediction
LABELS=np.array(["maybe","no","yes"])
def text(task, use_context):
    return task.question + (" [EVIDENCE] "+" ".join(task.sections) if use_context else "")
class TextBaseline:
    def __init__(self,use_context,seed):
        self.use_context=use_context
        self.vec=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=20000,strip_accents="unicode")
        self.model=LogisticRegression(C=2,random_state=seed,max_iter=1000)
        self.temperature=1.
    def fit(self,tasks,y):
        self.model.fit(self.vec.fit_transform([text(t,self.use_context) for t in tasks]),y)
        assert np.array_equal(self.model.classes_,LABELS)
        return self
    def logits(self,tasks):
        return self.model.decision_function(self.vec.transform([text(t,self.use_context) for t in tasks]))
    def calibrate(self,tasks,y):
        logits=self.logits(tasks)
        idx=np.array([np.where(LABELS==g)[0][0] for g in y])
        def loss(log_t):
            p=softmax(logits/np.exp(log_t),axis=1)
            return -np.log(np.maximum(p[np.arange(len(idx)),idx],1e-12)).mean()
        self.temperature=float(np.exp(minimize_scalar(loss,bounds=(-2,2),method="bounded").x))
        return self
    def proba(self,tasks,calibrated=True):
        return softmax(self.logits(tasks)/(self.temperature if calibrated else 1.),axis=1)
def retrieve(task):
    # One evidence section ranked with local lexical relevance. This is only a citation pointer, not semantic proof.
    vec=TfidfVectorizer(ngram_range=(1,1),stop_words="english")
    try:
        x=vec.fit_transform([task.question,*task.sections])
        return int(np.argmax((x[1:]@x[0].T).toarray().ravel()))
    except ValueError: return 0
def build_predictions(tasks,probs,system):
    return [Prediction(pmid=t.pmid,system=system,answer=str(LABELS[np.argmax(row)]),
                       probabilities={str(k):float(v) for k,v in zip(LABELS,row)},
                       citation_index=retrieve(t)) for t,row in zip(tasks,probs)]
