"""Two-stage diagnostic on Long Sequence/train only. No LLM or pretrained embeddings.
Run with python3 output/direction_a/pilot.py. Requires numpy, scipy, scikit-learn.
The learner receives only the frozen old head, routing frequencies and Gram sums.
Held-out audit data is used after training. All writes stay beside this script.
"""
import os
for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[var]="1"

from pathlib import Path
import csv, json
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "CL_Benchmark" / "Long_Sequence"
PAIRS = [("yelp","amazon"), ("boolq","multirc"), ("imdb","sst2"), ("mnli","cb")]
SEEDS = (7, 19, 42, 73, 101)
D = 256
K = 16
RIDGE = 0.001
GRID = (0., 0.01, 0.1, 1., 10., 100.)
VEC = HashingVectorizer(n_features=D, alternate_sign=True, norm="l2")
LABELS = {"yelp":["very negative","negative","neutral","positive","very positive"],
          "boolq":["True","False"], "imdb":["Good","Bad"],
          "mnli":["entailment","neutral","contradiction"]}
for a,b in PAIRS:
    LABELS[b] = LABELS[a]


def load(name,seed):
    rows=json.loads((DATA/name/"train.json").read_bytes())["Instances"]
    texts=[i["input"] for i in rows]  # deliberately omit the fixed task definition
    y=np.array([LABELS[name].index(i["output"]) for i in rows])
    x=VEC.transform(texts).toarray()
    # Fixed, intentionally coarse router for controlled reassignments.
    c=np.array([min(K-1,max(1,len(t.split())).bit_length()-1) for t in texts])
    a,b=train_test_split(np.arange(len(y)),test_size=.40,stratify=y,random_state=seed)
    b,d=train_test_split(b,test_size=.5,stratify=y[b],random_state=seed)
    return tuple((x[i],y[i],c[i]) for i in (a,b,d))


def freq(c):
    return np.bincount(c, minlength=K)/len(c)


def normal_eq(fit,n_labels):
    x,y,_=fit
    return np.dot(x.T,x)/len(x)+RIDGE*np.eye(D), np.dot(x.T,np.eye(n_labels)[y])/len(x)


def register(task,seed):
    fit,cal,_=load(task,seed)
    w=np.linalg.solve(*normal_eq(fit,len(LABELS[task])))
    x,y,c=cal
    good=(np.dot(x,w)).argmax(1)==y
    stats={}
    for k in np.unique(c[good]):
        a=x[good & (c==k)]
        if len(a)>=2:  # suppress singleton cells, report coverage
            stats[k]=(len(a),np.dot(a.T,a))
    return w, freq(fit[2]), stats


def pooled(stats,mask):
    g=np.zeros((D,D))
    n=0
    for k,(count,mat) in stats.items():
        if mask[k]:
            n+=count
            g+=mat
    return g/max(n,1),n


def expand(old,task,seed):
    w0,p0,stats=old
    fit,val,_=load(task,seed)
    take=freq(fit[2])>p0   # equal task priors, ties stay with the old expert
    a,b=normal_eq(fit,len(LABELS[task]))
    models={}
    for kind,mask in (("global",np.ones(K,bool)),("captured",take),("unchanged",~take)):
        g,n=pooled(stats,mask)
        for lam in GRID:
            w=np.linalg.solve(a+lam*g,b+lam*np.dot(g,w0))
            assert np.isfinite(w).all()
            val_acc=np.mean((np.dot(val[0],w)).argmax(1)==val[1])
            models[kind,lam]=(w,val_acc,n)
    return take,models


def audit(source,target,seed,old,take,models):
    w0,_,stats=old
    _,cal,source_eval=load(source,seed)
    _,_,target_eval=load(target,seed)
    xc,yc,cc=cal
    protected=(np.dot(xc,w0)).argmax(1)==yc
    covered=protected & take[cc] & np.isin(cc,list(stats))
    g,n=pooled(stats,take)
    assert n==covered.sum()
    x,y,c=source_eval
    prev=(np.dot(x,w0)).argmax(1)
    exposed=take[c] & (prev==y)
    X,Y,C=target_eval
    baseline=(np.dot(X,w0)).argmax(1)
    for (kind,lam),(w,val_acc,n_reg) in models.items():
        delta=w-w0
        proxy=float(np.sum(delta*(np.dot(g,delta))))
        direct=float(np.sum((np.dot(xc[covered],delta))**2)/max(1,n))
        assert np.isclose(proxy,direct,atol=1e-10,rtol=1e-10)
        pred=(np.dot(x,w)).argmax(1)
        new=(np.dot(X,w)).argmax(1)
        flips=np.sum(exposed & (pred!=y))
        yield dict(source=source,target=target,seed=seed,method=kind,lam=lam,
                   summary_eligible=int((protected & take[cc]).sum()),summary_used=n,
                   regularized_n=n_reg,covered_mse=proxy,identity_error=abs(proxy-direct),
                   audit_exposed=int(exposed.sum()),audit_flips=int(flips),
                   old_n=len(y),old_flip_pct=100*flips/len(y),
                   old_before_pct=100*np.mean(prev==y),
                   old_after_pct=100*np.mean(np.where(take[c],pred,prev)==y),
                   new_native_val_pct=100*val_acc,new_native_pct=100*np.mean(new==Y),
                   new_after_pct=100*np.mean(np.where(take[C],new,baseline)==Y))


def main():
    results=[]
    for first,second in PAIRS:
        for source,target in ((first,second),(second,first)):
            for seed in SEEDS:
                old=register(source,seed)
                take,models=expand(old,target,seed)
                results.extend(audit(source,target,seed,old,take,models))
    with (HERE/"pilot_results.csv").open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=results[0].keys())
        out.writeheader()
        out.writerows(results)
    print("Max Gram/direct error", max(r["identity_error"] for r in results))
    print("method,lambda,old flips pp,old acc,new acc,new native acc,conditional flip %,summary used/eligible")
    for kind in ("captured","global","unchanged"):
        for strength in GRID:
            rows=[r for r in results if r["method"]==kind and r["lam"]==strength]
            avg=[np.mean([r[key] for r in rows]) for key in
                 ["old_flip_pct","old_after_pct","new_after_pct","new_native_pct"]]
            def total(key):
                return sum(r[key] for r in rows)
            print(kind,strength,*(round(float(v),3) for v in avg),
                  round(100*total("audit_flips")/max(1,total("audit_exposed")),3),
                  total("summary_used"),total("summary_eligible"))
if __name__=="__main__":
    main()
