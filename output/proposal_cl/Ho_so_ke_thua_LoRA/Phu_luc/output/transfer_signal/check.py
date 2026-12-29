"""Counterexample and donor ranking experiment. Only uses Long_Sequence train.json.
This is binary ridge regression on hashed words, not T5, LoRA or SigRoute.
Run with python3 output/transfer_signal/check.py. All outputs here are aggregate.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import csv,json
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import train_test_split

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/'data'/'CL_Benchmark'/'Long_Sequence'
NAMES=['amazon','yelp','imdb','sst2']
SEEDS=[7,19,42,73,101]
VEC=HashingVectorizer(n_features=16384,alternate_sign=True,norm='l2')


def data(name):
    rows=json.loads((ROOT/name/'train.json').read_bytes())['Instances']
    rows=[r for r in rows if r['output']!='neutral']
    texts=[r['input'] for r in rows]
    labels=np.array([1. if r['output'] in ('positive','very positive','Good') else -1. for r in rows])
    assert set(r['output'] for r in rows) <= {'positive','very positive','negative','very negative','Good','Bad'}
    return VEC.transform(texts),labels,texts


def split(ds,seed):
    x,y,text=ds
    src,rem=train_test_split(np.arange(len(y)),train_size=1200,stratify=y,random_state=seed)
    probe,ev=train_test_split(rem,train_size=100,test_size=600,stratify=y[rem],random_state=seed+1)
    return (x[src],y[src],set(text[i] for i in src)),(x[probe],y[probe]),(x[ev],y[ev],set(text[i] for i in ev))


def ridge(x,y,prior=None):
    if prior is None:
        prior=np.zeros(x.shape[1])
    g=x.dot(x.T).toarray()
    return prior+x.T.dot(solve(g+np.eye(len(y)),y-x.dot(prior),assume_a='pos'))


def mean_direction(x):
    a=np.asarray(x.mean(axis=0)).ravel()
    return a/np.linalg.norm(a)


def audit(x,y,w):
    pred=x.dot(w)
    return 100.*np.mean(np.where(pred>=0,1.,-1.)==y)


def save(file,rows):
    with (HERE/file).open('w',newline='') as f:
        o=csv.DictWriter(f,fieldnames=rows[0])
        o.writeheader()
        o.writerows(rows)


def main():
    raw={k:data(k) for k in NAMES}
    rows=[]
    for seed in SEEDS:
        splits={k:split(raw[k],seed) for k in NAMES}
        bank={k:(ridge(t[0][0],t[0][1]),mean_direction(t[0][0])) for k,t in splits.items()}
        for target in NAMES:
            _,(x,y),(xe,ye,te)=splits[target]
            cold=ridge(x,y)
            grad=-x.T.dot(y)/len(y)  # loss = mean((score-y)^2)/2 at w=0
            first,second=train_test_split(np.arange(len(y)),test_size=50,random_state=seed+2,stratify=y)
            g1=-x[first].T.dot(y[first])/len(first)
            g2=-x[second].T.dot(y[second])/len(second)
            for src in NAMES:
                if src==target:
                    continue
                assert not splits[src][0][2].intersection(te)
                w,mu=bank[src]
                cosine=mean_direction(x).dot(mu)
                for sign in [1,-1]:
                    donor=sign*w
                    # In a paired binary task, changing y to -y gives -w exactly.
                    # It preserves the entire set of source inputs.
                    direction=-grad.dot(donor)
                    # Rank-one special case of agreement after projecting
                    # gradients onto the donor's input and output subspaces.
                    u=donor/np.linalg.norm(donor)
                    space_score=g1.dot(u)*g2.dot(u)
                    a=x.dot(donor)
                    coeff=a.dot(y)/(a.dot(a)+1.)
                    adapted=coeff*donor
                    prior_fit=ridge(x,y,donor)
                    if sign==1:
                        check=adapted
                        expected=space_score
                    else:
                        assert np.array_equal(check,adapted) and expected==space_score
                    rows.append(dict(seed=seed,target=target,source=src,sign=sign,
                                     input_cosine=cosine,local_gain=direction,space_score=space_score,
                                     direct=audit(xe,ye,donor),prior=audit(xe,ye,prior_fit),
                                     refit_scalar=audit(xe,ye,adapted),cold=audit(xe,ye,cold)))
    save('pairs.csv',rows)
    summary=[]
    for seed in SEEDS:
        for target in NAMES:
            g=[r for r in rows if r['seed']==seed and r['target']==target and r['sign']==1]
            for method in ['input_cosine','local_gain','space_score']:
                chosen=max(g,key=lambda r:r[method])
                summary.append(dict(seed=seed,target=target,method=method,donor=chosen['source'],
                                    **{k:chosen[k] for k in ['direct','prior','refit_scalar','cold']}))
    save('selection.csv',summary)
    for label,group in [('correct',[r for r in rows if r['sign']==1]),
                        ('reversed',[r for r in rows if r['sign']==-1])]:
        print(label,len(group),{k:round(float(np.mean([r[k] for r in group])),5)
              for k in ['input_cosine','local_gain','space_score','direct','prior','refit_scalar','cold']})
    for method in ['input_cosine','local_gain','space_score']:
        g=[r for r in summary if r['method']==method]
        print(method,len(g),{k:round(float(np.mean([r[k] for r in g])),4)
              for k in ['direct','prior','refit_scalar','cold']})
    print('different choices cosine vs local',sum(r['donor']!=s['donor'] for r,s in zip(summary[::3],summary[1::3])))
    print('different choices cosine vs space',sum(r['donor']!=s['donor'] for r,s in zip(summary[::3],summary[2::3])))
if __name__=='__main__':
    main()
