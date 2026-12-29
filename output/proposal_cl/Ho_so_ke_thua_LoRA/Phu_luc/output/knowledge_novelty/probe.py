"""A linear diagnostic for reusing either side of a low-rank adaptation.
Run from the sepia directory with python3 output/knowledge_novelty/probe.py.
Uses only train.json. No pretrained model or LLM routing in this diagnostic.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
import csv, json
import numpy as np
from scipy.linalg import solve, eigh
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]/'data'/'CL_Benchmark'/'Long_Sequence'
LABELS = ['very negative', 'negative', 'neutral', 'positive', 'very positive']
SEEDS = [7, 19, 42, 73, 101]
SIZES = [100, 500, 3000]
D = 16384
RANK = 2
TEXT = HashingVectorizer(n_features=D, norm='l2', alternate_sign=True)
METHODS = ['old', 'recombine', 'free_input', 'free_output', 'free_both', 'shuffled_recombine']


def ridge_factors(x, y, rank, penalty):
    """Column convention for this script: yhat = X W, W = input @ output.T.
    Reduced-rank ridge solved globally by the right singular space of
    fitted data augmented with the L2 penalty. No iterative optimizer.
    """
    if x.shape[0] < x.shape[1]:
        gram = x.dot(x.T)
        gram = gram.toarray() if hasattr(gram,'toarray') else gram
        sol = x.T.dot(solve(gram + penalty*np.eye(x.shape[0]), y, assume_a='pos'))
    else:
        gram = x.T.dot(x)
        gram = gram.toarray() if hasattr(gram,'toarray') else gram
        sol = solve(gram+penalty*np.eye(x.shape[1]), x.T.dot(y), assume_a='pos')
    cross = np.dot(y.T, x.dot(sol))
    _, v = eigh((cross+cross.T)*.5)
    out = v[:, -rank:]
    return np.dot(sol,out), out


def basis(factors):
    return tuple(np.linalg.qr(a,mode='reduced')[0] for a in factors)


def predictions(old, x, y, evaluate, penalty, placebo=None):
    """Only old weights, new training data and unlabeled eval features enter."""
    inp, out = basis(old)
    pred = {'old': np.dot(evaluate.dot(old[0]), old[1].T)}
    for name, left, right in [('recombine',inp,out), ('free_input',None,out),
                              ('free_output',inp,None), ('free_both',None,None)]:
        features = x if left is None else x.dot(left)
        targets = y if right is None else np.dot(y,right)
        a, b = ridge_factors(features, targets, inp.shape[1], penalty)
        if left is not None:
            a = np.dot(left, a)
        if right is not None:
            b = np.dot(right, b)
        pred[name] = np.dot(evaluate.dot(a), b.T)
    if placebo is not None:
        p,q = basis(placebo)
        c = solve(np.dot((x.dot(p)).T,x.dot(p))+penalty*np.eye(p.shape[1]),
                  np.dot((x.dot(p)).T,np.dot(y,q)), assume_a='pos')
        pred['shuffled_recombine'] = np.dot(np.dot(evaluate.dot(p),c),q.T)
    return pred


def artificial():
    # All regimes use the same training inputs, except the explicit domain shift.
    rows=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        d = 24
        vin,vout = [np.linalg.qr(rng.normal(size=(d,4)),mode='reduced')[0] for _ in range(2)]
        old = vin[:,:2],vout[:,:2]
        unseen = vin[:,2:],vout[:,2:]
        train=rng.normal(size=(192,d))
        test=rng.normal(size=(1024,d))
        rotation=np.array([[0.,1.],[-1.,0.]])
        scenarios = [('domain_shift',old[0],old[1]),('recombine',old[0].dot(rotation),old[1]),
                     ('input',unseen[0],old[1]),('output',old[0],unseen[1]),
                     ('both',unseen[0],unseen[1])]
        for case,left,right in scenarios:
            extra = 2. if case=='domain_shift' else 0.
            x,ev=train+extra,test+extra
            y=np.dot(np.dot(x,left),right.T)
            truth=np.dot(np.dot(ev,left),right.T)
            pred=predictions(old,x,y,ev,1e-6)
            compatible={'domain_shift':set(METHODS[:5]),'recombine':set(METHODS[1:5]),
                        'input':{'free_input','free_both'},'output':{'free_output','free_both'},
                        'both':{'free_both'}}[case]
            for k,p in pred.items():
                error=float(np.sum((p-truth)**2)/np.sum(truth**2))
                assert (error<1.e-10)==(k in compatible), (case,k,error)
                rows.append(dict(seed=seed,case=case,method=k,relative_mse=error))
    return rows


def read_task(task):
    rows=json.loads((DATA/task/'train.json').read_bytes())['Instances']
    text=[r['input'] for r in rows]
    assert len(set(text))==len(text)
    y=np.array([LABELS.index(r['output']) for r in rows])
    return TEXT.transform(text), y, set(text)


def split(y,seed):
    fit,other = train_test_split(np.arange(len(y)),train_size=3000,stratify=y,random_state=seed)
    val,test = train_test_split(other,test_size=.5,stratify=y[other],random_state=seed+1)
    return fit,val,test


def sample(fit,y,n,seed):
    if len(fit)==n:
        return fit
    return train_test_split(fit,train_size=n,stratify=y[fit],random_state=seed+2)[0]


def centered(y):
    return np.eye(len(LABELS))[y]-1./len(LABELS)


def fit_history(source,seed):
    x,y,_=read_task(source)
    tr,_,_=split(y,seed)
    targets=centered(y[tr])
    perm=np.random.default_rng(seed).permutation(len(tr))
    return tuple(ridge_factors(x[tr], z, RANK, 1.) for z in [targets,targets[perm]])


def run_text(source,target,seed,old,placebo):
    x,y,_=read_task(target)
    tr,val,test=split(y,seed)
    rows=[]
    for n in SIZES:
        s=sample(tr,y,n,seed)
        pred=predictions(old,x[s],centered(y[s]),x[np.r_[val,test]],1.,placebo)
        for split_name,idx,offset in [('val',val,0),('test',test,len(val))]:
            for k in METHODS:
                p=pred[k][offset:offset+len(idx)]
                correct=p.argmax(axis=1)==y[idx]
                rows.append(dict(source=source,target=target,seed=seed,n=n,split=split_name,
                                 method=k,accuracy=100.*float(np.mean(correct)),
                                 mse=float(np.mean(np.sum((p-centered(y[idx]))**2,axis=1)))))
    return rows


def save(name,rows):
    with (HERE/name).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def main():
    toy=artificial()
    save('synthetic.csv',toy)
    print('Verified',len(toy),'planted predictions across',len(SEEDS),'seeds.')
    assert not (read_task('yelp')[2] & read_task('amazon')[2])
    results=[]
    for source,target in [('amazon','yelp'),('yelp','amazon')]:
        for seed in SEEDS:
            old,placebo=fit_history(source,seed)
            results.extend(run_text(source,target,seed,old,placebo))
    save('transfer.csv',results)
    print('source -> target, n, test accuracy by method:',*METHODS)
    for target in ['yelp','amazon']:
        for n in SIZES:
            subset=[r for r in results if r['target']==target and r['n']==n and r['split']=='test']
            print(subset[0]['source'],'->',target,n,
                  *(round(float(np.mean([r['accuracy'] for r in subset if r['method']==m])),2)
                    for m in METHODS))
if __name__=='__main__':
    main()
