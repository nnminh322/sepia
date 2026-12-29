"""Fit only on task-tagged train prompts. No target strings are used in scoring."""
from features import *
from sklearn.covariance import oas
from sklearn.cluster import KMeans
from scipy.linalg import solve
from src.sigroute.router.router import TBDPENRouter
from collections import defaultdict
from scipy.linalg import svd

def mahal(parts,q,k):
    centers=[];res=[]
    for a in parts:
        i=KMeans(n_clusters=k,random_state=7,n_init=10).fit_predict(a) if k>1 else np.zeros(len(a),int)
        means=np.array([a[i==j].mean(0) for j in range(k)])
        centers.append(means);res.append(a-means[i])
    cov,alpha=oas(np.vstack(res),assume_centered=True)
    mu=np.vstack(centers)
    w=solve(cov,mu.T,assume_a='pos')
    return (q@w-.5*(mu*w.T).sum(1)).reshape(len(q),len(ORDER),k).max(2)

def subspace(parts,q):
    out=[]
    for x in parts:
        mean=x.mean(0)
        basis=svd(x-mean,full_matrices=False)[2][:32]
        diff=q-mean
        out.append(((diff@basis.T)**2).sum(1)-(diff**2).sum(1))
    return np.stack(out,1)

def run():
    meta=read(H/'index.csv')
    path=TMP/'acl/probe.npz'
    table=defaultdict(dict)
    for r in meta:
        key=(r['split'],r['task'],int(r['index']))
        assert r['view'] not in table[key]
        table[key][r['view']]=int(r['code'])
    testkeys=[key for key in table if key[0]=='test']
    assert len(testkeys)==720
    samples=[r for r in meta if r['split']=='test']
    assert len(samples)==3312
    arms={'full':['full','body','A','B','shared','swap'],'body':['body'],'clean':['clean'],'aug':['full','B','shared']}
    rows=[]
    with np.load(path) as a:
        assert a['tag'].item()==tag() and a['index'].item()==sha(H/'index.csv')
        for enc in ('lookup','t5'):
            X=a[enc].astype(float)
            for fit,tests in arms.items():
                start=time.time()
                held=[r for r in samples if r['view'] in tests]
                q=X[[int(r['code']) for r in held]]
                parts=[]
                for t in ORDER:
                    ids=[v for (sp,task,_),v in table.items() if task==t and sp=='train']
                    assert len(ids)==128
                    if fit=='aug':
                        ix=[v[k] for v in ids for k in ('full','A' if t in OTHER else 'full')]
                    else:ix=[v[fit] for v in ids]
                    parts.append(X[ix])
                matrices={'maha1':mahal(parts,q,1)}
                if enc=='t5':
                    matrices['maha5']=mahal(parts,q,5)
                    if fit=='full':
                        matrices['sub32']=subspace(parts,q)
                    sig=TBDPENRouter(d=1024,K=5,til_degradation=False,router_mode='copula',copula_rank=8,partition_seed=7,device='cpu')
                    for t,x in zip(ORDER,parts):
                        # No cross-task covariance in SigRoute. Never duplicate unchanged rows.
                        sig.add_task(t,x[::2] if fit=='aug' and t not in OTHER else x)
                    _,matrices['sig']=sig._copula_scores(q)
                for name,scores in matrices.items():
                    assert scores.shape==(len(held),15) and np.isfinite(scores).all()
                    for r,p in zip(held,scores):
                        t=r['task'];i=ORDER.index(t);j=int(np.argmax(p))
                        rows.append(dict(encoder=enc,router=name,fit=fit,view=r['view'],task=t,index=int(r['index']),
                                   expert=ORDER[j],margin=p[i]-np.max(np.delete(p,i))))
                    print(enc,name,fit,'errors',[(v,sum(r['task']!=r['expert'] for r in rows[-len(held):] if r['view']==v)) for v in tests],round(time.time()-start,1),flush=True)
    save(H/'routes.csv',rows)
    print('routes',len(rows),'features',sha(path),flush=True)
if __name__=='__main__':run()
