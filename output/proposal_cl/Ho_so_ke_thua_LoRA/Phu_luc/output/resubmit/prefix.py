"""Check the multicenter control under actual prefix covariance updates.
This is a diagnostic with cached train embeddings, not a full EPI reproduction.
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits
from probe import ROOT, HERE, load, export

def experiment(data, order, fold, stats, name):
    scatter=np.zeros((1024,1024))
    centers=[]
    queries=[]
    rows=[]
    n_old=0
    for i,task in enumerate(order):
        x,f=data[task]
        queries.append(x[f==fold].astype(np.float64))
        if not i:
            past=np.zeros(0,dtype=int)
        mean,part=stats[task]
        centers.append(mean)
        scatter+=part
        if i==0:
            n_old=len(queries[0])
            past=np.zeros(n_old,dtype=int)
            continue
        z=np.vstack(queries)
        c=np.vstack(centers)
        y=np.repeat(np.arange(i+1),list(map(len,queries)))
        # Equivalent to squared Mahalanobis after dropping the row-specific constant.
        w=cho_solve(cho_factor(scatter),c.T)
        sim=(2*(z@w)-(c*w.T).sum(1)).reshape(len(z),i+1,5).max(2)
        curr=sim.argmax(1)
        old=curr[:n_old]
        diff=old!=past
        assert len(past)==len(old)
        rows.append(dict(order=name,fold=fold,stage=i+1,added=task,n=len(z),
                       errors=int((curr!=y).sum()),old_n=n_old,changed=int(diff.sum()),
                       old_to_old=int((diff&(old!=i)).sum()),old_to_new=int((old==i).sum()),
                       lost=int(((past==y[:n_old])&(old!=y[:n_old])).sum()),
                       gained=int(((past!=y[:n_old])&(old==y[:n_old])).sum())))
        n_old=len(z)
        past=curr
    return rows

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('cache',type=Path)
    args=ap.parse_args()
    data=load(args.cache,HERE)
    rows=[]
    with threadpool_limits(limits=1):
        for fold in range(3):
            stats={}
            for t,(x,f) in data.items():
                a=x[f!=fold].astype(np.float64)
                labels=KMeans(n_clusters=5,n_init=10,random_state=42).fit_predict(a)
                c=np.array([a[labels==k].mean(0) for k in range(5)])
                residual=a-c[labels]
                stats[t]=(c,residual.T@residual)
            for ident,final in [(3,'wic'),(4,'yahoo')]:
                path=ROOT/f'data/t5_configs/gen_script_long_order{ident}_t5_configs/{final}/test_tasks.json'
                order=[v['dataset name'] for v in json.loads(path.read_bytes())['Long_Sequence']]
                assert set(order)==set(data)
                rows.extend(experiment(data,order,fold,stats,ident))
            print('prefix check',fold,rows[-1],flush=True)
    export(HERE/'prefix.csv',rows)
