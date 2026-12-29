"""Follow-up ablation of center count and covariance. Final pool only."""
from pathlib import Path
import argparse
import numpy as np
from sklearn.cluster import KMeans
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from probe import load,export,HERE

def test(data,fold):
    counts=(1,5)
    groups={k:[] for k in counts}
    metric={k:np.zeros((1024,1024)) for k in counts}
    for t,(x,f) in data.items():
        fit=x[f!=fold].astype(np.float64)
        for k in counts:
            lab=KMeans(n_clusters=k,n_init=10,random_state=42).fit_predict(fit) if k>1 else np.zeros(len(fit))
            mu=np.array([fit[lab==m].mean(0) for m in range(k)])
            groups[k].append(mu)
            residual=fit-mu[lab.astype(int)]
            metric[k]+=residual.T@residual
    z=np.concatenate([x[f==fold] for x,f in data.values()]).astype(np.float64)
    y=np.concatenate([np.full((f==fold).sum(),i) for i,(_,f) in enumerate(data.values())])
    rows=[]
    for source in counts:
        L=np.linalg.cholesky(metric[source])
        for shape in ('full','diagonal'):
            def transform(a):
                if shape=='diagonal':
                    return a/np.sqrt(metric[source].diagonal())
                return solve_triangular(L,a.T,lower=True).T
            q=transform(z)
            for k in counts:
                centers=transform(np.vstack(groups[k]))
                pred=cdist(q,centers,'sqeuclidean').argmin(1)//k
                for i,t in enumerate(data):
                    mask=y==i
                    rows.append(dict(fold=fold,scatter_K=source,centers=k,shape=shape,task=t,n=int(mask.sum()),
                                     errors=int((mask&(pred!=i)).sum())))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cache',type=Path)
    args=p.parse_args()
    rows=[]
    with threadpool_limits(limits=1):
        data=load(args.cache,HERE)
        for f in range(3):
            rows.extend(test(data,f))
    export(HERE/'metric.csv',rows)
