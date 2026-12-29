"""Exploratory T5 routing ablation on cached train rows only. See README.md."""
import argparse, csv, hashlib, json, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import logsumexp
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from src.sigroute.router.router import TBDPENRouter, BayesianPrototypeStatistics
from src.sigroute.copula.factor import fit_factor
from src.sigroute.signature.scoring import component_raw_logpdf

def load(cache, out):
    config=ROOT/'data/t5_configs/gen_script_long_order4_t5_configs/yahoo/test_tasks.json'
    order=[v['dataset name'] for v in json.loads(config.read_bytes())['Long_Sequence']]
    assert len(set(order))==len(order)==15
    data, manifest={},[]
    for name in order:
        p=cache/name/'train.npz'
        raw=ROOT/'data/CL_Benchmark/Long_Sequence'/name/'train.json'
        with np.load(p,allow_pickle=False) as table:
            x=table['embeddings']
        assert x.shape==(len(json.loads(raw.read_bytes())['Instances']),1024)
        assert np.isfinite(x).all() and x.dtype==np.float32
        # One group for identical stored vectors, including across tasks.
        keys=[hashlib.sha256(row.tobytes()).digest() for row in x]
        fold=np.array([int.from_bytes(k[:8],'big')%3 for k in keys])
        assert set(fold)=={0,1,2}
        data[name]=(x,fold)
        manifest.append(dict(task=name,n=len(x),unique=len(set(keys)),
                         npz_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                         train_sha256=hashlib.sha256(raw.read_bytes()).hexdigest()))
    export(out/'inputs.csv',manifest)
    return data

def export(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def build(data,fold):
    router=TBDPENRouter(d=1024,K=5,til_degradation=False,router_mode='copula',
                       copula_rank=8,partition_seed=42,device='cpu')
    factors,large,means=[],[],[]
    covariance=np.zeros((1024,1024))
    for name,(x,assignment) in data.items():
        fit=x[assignment!=fold].astype(np.float64)
        stats=router.add_task(name,fit)
        # Recover the exact original assignments, check even when Lloyd stops early.
        group=KMeans(n_clusters=5,random_state=42,n_init=10).fit_predict(fit)
        assert len(stats.components)==5
        means.append(fit.mean(0))
        for c in stats.components:
            rows=fit[group==c.component_id]
            assert len(rows)==c.n and np.array_equal(rows.mean(0),c.mu)
            delta=rows-c.mu
            covariance+=delta.T@delta
            factors.append(fit_factor(delta/np.sqrt(c.scale_diag),8,1024))
        other=BayesianPrototypeStatistics(name,til_degradation=False)
        other.fit(fit,K=10,partition_seed=42)
        large.append(other.components)
    # Cholesky whitening. Omitting the common covariance divisor leaves argmin unchanged.
    white=np.linalg.inv(np.linalg.cholesky(covariance)).T
    centers=np.stack([c.mu for stats in router.signatures.values() for c in stats.components])
    wc=centers@white
    def score(rows):
        z=rows.astype(np.float64)
        s0,s8=router._copula_scores(z)
        scores={'L2':-cdist(z,means,'sqeuclidean'),
                'L2_K5':-cdist(z,centers,'sqeuclidean').reshape(len(z),15,5).min(2),
                'shared_K5':-cdist(z@white,wc,'sqeuclidean').reshape(len(z),15,5).min(2),
                't_K5':s0,'submitted_K5_r8':s8}
        diag,full,ten=[],[],[]
        for i,stats in enumerate(router.signatures.values()):
            raw,cor=[],[]
            for j,c in enumerate(stats.components):
                g=(z-c.mu)/np.sqrt(c.scale_diag)
                e=np.log(c.pi)-.5*(np.log(2*np.pi*c.scale_diag).sum()+(g*g).sum(1))
                raw.append(e)
                cor.append(e+factors[5*i+j].correction(g))
            diag.append(logsumexp(raw,axis=0))
            full.append(logsumexp(cor,axis=0))
            ten.append(logsumexp([component_raw_logpdf(z,c) for c in large[i]],axis=0))
        scores.update(Gaussian_K5=np.stack(diag,1)/1024,Gaussian_K5_r8=np.stack(full,1)/1024,
                      t_K10=np.stack(ten,1)/1024)
        assert all(s.shape==(len(rows),15) and np.isfinite(s).all() for s in scores.values())
        return scores
    return score

def evaluate(fold,data,workers):
    query=np.concatenate([x[f==fold] for x,f in data.values()])
    gold=np.concatenate([np.full((f==fold).sum(),i) for i,(_,f) in enumerate(data.values())])
    print('fold',fold,'n',len(query),flush=True)
    score=build(data,fold)
    print('fitted',fold,flush=True)
    with ThreadPoolExecutor(workers) as pool:
        chunks=list(pool.map(score,[query[a:a+192] for a in range(0,len(query),192)]))
    scores={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    submitted=scores['submitted_K5_r8'].argmax(1)
    results=[]
    for method,s in scores.items():
        pred=s.argmax(1)
        print(method,int((pred!=gold).sum()),flush=True)
        for i,name in enumerate(data):
            mask=gold==i
            # Paired changes in task-ID correctness moving from submitted to this router.
            corrected=np.sum(mask&(pred==gold)&(submitted!=gold))
            broken=np.sum(mask&(pred!=gold)&(submitted==gold))
            results.append(dict(fold=fold,method=method,task=name,n=int(mask.sum()),
                         errors=int((mask&(pred!=gold)).sum()),fixed=int(corrected),broken=int(broken),
                         changed=int((mask&(pred!=submitted)).sum())))
    return results

def summarize(rows):
    out=[]
    for method in dict.fromkeys(r['method'] for r in rows):
        subset=[r for r in rows if r['method']==method]
        metrics={key:sum(int(r[key]) for r in subset) for key in ['n','errors','fixed','broken','changed']}
        err=[]
        for t in set(r['task'] for r in subset):
            tasks=[r for r in subset if r['task']==t]
            err.append(sum(int(r['errors']) for r in tasks)/sum(int(r['n']) for r in tasks))
        out.append(dict(method=method,**metrics,macro_error_pct=round(float(np.mean(sorted(err)))*100,5)))
    ref=next(r['errors'] for r in out if r['method']=='submitted_K5_r8')
    for r in out:
        assert ref-r['fixed']+r['broken']==r['errors']
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cache',type=Path)
    p.add_argument('--out',type=Path,default=HERE)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    data=load(args.cache,args.out)
    with threadpool_limits(limits=1):
        results=[]
        for f in range(3):
            part=evaluate(f,data,args.workers)
            results.extend(part)
            export(args.out/f'fold{f}.csv',part)
        export(args.out/'comparison.csv',summarize(results))
