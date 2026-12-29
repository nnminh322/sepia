"""CPU scoring only, batch 1 on precomputed vectors. No inference quality above 15 slots."""
from features import *
from routes import oas,solve,TBDPENRouter
import copy,platform,subprocess

def main():
    f=np.load(TMP/'acl/probe.npz')
    assert f['tag'].item()==tag() and f['index'].item()==sha(H/'index.csv')
    tab=read(H/'index.csv')
    z=f['t5'].astype(float)
    x=[z[[int(r['code']) for r in tab if r['split']=='train' and r['task']==t and r['view']=='full']] for t in ORDER]
    query=z[[int(r['code']) for r in tab if r['split']=='test' and r['view']=='full']]
    q=np.random.default_rng(120026).permutation(query)[:104]
    base=TBDPENRouter(d=1024,K=5,til_degradation=False,router_mode='copula',copula_rank=8,partition_seed=7,device='cpu')
    for t,part in zip(ORDER,x):base.add_task(t,part)
    measures=[];details=[]
    machine=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
    for n in [5,15,50,100]:
        # Separately allocated copies, not additional tasks. Only measure the scoring path.
        sig=copy.copy(base)
        sig._expert_ids=[f'x{j}' for j in range(n)]
        sig._stats={k:copy.deepcopy(base._stats[ORDER[j%15]]) for j,k in enumerate(sig._expert_ids)}
        parts=x[:min(15,n)]
        mu=np.array([v.mean(0) for v in parts])
        cov,_=oas(np.vstack([v-a for a,v in zip(mu,parts)]),assume_centered=True)
        w=solve(cov,mu.T,assume_a='pos')
        w=np.ascontiguousarray(w[:,np.arange(n)%len(parts)])
        offset=-.5*(mu[np.arange(n)%len(parts)]*w.T).sum(1)
        outputs={}
        for kind in ['maha1','sig']:
            fun=(lambda v:int((v@w+offset).argmax())) if kind=='maha1' else (lambda v:int(sig._copula_scores(v)[1].argmax()))
            ms=[];pred=[]
            for j,row in enumerate(q):
                arr=row[None,:]
                start=time.perf_counter_ns()
                guess=fun(arr)
                spent=(time.perf_counter_ns()-start)/1e6
                pred.append(guess)
                if j>=8:
                    ms.append(spent)
                    details.append(dict(router=kind,slots=n,query=j-8,ms=spent))
            if n==15:
                outputs[kind]=[ORDER[k] for k in pred]
                expect=[r['expert'] for r in read(H/'routes.csv') if r['encoder']=='t5' and r['fit']=='full' and r['view']=='full' and r['router']==kind]
                assert list(np.random.default_rng(120026).permutation(expect)[:104])==outputs[kind]
            measures.append(dict(cpu=machine,router=kind,slots=n,distinct=min(n,15),batch=1,n=len(ms),p50_ms=np.median(ms),p95_ms=np.quantile(ms,.95)))
            print(measures[-1],flush=True)
    save(H/'time.csv',measures);save(H/'timings.csv',details)
if __name__=='__main__':main()
