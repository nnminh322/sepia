"""What did the teacher selector actually choose on the train caches?"""
from design import *
from fit import TBDPENRouter
from src.sigroute.router.router import _copula_raw_logpdf, _copula_logsumexp
from src.sigroute.expert.directed_teacher import DirectedReclaimController, DRConfig
from collections import Counter
import re

def select(router,t,x,j):
    ctrl=DirectedReclaimController(router,ORDER,j,DRConfig(enabled=True,log=False,tau_g=.8))
    log=(RUN/f'{j+1}-{t}'/'train.log').read_text(errors='replace')
    match=re.search(r'\[DR\] task=\w+ \(idx \d+\): (\d+)/(\d+) old pairs active',log)
    assert match and tuple(map(int,match.groups()))==(sum(ctrl.active.values()),j)
    def scores(comp):
        return _copula_logsumexp(np.column_stack([_copula_raw_logpdf(x,c) for c in comp]))/x.shape[1]
    a=np.column_stack([scores(router._stats[u].components) for u in ORDER[:j+1]])
    top=a[:,:j].argmax(1)
    use=np.array(list(ctrl.active.values()))[top]
    prox=1/(1+np.exp(a[:,j]-a[np.arange(len(x)),top]))
    check=np.linspace(0,len(x)-1,32).astype(int)
    slot,p=ctrl.assign_teacher(x[check])
    np.testing.assert_array_equal(np.where(use,top,-1)[check],slot)
    np.testing.assert_allclose((use*prox)[check],p,atol=2e-6)
    return ctrl,top,use,prox

def main():
    verify()
    router=TBDPENRouter(d=1024,K=5,til_degradation=False,router_mode='copula',copula_rank=8,partition_seed=7,device='cpu')
    results=[]
    pairs=[]
    for j,t in enumerate(ORDER):
        x=train_cache(t).astype(float)
        router.add_task(t,x)
        if not j:continue
        ctrl,top,use,prox=select(router,t,x,j)
        valid=top[use]
        counts=Counter(valid)
        mode,n=counts.most_common(1)[0] if counts else (None,0)
        def stat(q):return float(np.quantile(prox[use],q)) if n else ''
        row=dict(stage=j+1,task=t,n=len(x),active_pairs=sum(ctrl.active.values()),assigned=len(valid),
            unique=len(counts),modal_teacher=ORDER[mode] if n else '',modal_count=n,
            p05=stat(.05),p50=stat(.5),p95=stat(.95),mean_prox=float(prox[use].mean()) if n else '')
        results.append(row)
        for i,u in enumerate(ORDER[:j]):
            pairs.append(dict(task=t,teacher=u,overlap=ctrl.overlap[u],eligible=int(ctrl.active[u]),top=int((top==i).sum()),assigned=counts[i]))
        print(row,flush=True)
        np.savez(TMP/f'select-{t}.npz',top=top,use=use,prox=prox)
    save('teachers.csv',results)
    save('teacher_pairs.csv',pairs)
if __name__=='__main__':main()
