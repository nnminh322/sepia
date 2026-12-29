"""Standalone paired analysis of canonical-label predictions. Only numpy and scipy required."""
from pathlib import Path
import csv,json,sys,hashlib,os,itertools,collections
import numpy as np
from scipy.special import logsumexp
from scipy.stats import rankdata
P=Path(__file__).resolve().parent
pred=P/'pred'
design=json.loads((P/'design.json').read_text())
seeds=design['seed'];draws=[0,1];tasks=list(design['targets'])
arms=['ind','related','shuffle','other']
stages=[(16,4),(32,8),(64,8),(64,16),(128,32)]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def tab(path):
    with path.open() as f:return list(csv.DictReader(f))
def store(name,rows):
    if not rows:return
    path=P/(name+'.csv')
    with path.with_suffix('.tmp').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader();out.writerows(rows)
    path.with_suffix('.tmp').replace(path)
def load(name):
    with np.load(pred/(name+'.npz')) as z:return dict(z)
def auc(z,y):
    # Differences of log scores cancel fixed per-input offsets. Macro over class pairs.
    values=[]
    for i,j in itertools.combinations(range(z.shape[1]),2):
        q=(y==i)|(y==j);n=int((y==i).sum());m=int((y==j).sum())
        if n*m==0:continue
        r=rankdata((z[:,i]-z[:,j])[q])
        values.append((r[y[q]==i].sum()-n*(n+1)/2)/(n*m))
    return 100*np.mean(values)
def audit(check_weights=False):
    assert sha(P/'plan.md')==design['protocol']
    for t in tasks:
        dd=design['targets'][t]
        for s in seeds:
            src=dd['source']
            a=json.loads((P/f'shuffle_{src}_{s}.json').read_text())
            assert sorted(a['assign'])==list(range(128)) and a['src']==src and a['seed']==s
        assert len(set(dd['test']))==len(dd['test'])
        assert len(set(dd['draws'][0]['idx'])&set(dd['draws'][1]['idx']))==(6 if t=='cb' else 0)
        for draw,s in itertools.product(draws,seeds):
            ref=None
            for arm in arms:
                key=f'{t}-{draw}-{s}-{arm}'
                path=P/'runs'/f'{key}.json'
                if not path.exists():continue
                d=json.loads(path.read_text())
                assert d['version']==sha(P/'engine.py')+sha(P/'design.json')
                assert [(a['n'],a['k']) for a in d['stages']]==stages
                trace=[]
                for a in d['stages']:
                    n,k=a['n'],a['k']
                    name=f'{key}-{n}-{k}.npz'
                    assert sha(pred/name)==a['pred']
                    if check_weights:assert sha(Path(os.environ['AGWORK'])/'transfer4/weights'/name)==a['weights']
                    ix=[b['indices'] for b in a['trace']]
                    assert len(ix)==k and all(len(b)==8 for b in ix)
                    assert all(sorted(sum(ix[i:i+n//8],[]))==list(range(n)) for i in range(0,k,n//8))
                    trace.append(ix)
                if ref is None:ref=trace
                assert ref==trace
    print('Training traces and hashes OK')
def metrics(a,y,idx,selected,t,s,head=None):
    m=len(y);assert np.array_equal(a['y'][:m],y) and np.array_equal(a['idx'][:m],idx)
    z=a[head+'_z' if head else 'scores'][:m].astype(float)
    assert np.isfinite(z).all()
    p=a[head or 'forced'][:m]
    assert np.array_equal(p,z.argmax(1))
    f=(p==y)*100.
    lse=logsumexp(z,axis=1);gold=z[np.arange(m),y]
    assert np.isfinite(gold).all()
    cond=lse-gold
    met=dict(forced=f,cond_nll=cond,auc=np.asarray([auc(z,y)]))
    if head:
        # A closed-set readout always emits a legal class. No generative score is assigned.
        rg=f.copy()
    else:
        g=a['greedy'][:m]
        assert np.all((-1<=g)&(g<z.shape[1])) and lse.max()<.0002, lse.max()
        rg=(g==y)*100.
        met.update(greedy=rg.copy(),invalid=(g==-1)*100.,format_nll=-lse,nll=-gold)
        np.testing.assert_allclose(met['format_nll']+cond,met['nll'],atol=1e-7)
    rf=f.copy()
    if selected is not None:
        for u in set(selected)-{t}:
            miss=np.flatnonzero(selected==u)
            wrong=load(f'wrong-{t}-{s}-{u}')
            lookup={r:j for j,r in enumerate(wrong['idx'])}
            rows=[lookup[v] for v in idx[miss]]
            assert np.array_equal(wrong['y'][rows],y[miss])
            rg[miss]=(wrong['greedy'][rows]==y[miss])*100.
            # Forced is a diagnostic with the true target's label set even on a routing miss.
            rf[miss]=(wrong['forced'][rows]==y[miss])*100.
        met.update(routed_emit=rg,routed_forced=rf,route=100.*(selected==t))
    return met
def mean(v):return float(np.mean(v))
def main():
    partial='--partial' in sys.argv
    audit('--weights' in sys.argv)
    routes={}
    if (P/'routes.csv').exists():
        routes={(r['t'],int(r['draw']),int(r['n']),int(r['index'])):r['pred'] for r in tab(P/'routes.csv')}
        assert len(routes)==8*sum(len(design['targets'][t]['test']) for t in tasks)
    elif not partial:raise RuntimeError('missing routes')
    records=[];summary=[];diffs=[];signs=[]
    cols=['forced','greedy','invalid','format_nll','cond_nll','nll','auc','route','routed_emit','routed_forced']
    for t in tasks:
        test=design['targets'][t]['test']
        for n,k in stages:
            ready=[(i,s) for i,s in itertools.product(draws,seeds) if all((P/'runs'/f'{t}-{i}-{s}-{a}.json').exists() for a in arms)]
            if not partial:assert len(ready)==4
            if not ready:continue
            for scope in (['common','full'] if n==128 else ['common']):
                idx=np.array(test if scope=='full' else test[:96])
                y=load(f'{t}-{ready[0][0]}-{ready[0][1]}-ind-{n}-{k}')['y'][:len(idx)]
                group=dict(t=t,n=n,k=k,scope=scope,m=len(idx))
                data=collections.defaultdict(list)
                for draw,s in ready:
                    sel=np.array([routes[t,draw,n,int(i)] for i in idx]) if routes else None
                    def add(arm,a,h=None):
                        met=metrics(a,y,idx,sel,t,s,h)
                        data[arm].append(met)
                        records.append(dict(**group,draw=draw,seed=s,arm=arm,**{q:mean(met[q]) if q in met else '' for q in cols}))
                    for arm in arms:add(arm,load(f'{t}-{draw}-{s}-{arm}-{n}-{k}'))
                    for a in ('related','shuffle','other','base'):
                        name=f'direct-{t}-{s}-{a}'
                        if partial and not (pred/(name+'.npz')).exists():continue
                        add('direct_'+a,load(name))
                    for tag in ('','base-','shuffle-'):
                        name=f'{tag}head-{t}-{draw}-{s}-{n}'
                        if partial and not (pred/(name+'.npz')).exists():continue
                        z=load(name)
                        for h in ['head','linear','scores']:add(tag.replace('-','_')+h,z,h)
                for a,vals in data.items():
                    if len(vals)!=len(ready):continue
                    summary.append(dict(**group,runs=len(vals),arm=a,**{q:mean([v[q] for v in vals]) if q in vals[0] else '' for q in cols}))
                pairs=[('related',b) for b in ['ind','shuffle','other','head','direct_related','base_head']]+[('head',b) for b in ['base_head','shuffle_head','direct_related','scores']]+[('direct_related',b) for b in ['direct_shuffle','direct_base']]+[('linear','base_linear'),('linear','shuffle_linear'),('shuffle','ind')]
                rng=np.random.default_rng(27109+len(idx))
                boot=rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),10000)/len(idx) if scope=='full' else None
                for a,b in pairs:
                    if len(data[a])!=len(ready) or len(data[b])!=len(ready):continue
                    for q in cols:
                        if q in ['auc','route'] or q not in data[a][0] or q not in data[b][0]:continue
                        delta=np.stack([l[q]-r[q] for l,r in zip(data[a],data[b])])
                        dr=delta.mean(1); avg=delta.mean(0)
                        lb,ub=np.percentile(boot@avg,[2.5,97.5]) if boot is not None else ('','')
                        g=dict(**group,a=a,b=b,metric=q)
                        diffs.append(dict(**g,runs=len(ready),delta=mean(dr),lo=lb,hi=ub,positive=sum(dr>0),tie=sum(dr==0),minimum=dr.min(),maximum=dr.max()))
                        for (draw,s),v in zip(ready,dr):signs.append(dict(**g,draw=draw,seed=s,delta=v))
                if scope=='full':
                    print(t,len(ready),{r['arm']:round(r['forced'],2) for r in summary if r['t']==t and r['scope']==scope and r['arm'] in arms+['head','base_head','direct_related','shuffle_head']})
    for name,rows in zip(['per_run','results','deltas','paired'],[records,summary,diffs,signs]):
        store(('partial_' if partial else '')+name,rows)
    if not partial:
        assert len(summary)==4*6*17 and len(records)==4*len(summary)
        print('All 64 runs verified')
if __name__=='__main__':main()
