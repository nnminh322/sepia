"""Retrospective O4 study. The source decision only uses support folds/features."""
from pathlib import Path
import os, csv, json, hashlib
from collections import defaultdict
import numpy as np
from scipy.special import logsumexp
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent
S=ROOT.parent/'o4_sequential'
R=ROOT.parent/'o4_readout'
C=Path(os.environ.get('AGWORK',Path.home()/'Library/Caches/sepia-ag128'))/'cl_axis'
plan=json.loads((ROOT.parent/'o4_direct/design.json').read_text())
tasks=plan['order'][1:]
seeds=[7,27,47]
def read_csv(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def write(file,rows):
    with (ROOT/(file+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def gram(x):
    x=x-x.mean(0)
    return x@x.T
def ucenter(g):
    g=g.copy()
    np.fill_diagonal(g,0)
    n=len(g)
    r=g.sum(axis=1)
    g=g-(r[:,None]+r[None,:])/(n-2)+r.sum()/((n-1)*(n-2))
    np.fill_diagonal(g,0)
    return g
def sim(a,b):return np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b))
def support(a,b,y):
    x,w=[f['h'][:128].astype(float) for f in (a,b)]
    z,q=[f['z'][:128].astype(float) for f in (a,b)]
    i=np.arange(128)
    def nll(a):return (logsumexp(a,axis=1)-a[i,y]).mean()
    ga,gb=gram(x),gram(w)
    label=gram(np.eye(z.shape[1])[y])
    shift=np.linalg.norm(x.mean(0)-w.mean(0))
    return dict(direct_em=100*((q.argmax(1)==y).mean()-(z.argmax(1)==y).mean()),
                direct_nll=nll(z)-nll(q),gold_logp=(q[i,y]-z[i,y]).mean(),
                shift=shift,shift_rms=shift/np.sqrt(np.diag(ga).mean()),
                distortion=1-sim(ga,gb),align=sim(gb,label)-sim(ga,label),
                ualign=sim(ucenter(gb),ucenter(label))-sim(ucenter(ga),ucenter(label)))
def collect():
    out=[]
    digests={s:sha(S/'models'/f'{s}.npz') for s in seeds}
    for t in tasks:
        tr=plan['tasks'][t]['rows'][:128]
        with np.load(R/'heads'/f'{t}__base.npz') as h,np.load(R/'features'/f'{t}__base.npz') as a:
            assert list(h['seeds'])==seeds and list(h['labels'])==list(a['labels'])
            labels=list(a['labels'])
            y=np.array([labels.index(i['gold']) for i in tr])
            for i,s in enumerate(seeds):
                with np.load(S/f'seed{s}/{t}.npz') as f,np.load(C/f'{s}_{t}.npz') as b:
                    assert b['sha']==digests[s] and b['src']==sha(ROOT/'collect.py')
                    assert list(b['idx'])==list(a['idx'][:128])==[r['index'] for r in tr]
                    assert list(b['labels'])==labels==list(json.loads(f['code'].item()))
                    assert np.array_equal(h['folds'][i],f['folds'])
                    r=dict(task=t,seed=s,**support(a,b,y))
                    for m in ('linear','residual'):
                        l,k=h[m+'_cv'][i],f[m+'_loss']
                        assert l.argmin()==h[m+'_choice'][i] and k.argmin()==f[m+'_choice']
                        r[m+'_cv']=l.min()-k.min()
                        if m=='linear':r['fixed_penalty']=l[3]-k[3]
                    out.append(r)
    write('support',out)
    return out
def assess(out):
    cs=defaultdict(list)
    for r in read_csv(S/'predictions.csv'):cs[r['task'],int(r['seed'])].append(r)
    metrics={(r['task'],int(r['seed'])):r for r in read_csv(S/'by_seed.csv')}
    signals=list(out[0])[2:]
    pairs={}; by_task=[]
    for t in tasks:
        rows=[r for r in out if r['task']==t]
        truth=plan['tasks'][t]['rows'][128:]
        acc=defaultdict(list)
        for r in rows:
            key=t,r['seed']
            test=cs[key]
            assert len(truth)==len(test)
            assert all((int(x['index']),x['group'],x['gold'])==(u['index'],u['group'],u['gold']) for x,u in zip(test,truth))
            for m in ['linear','base_linear','residual','base','lora']:
                a=np.array([q['gold']==q[m] for q in test],float)*100
                assert np.isclose(a.mean(),float(metrics[key][m]))
                acc[m].append(a)
                r[m]=a.mean()
            r['gain']=r['linear']-r['base_linear']
            r['selected']=int(r['linear_cv']>0)
            r['selected_em']=r['linear'] if r['selected'] else r['base_linear']
        pairs[t]={m:np.stack(a) for m,a in acc.items()}
        by_task.append(dict(task=t,**{k:np.mean([r[k] for r in rows]) for k in list(rows[0])[2:]},
                            n_selected=sum(r['selected'] for r in rows)))
    write('matched',out)
    write('by_task',by_task)
    def val(k):return np.array([r[k] for r in by_task])
    def sign(x):return np.sign(np.round(x,10))
    corrs=[]
    for k in signals:
        s=sign(val(k))*sign(val('gain'))
        corrs.append(dict(signal=k,rho=spearmanr(val(k),val('gain')).statistic,
                           same=sum(s>0),opposite=sum(s<0),tied=sum(s==0)))
    write('signals',corrs)
    N=20000
    rng=np.random.default_rng(713420)
    weights=rng.multinomial(3,[1/3]*3,size=N)/3
    samples={}
    for t in tasks:
        n=pairs[t]['linear'].shape[1]
        draws=rng.multinomial(n,np.full(n,1/n),size=N)/n
        for m,v in pairs[t].items():samples[t,m]=(draws@v.T)*weights
    scores=[]
    for kind,base,m in [('linear','base_linear','linear'),('residual','base','residual')]:
        def vector(k):return np.array([r[k] for r in out]).reshape(len(tasks),3)
        bm,mm=vector(base),vector(m)
        zero=np.zeros_like(bm)
        rules=dict(backbone=zero,random_expected=zero+.5,mnli=zero+1)
        if kind=='linear':
            for k in ['direct_em','direct_nll','gold_logp','align','ualign','fixed_penalty']:rules[k]=1.*(vector(k)>0)
        rules['cv']=1.*(vector(kind+'_cv')>0)
        rules['test_oracle']=1.*(mm>bm)
        for name,p in rules.items():
            sel=(1-p)*bm+p*mm
            line=dict(head=kind,rule=name,em=sel.mean(),n_mnli=p.sum(),**{f'seed{s}':sel[:,i].mean() for i,s in enumerate(seeds)})
            ref=np.sign(np.round((mm-bm).mean(1),9))
            choice=np.sign(p.mean(1)-.5)
            line.update(same_majority=sum(ref*choice>0),opposite_majority=sum(ref*choice<0),tie_majority=sum(ref*choice==0))
            for lbl,k in [('base',base),('mnli',m),('fresh','lora')]:
                diff=(sel-vector(k)).mean(1)
                boot=np.mean([((1-p[i])*samples[t,base]+p[i]*samples[t,m]-samples[t,k]).sum(1) for i,t in enumerate(tasks)],0)
                line['vs_'+lbl]=np.mean(diff)
                line['low_'+lbl],line['high_'+lbl]=np.percentile(boot,[2.5,97.5])
            scores.append(line)
            print(kind,name,*[round(line[q],3) for q in ['em','n_mnli','vs_mnli','low_mnli','high_mnli','vs_fresh']])
    write('policies',scores)
    print('fresh',vector('lora').mean())
if __name__=='__main__':assess(collect())
