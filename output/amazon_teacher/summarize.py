"""Summarize three paired arms. Never mix the retrospective bridge and new data."""
import numpy as np
from scipy.stats import t
from audit import HERE, DRAWS, SEEDS, LEGACY, ARMS, LABELS, audit, read, save, check_predictions
from itertools import product
from collections import Counter

CONTRASTS=[('yelp','base'),('yelp','none'),('base','none')]
METRICS=['em_pp','forced_pp','nll']
def scores(rows):
    return np.array([[100*int(r['em']),100*int(r['forced_em']),float(r['nll'])] for r in rows])
def report(rows):
    return {**dict(zip(METRICS,scores(rows).mean(axis=0))), 'correct':sum(int(r['em']) for r in rows),
            'n':len(rows),'invalid':sum(int(r['invalid']) for r in rows),
            'unfinished':sum(int(r['unfinished']) for r in rows)}

def get(p,arm,split):
    if split=='pooled':return p[arm]['original']+p[arm]['confirm']
    return p[arm][split]

def tensor(allpred,draws,seeds,split,arms=ARMS):
    """draw × seed × arm × example × metric, aligned by sorted source row within split."""
    return np.array([[[scores(get(allpred[d,s],arm,split)) for arm in arms] for s in seeds] for d in draws])

def bootstrap(effects,n_iter=20000):
    # Same random weights for all contrasts/metrics. Sample the three axes independently,
    # preserving the shared test cases and student seeds in the original crossed experiment.
    rng=np.random.default_rng(896417)
    nd,ns,ni,nc,nm=effects.shape
    sample=[]
    for start in range(0,n_iter,200):
        b=min(200,n_iter-start)
        def resample(n):return rng.multinomial(n,[1/n]*n,size=b)/n
        wd,ws,wi=resample(nd),resample(ns),resample(ni)
        w=(wd[:,:,None]*ws[:,None,:]).reshape(b,-1)
        avg=(w@effects.reshape(nd*ns,-1)).reshape(b,ni,nc*nm)
        sample.append(np.einsum('bi,bij->bj',wi,avg).reshape(b,nc,nm))
    return np.quantile(np.concatenate(sample),[.025,.975],axis=0)

def analyze(allpred,draws,seeds,split,arms=ARMS,contrasts=CONTRASTS):
    x=tensor(allpred,draws,seeds,split,arms)
    assert x.shape==(len(draws),len(seeds),3,384 if split in ('new','pooled') else 192,3)
    main=split=='new'
    deltas=np.stack([x[:,:,arms.index(a)]-x[:,:,arms.index(b)] for a,b in contrasts],axis=-2)
    assert np.allclose(deltas[:,:,:,0]+deltas[:,:,:,2],deltas[:,:,:,1])
    boot=bootstrap(deltas) if main else None
    out=[];per_pair=[];per_block=[];averages=[]
    for i,arm in enumerate(arms):
        for j,metric in enumerate(METRICS):
            cell=x[:,:,i,:,j].mean(axis=2)
            averages.append(dict(split=split,arm=arm,metric=metric,mean=cell.mean(),sd_cells=cell.std(ddof=1),
                             no_seed7=cell[:,1:].mean(),n_pairs=cell.size))
    for c,(a,b) in enumerate(contrasts):
        for j,metric in enumerate(METRICS):
            effect=deltas[:,:,:,c,j]
            pair=effect.mean(axis=2)
            blocks=pair.mean(axis=1) if main else pair[0]
            m=blocks.mean()
            half=t.ppf(.975,len(blocks)-1)*blocks.std(ddof=1)/np.sqrt(len(blocks))
            tol=1e-10
            stat=dict(split=split,contrast=a+'-'+b,metric=metric,delta=m,lo95=m-half,hi95=m+half,
                  unit='draw' if main else 'seed',positive_blocks=int((blocks>tol).sum()),
                  tied_blocks=int((abs(blocks)<=tol).sum()),negative_blocks=int((blocks < -tol).sum()),
                  positive_pairs=int((pair>tol).sum()),tied_pairs=int((abs(pair)<=tol).sum()),
                  negative_pairs=int((pair < -tol).sum()),no_seed7=pair[:,1:].mean(),
                  loo_low=min(np.delete(blocks,i).mean() for i in range(len(blocks))),
                  loo_high=max(np.delete(blocks,i).mean() for i in range(len(blocks))),
                  boot_lo95=boot[0,c,j] if main else '',boot_hi95=boot[1,c,j] if main else '')
            out.append(stat)
            for p,q in product(range(len(draws)),range(len(seeds))):
                e=effect[p,q]
                per_pair.append(dict(split=split,draw=draws[p],seed=seeds[q],contrast=a+'-'+b,metric=metric,
                                     delta=pair[p,q],increases=int((e>0).sum()),decreases=int((e<0).sum()),equal=int((e==0).sum())))
            for axis,values in [('draw',draws),('seed',seeds)]:
                for v,block in enumerate(values):
                    sub=x[v,:,:,:,j] if axis=='draw' else x[:,v,:,:,j]
                    per_block.append(dict(split=split,axis=axis,block=block,contrast=a+'-'+b,metric=metric,
                           delta=(pair[v,:] if axis=='draw' else pair[:,v]).mean(),
                           **{arm:sub[:,i,:].mean() for i,arm in enumerate(arms)}))
    return averages,out,per_pair,per_block

def main():
    allpred,refs=audit()
    runs=[]; by_label=[]; distributions=[]
    tables=[[],[],[],[]]
    for split in ['new','pooled','original','confirm']:
        draws,seeds=(DRAWS,SEEDS) if split=='new' else (['D0'],LEGACY)
        for dest,values in zip(tables,analyze(allpred,draws,seeds,split)):dest.extend(values)
        for d,s,arm in product(draws,seeds,ARMS):
            records=get(allpred[d,s],arm,split)
            runs.append(dict(split=split,draw=d,seed=s,arm=arm,**report(records)))
            counts=Counter(r['pred'] for r in records)
            top,n=counts.most_common(1)[0]
            distributions.append(dict(split=split,draw=d,seed=s,arm=arm,most_frequent=top,top_count=n,
                            top_share_pp=100*n/len(records),n=len(records),
                            **{label:counts[label] for label in LABELS},
                            invalid=sum(int(r['invalid']) for r in records)))
        for arm,label in product(ARMS,LABELS):
            cases=[r for d,s in product(draws,seeds) for r in get(allpred[d,s],arm,split) if r['gold']==label]
            by_label.append(dict(split=split,arm=arm,label=label,**report(cases)))
    for name,table in zip(['summary','contrasts','pairs','blocks'],tables):save(name+'.csv',table)
    save('runs.csv',runs)
    save('by_label.csv',by_label)
    save('distributions.csv',distributions)
    teachers=[]
    for arm in ['base','yelp']:
        raw=read(HERE/f'teachers/{arm}.csv')
        pred=check_predictions(raw,refs['new'],raw[0]['sha256'])
        teachers.append(dict(arm=arm,**report(pred)))
    save('teacher_scores.csv',teachers)
    for r in tables[1]:
        if r['metric']=='em_pp':print(r['split'],r['contrast'],'%.2f [%.2f, %.2f]'%(r['delta'],r['lo95'],r['hi95']))
if __name__=='__main__':main()
