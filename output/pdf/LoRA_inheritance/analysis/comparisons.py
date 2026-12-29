"""Compute all paired warm-start contrasts. These are comparisons of procedures."""
import csv
import numpy as np
from pathlib import Path
from itertools import product
D=Path(__file__).resolve().parent
P=Path("output/proposal_cl/transfer4")
targets=['yelp','amazon','rte','cb']
runs=list(product((7,27),(0,1)))
def save(name,rows):
    with open(D/(name+'.csv'),'w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
def losses(z,y):
    return np.column_stack([100.*(z.argmax(1)==y),np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y]])
def score(t,n,s,r):
    p=P/'pred'
    i,w,b,h=[np.load(p/f) for f in [f'{t}-{r}-{s}-{a}-{n}-{n//4}.npz' for a in ('ind','related')]+[f'direct-{t}-{s}-related.npz',f'head-{t}-{r}-{s}-{n}.npz']]
    m=len(i["idx"])
    for f in [i,w,b]:
        for k in ['idx','y']:np.testing.assert_array_equal(h[k][:m],f[k][:m])
    for f,k,l in [(i,'scores','forced'),(w,'scores','forced'),(b,'scores','forced'),(h,'head_z','head')]:
        np.testing.assert_array_equal(f[k].argmax(1),f[l])
    return np.stack([losses(x[:m].astype(float),h["y"][:m]) for x in (i['scores'],w['scores'],b['scores'],h['head_z'])])
def interval(vals,idx):
    a=vals.mean()
    lo,hi=np.quantile(vals[idx].mean(1),[.025,.975])
    return a,lo,hi
if __name__=='__main__':
    summary=[]; effects=[]
    rng=np.random.default_rng(29361)
    for t in targets:
        for n in (16,32,64,128):
            data=np.array([score(t,n,*r) for r in runs])
            for scope in (['common','full'] if n==128 else ['common']):
                m=(56 if t=='cb' else (192 if scope=='full' else 96))
                scores=data[:,:,:m,:].mean(axis=0)
                assert scores.shape==(4,m,2)
                row=dict(t=t,n=n,m=m,scope=scope)
                idx=rng.integers(0,m,(10000,m))
                for j,metric in enumerate(['acc','nll']):
                    i,w,b,h=scores[:,:,j]
                    for tag,q in zip(['I','W','D','H'],(i,w,b,h)):
                        row[tag+'_'+metric]=q.mean()
                    for a,vs in [('I',i),('D',b),('H',h)]:
                        mean,lo,hi=interval((w-vs)*(1 if j==0 else -1),idx)
                        effects.append(dict(t=t,n=n,m=m,scope=scope,metric=metric,vs=a,mean=mean,lo=lo,hi=hi))
                        row['gain_'+metric+'_'+a]=mean
                    row['min_'+metric]=min(row['gain_'+metric+'_'+a] for a in ['H','I'])
                summary.append(row)
    save('warm',summary);save('warm_effects',effects)
    for scope in ('common','full'):
        x=[r for r in summary if r['scope']==scope]
        for metric in ['acc','nll']:
            print(scope,metric,len(x),sum(a['gain_'+metric+'_I']>0 for a in x), [(a['t'],a['n']) for a in x if a['min_'+metric]>0])
