"""Pair-level bootstrap description, preserving common task schedules for each class."""
from common import *
rows=[]
for ds in ('bank','clinc','few'):
    data=np.load(Z/f'{ds}.npz'); y=data['y']
    contrasts=[('J','B'),('E','B'),('G','E'),('G','F')]
    if ds=='few':contrasts+=[('Pair','B'),('Pair','Ent'),('Pair','E'),('Diff','Ent'),('JPair','Pair'),('JEnt','Ent')]
    records=[]
    for r in range(5):
        s=Stream(ds,data,r);pred={}
        for f in ['fixed','att','joint']+(['pair','diff','jpair'] if ds=='few' else []):
            a=np.load(OUT/f'{f}_{ds}{r}.npz')
            for name in a.files:
                if '_' not in name:continue
                if f=='fixed' and name=='J_-1':continue
                m=name.split('_')[0]
                val=np.stack([(a[name]//s.b==s.g)&(a['forced']==s.v),a[name]==s.v])
                pred.setdefault(m,[]).append(np.stack([np.bincount(y[s.i],weights=row)/np.bincount(y[s.i]) for row in val]))
        records.append({m:100*np.mean(v,0) for m,v in pred.items()})
    for m,b in contrasts:
        for i,k in enumerate(['end','flat']):
            d=np.stack([u[m][i]-u[b][i] for u in records])
            boot=np.random.default_rng(2026).choice(d.mean(0),(10000,s.k)).mean(1)
            rows.append(dict(dataset=ds,metric=k,contrast=m+'-'+b,delta=d.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),min_stream=d.mean(1).min(),max_stream=d.mean(1).max()))
save('paired.csv',rows)
