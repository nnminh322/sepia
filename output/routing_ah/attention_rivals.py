"""Held-out rival test for the E view in FewRel, aligned with both intent datasets."""
from rivals import *
from attention import Pool
ds='few'
data=dict(np.load(Z/'few.npz'));z=data.pop('z')[0].copy()
pool=Pool(ds,data)
records=[]
with (OUT/'intervention_few.csv').open() as f:
    for q in csv.DictReader(f):
        if q['view']!='E':records.append(q)
start=time.time()
for r in range(5):
    s=Stream(ds,data,r);ix=np.flatnonzero(s.val)
    def scores(x):
        a=Stats()
        for p in s.parts:a.update(x[p],s.y[p]%s.b,s.b)
        def query(idx):return a.score(x[idx]).reshape(-1,s.t,s.b).max(2)
        return query(ix),query(s.i)
    d0,t0=scores(z)
    w=np.load(OUT/f'weights_few{r}.npz')['queries'][0,0]
    ids=np.argsort(pool.pos);idx=np.argsort(ids)
    packed=pool.apply(ids,w)
    for t,sd in enumerate(SEEDS):
        d1,t1=scores(packed[idx,t])
        records.append(intervention(s,np.stack((d0,d1),1),np.stack((t0,t1),1),ix,'E',sd))
    del packed
    print(r,round(time.time()-start,1),records[-1]['gain'])
save('intervention_few.csv',records)
