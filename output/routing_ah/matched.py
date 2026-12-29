"""Final G sensitivity, equal number of updates as the whole F trajectory."""
from attention import *
for ds in sys.argv[1:]:
    start=time.time()
    data=dict(np.load(Z/f'{ds}.npz'));x=data.pop('z')[0].astype(float);pool=Pool(ds,data)
    rows=[]
    for r in range(5):
        s=Stream(ds,data,r);s.heads(x)
        scale=pool.scale(s.parts[0]);prefix=np.concatenate(s.parts)
        q=[]
        for sd in SEEDS:
            init=np.random.default_rng(sd).standard_normal(1024).astype('f')
            q.append(fit(pool,prefix,s.y,s.k,sd+1000*(s.t-1),init,scale,steps=48*s.t)*scale)
        h=pool.apply(s.i,q);stats=[Stats() for _ in SEEDS]
        for p in s.parts:
            f=pool.apply(p,q)
            for t,a in enumerate(stats):a.update(f[:,t].astype(float),s.y[p]%s.b,s.b)
        pred={}
        for t,sd in enumerate(SEEDS):
            p=stats[t].score(h[:,t].astype(float)).argmax(1)
            pred[str(sd)]=p
            rows.append(dict(**s.meta(),seed=sd,steps=48*s.t,end=pct((p//s.b==s.g)&s.ok),ID=pct(p//s.b==s.g),flat=pct(p==s.v)))
        np.savez_compressed(OUT/f'matched_{ds}{r}.npz',**pred,queries=q)
        print(ds,r,round(time.time()-start,1),[round(v['end'],2) for v in rows[-3:]])
    save(f'matched_{ds}.csv',rows)
