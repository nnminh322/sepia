"""Offline diagnostic only. Recompute final F statistics with identical final query."""
from attention import *
for ds in sys.argv[1:]:
    data=dict(np.load(Z/f'{ds}.npz'));x=data.pop('z')[0].astype(float);pool=Pool(ds,data)
    rows=[]
    for r in range(6 if ds=='clinc' else 5):
        s=Stream(ds,data,r);s.heads(x)
        q=np.load(OUT/f'weights_{ds}{r}.npz')['queries'][-1,1]
        h=pool.apply(s.i,q);stats=[Stats() for _ in SEEDS]
        for p in s.parts:
            f=pool.apply(p,q)
            for t,a in enumerate(stats):a.update(f[:,t].astype(float),s.y[p]%s.b,s.b)
        ref=np.load(OUT/f'att_{ds}{r}.npz')
        pred={}
        for t,sd in enumerate(SEEDS):
            p=stats[t].score(h[:,t].astype(float)).argmax(1)
            pred[str(sd)]=p
            def acc(a):return pct((a//s.b==s.g)&s.ok)
            rows.append(dict(**s.meta(),seed=sd,F=acc(ref[f'F_{sd}']),refreshed=acc(p),G=acc(ref[f'G_{sd}']),ID=pct(p//s.b==s.g)))
        np.savez_compressed(OUT/f'refresh_{ds}{r}.npz',**pred)
    save(f'refresh_{ds}.csv',rows)
    print(ds,np.mean([[u[k] for k in ['F','refreshed','G']] for u in rows if u['run']<5],0))
