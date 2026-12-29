"""Offline reference fit on each prefix, learner never supplies labels to the test router."""
from fixed import *
for ds in sys.argv[1:]:
    start=time.time()
    data=dict(np.load(Z/f'{ds}.npz'));x=data.pop('z')[0].astype(float)
    for r in range(6 if ds=='clinc' else 5):
        s=Stream(ds,data,r);s.heads(x);log=Log(s)
        a=Stats()
        for j,p in enumerate(s.parts):
            a.update(x[p],s.y[p]%s.b,s.b)
            pref=np.concatenate(s.parts[:j+1])
            sc=joint(x[pref],s.y[pref],x[s.i],a.cov())
            log.add('J',j,sc)
        log.write('joint')
        ref=np.load(OUT/f'fixed_{ds}{r}.npz')['J_-1']
        print(ds,r,round(time.time()-start,1),np.sum(ref!=log.preds['J_-1']),log.decomp[-1])
