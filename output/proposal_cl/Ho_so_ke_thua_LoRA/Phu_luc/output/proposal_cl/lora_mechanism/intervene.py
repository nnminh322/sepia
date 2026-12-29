"""Post hoc gated source ablation on SST-2. No target updates, no source examples."""
from pilot import *
from t5mlx import data
m=T5();rows=datasets['sst2']
ix0=range(128,len(rows));start=time.time();out=[]
def test(p,src,sd,name):
    f=m.factors(p);detail=[]
    for ix in chunks(rows,ix0,24):
        x,y=data(rows,ix)
        a=m.forward(x,y[:,:1],p)[:,0]
        logp=a-mx.logsumexp(a,axis=-1,keepdims=True)
        r=np.array(mx.stack([a[:,1804]-a[:,3862],(logp[:,1804]+logp[:,3862])/2,a.argmax(1).astype(mx.float32)],axis=1))
        for i,(gap,vocab,token) in zip(ix,r):
            gold=rows[i]['y'][0]
            detail.append(dict(source=src,seed=sd,mask=name,index=rows[i]['index'],positive=int(gold==1804),gap=float(gap),vocab=float(vocab),first=int(token==gold),legal=int(token in (1804,3862))))
    out.extend(detail)
    print(src,sd,name,round(time.time()-start,1),flush=True)
test(None,'base',0,'off')
for src in ['yelp','mnli','wic']:
    for sd in seeds:
        a,b=student(src,sd)
        q=np.array([group(k)=='enc' and k.endswith('.q') and int(k.split('.')[2])<8 for k in m.names])
        assert q.sum()==8
        for key,select in [('full',np.ones_like(q)),('earlyQ',q),('minusEarlyQ',~q)]:
            test((a,b*mx.array(select[:,None,None])),src,sd,key)
        save(P/'interventions.csv',out)
from collections import defaultdict
g=defaultdict(list)
for r in out:g[r['source'],r['mask'],r['seed']].append(r)
agg=[]
for (src,key,sd),v in g.items():
    gap=np.array([j['gap'] for j in v]);pos=np.array([j['positive'] for j in v],bool)
    a=gap[pos,None]-gap[None,~pos]
    agg.append(dict(source=src,mask=key,seed=sd,margin=(gap[pos].mean()-gap[~pos].mean())/2,auc=100*((a>0).mean()+.5*(a==0).mean()),valid=100*np.mean([j['legal'] for j in v]),first=100*np.mean([j['first'] for j in v]),vocab=np.mean([j['vocab'] for j in v])))
save(P/'ablation.csv',agg)
