"""Rebuild frozen SigRoute scores, select nested masks and fix all KD coefficients before training."""
import os,sys,json,hashlib,csv,math
import numpy as np
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
AG=HERE.parent/'ag128'
sys.path.insert(0,str(AG))
sys.path.insert(0,str(HERE.parent/'gap_audit'))
from design import verify,ORDER,train_cache,RUN,TMP
from src.sigroute.router.router import TBDPENRouter
from src.sigroute.expert.directed_teacher import DirectedReclaimController, DRConfig

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def save(name,d): (HERE/name).write_text(json.dumps(d,indent=1))
def write(name,rows):
    with (HERE/name).open('w',newline='') as fp:
        w=csv.DictWriter(fp,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    verify()
    data=read(AG/'amazon.json')['rows']
    train=data[:128]
    old=read(AG/'amazon_kd.json')['assignments']
    cached=read(TMP/'amazon.json')['rows']
    assert [{k:v for k,v in r.items() if k!='ids'} for r in cached]==data
    assert len({r['group'] for r in data})==320
    teacher='yelp'
    adapter_hashes={k:v for k,v in read(AG/'checkpoints.json').items() if '9-yelp/' in k}
    assert len(adapter_hashes)==2
    assert all(sha(RUN/k)==v for k,v in adapter_hashes.items())
    router=TBDPENRouter(d=1024,K=5,til_degradation=False,router_mode='copula',copula_rank=0,partition_seed=7,device='cpu')
    for t in ORDER:
        x=train_cache(t)
        if t=='amazon':
            x=x[[r['index'] for r in train]]
        router.add_task(t,x.astype(float))
        if t=='amazon':break
    controller=DirectedReclaimController(router,ORDER,ORDER.index('amazon'),DRConfig(enabled=True,log=False))
    s,prox=controller.assign_teacher(x)
    assert [ORDER[i] if i>=0 else '' for i in s]==[r['F'] for r in train]
    z,_=router._copula_scores(x)
    j=ORDER.index('amazon')
    y=ORDER.index(teacher)
    assert controller.active[teacher]
    margin=z[:,y]-np.delete(z[:,:j],y,axis=1).max(axis=1)
    assert np.array_equal((s==y),margin>0) and (s==y).sum()==64
    proximity=1/(1+np.exp(z[:,j]-z[:,y]))
    np.testing.assert_allclose(proximity[s==y],prox[s==y],atol=1e-6)
    kappa=np.array([r['kappa'][teacher] for r in old])
    # Check cached teacher probability for every Amazon training label.
    logits=np.load(TMP/'amazon-yelp.npy',allow_pickle=False,mmap_mode='r')
    assert logits.shape==(128,3,32128)
    from scipy.special import logsumexp
    for i,r in enumerate(train):
        u=logits[i,:len(r['y'])].astype('float64')
        lp=u[np.arange(len(u)),r['y']]-logsumexp(u,axis=1)
        assert np.isclose(np.exp(lp.mean()),kappa[i],rtol=.00025,atol=1e-7)
    raw=.5*proximity*kappa
    assert np.all(raw>0)
    np.testing.assert_allclose(raw[s==y],[r['coef']['F'] for r in old if r['F']==teacher],rtol=1e-6)
    ranked=np.argsort(-margin,kind='stable')
    assert set(ranked[:64])==set(np.where(s==y)[0])
    prev_steps=read(AG/'amazon-7-F.json')['steps'][:16]
    mass=sum(sum(old[i]['coef']['F'] for i in b['idx'])/sum(bool(old[i]['F']) for i in b['idx']) for b in prev_steps)
    seeds=[7,17,27,37,47]
    masks={}; rows=[]
    for seed in seeds:
        shuffled=np.random.default_rng(900000+seed).permutation(128)
        masks[seed]={}
        for arm,rate,order in [('none',0,ranked),('all',100,ranked)]+[(f'{name}{p}',p,order) for p in (50,25,75) for name,order in [('sig',ranked),('rnd',shuffled)]]:
            n=128*rate//100
            mask=np.zeros(128,bool)
            mask[order[:n]]=True
            # Fixed divisor of 8 in every batch. Match sum of coefficients AFTER loss reduction.
            w=raw*mask
            if n:w*=8*mass/w.sum()
            assert np.count_nonzero(w)==n and (not n or abs(w.sum()/8-mass)<1e-10)
            masks[seed][arm]=dict(rate=rate,weights=w.tolist())
            labels=Counter(train[i]['gold'] for i in np.flatnonzero(mask))
            rows.append(dict(seed=seed,arm=arm,rate=rate,n=n,overlap_sig=int(mask[ranked[:n]].sum()),
                             mass_epoch=float(w.sum()/8),effective_n=float(w.sum()**2/(w@w)) if n else 0.,
                             max_per_sample=float(w.max()/8),**{key:labels[key] for key in ['very negative','negative','neutral','positive','very positive']}))
    save('design.json',dict(seeds=seeds,teacher=teacher,adapter_hashes=adapter_hashes,source_hashes={p.name:sha(p) for p in [TMP/'amazon.json',TMP/'amazon-yelp.npy',AG/'amazon_kd.json',AG/'amazon-7-F.json']},mass=mass,masks=masks))
    write('coverage.csv',rows)
    write('scores_train.csv',[dict(pos=i,index=r['index'],gold=r['gold'],group=r['group'],sigroute_F=r['F'],
          yelp_margin=margin[i],proximity=proximity[i],kappa=kappa[i],raw=raw[i]) for i,r in enumerate(train)])
    print('rows',len(rows),'mass',mass,'match F',sum(s==y),'kappa min',min(kappa))
if __name__=='__main__':main()
