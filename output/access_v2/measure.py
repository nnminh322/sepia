"""Independent offline reconstruction of sequential gate targets and the fixed-score intervention."""
from interval import *
def run(b):
    with np.load(outdir/f'{b}_sequence.npz') as z:pred=dict(z)
    with np.load(W/f'sgd_{b}_short.npz') as z:
        f={k:normalize(z[k].astype(float)) for k in z}
    X=np.hstack([f['a'],f['b']])/np.sqrt(2)
    histories=read(str(outdir/f'{b}_history'))
    bank={};results=[]
    for alpha in (1.,.1):
        held={};full={};gold_old=[]
        for sd in seeds:
            _,_,tr,_=sets('sgd',data,sd);K=parts(f,tr,te)
            with np.load(outdir/f'{b}_scores.npz') as z:a,c=z[f'{sd}_{alpha}']
            for order in seeds:
                ids=np.random.default_rng(order).permutation(len(labels))
                anchor=np.isin(gold,ids[:8]);gold_old.append(anchor)
                ix=[];out=[]
                for end in range(2,len(labels)+1):
                    inc=np.flatnonzero(y[tr]==ids[end-1])
                    actual=np.sort(ids[:end]);idx=np.flatnonzero(np.isin(y[tr],actual))
                    (l,h,ok),_=basefit(K,alpha,y[tr],idx,actual,inc)
                    sel=ok&((l==0)^(h==1));ix.extend(tr[inc[sel]]);out.extend(h[sel]==1)
                row=next(r for r in histories if int(r['seed'])==sd and int(r['order'])==order and float(r['alpha'])==alpha and int(r['step'])==24)
                assert int(row['n'])==len(out)
                np.testing.assert_allclose(float(row['rate']),np.mean(out),atol=1e-8)
                weight=Ridge(alpha=1.).fit(X[ix],np.array(out,float)).predict(X[te]).clip(0,1)[:,None]
                rate=np.mean(out)
                for name,s in [('online',a*(1-weight)+c*weight),('rate',a*(1-rate)+c*rate),('fixed',(a+c)*.5),('local',a),('window',c)]:
                    key=f'{sd}_{order}_{alpha}_24_{name}'
                    assert np.array_equal(pred[key],s.argmax(1))
                    bank[key]=ids[:8][s[:,ids[:8]].argmax(1)].astype(np.int8)
        old=np.stack(gold_old)
        def get(m,step=24,z=pred):
            return np.stack([z[f'{sd}_{order}_{alpha}_{step}_{m}'] for sd in seeds for order in seeds])
        fixed=get('fixed')==gold
        for m in ('online','rate','fixed','local','window'):
            now=get(m)==gold;start=get(m,8)==gold;held=get(m,z=bank)==gold
            lost=held&~now
            assert not np.any((~held&now)[old])
            diff=now.astype(float)-fixed
            low,high=ci(diff.mean(0),masks['all'])
            gain=diff.reshape(5,5,-1).mean((1,2))
            v=np.array([now.mean(),now[:,~g].mean(),now[:,g].mean(),start[old].mean(),now[old].mean(),now[~old].mean(),
                 (start&~now)[old].mean(),(~start&now)[old].mean(),held[old].mean(),lost[old].mean(),(now&~fixed).mean(),(~now&fixed).mean(),diff.mean(),gain.min(),gain.max(),(get(m)==prior).mean()])
            results.append(dict(model=b,alpha=alpha,method=m,**dict(zip(['acc','first','seen','old8','old24','new24','lost','regained','held8','displaced','rescued','harmed','delta','min_seed','max_seed','prior'],100*v)),lo=low,hi=high))
            print(b,alpha,m,*np.round(100*v,2),round(low,2),round(high,2),flush=True)
    np.savez_compressed(outdir/f'{b}_held.npz',**bank)
    save(str(outdir/f'{b}_final'),results)
if __name__=='__main__':
    for b in sys.argv[1:] or ['t5','mini']:run(b)
