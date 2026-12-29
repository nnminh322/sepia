from interval import *
def run(b):
    with np.load(W/f'sgd_{b}_short.npz') as z:
        f={k:normalize(z[k].astype(float)) for k in z}
    x=np.hstack([f['a'],f['b']])/np.sqrt(2)
    pred={};diagnostics=[]
    for sd in seeds:
        _,_,tr,_=sets('sgd',data,sd)
        K=parts(f,tr,te)
        for alpha in (1.,.1):
            for order in seeds:
                perm=np.random.default_rng(order).permutation(len(labels))
                archive=[];grid=np.linspace(0,1,11);counts=np.zeros(len(grid))
                for step in (8,16,24):
                    ids=np.sort(perm[:step]);arr=perm[step-8:step]
                    train=np.flatnonzero(np.isin(y[tr],ids));inc=np.flatnonzero(np.isin(y[tr],arr))
                    (l,h,valid),test=basefit(K,alpha,y[tr],train,ids,inc)
                    for k,w in enumerate(grid):
                        counts[k]+=sum(valid&((l<w)|((l==0)&(w==0)))&((h>w)|((h==1)&(w==1))))
                    take=valid&((l>0)|(h<1))
                    end=0.5+0.5*((h==1)*1.-(l==0))
                    archive.append((tr[inc[take]],np.c_[.5*(l+h),end][take]))
                    if step==16:continue
                    ix=np.concatenate([r for r,t in archive]);target=np.vstack([t for r,t in archive])
                    assert not set(ix)&set(te)
                    w=Ridge(alpha=1.).fit(x[ix],target).predict(x[te]).clip(0,1)
                    best=np.flatnonzero(counts==counts.max());fixed=grid[best[np.argmin(abs(grid[best]-.5))]]
                    for name,u in [('informative',w[:,0]),('endpoint',w[:,1]),('constant',np.full(len(w),target[:,0].mean())),('grid',np.full(len(w),fixed))]:
                        s=test['a']*(1-u[:,None])+test['c']*u[:,None]
                        pred[f'{sd}_{order}_{alpha}_{step}_{name}']=ids[s.argmax(1)].astype(np.int8)
                    if step==8:
                        anchor=np.isin(gold,ids);old=ids.copy()
                        early=bounds(test['a'][anchor],test['c'][anchor],np.searchsorted(ids,gold[anchor]))
                    else:
                        a,c=test['a'][anchor],test['c'][anchor]
                        start=bounds(a[:,old],c[:,old],np.searchsorted(old,gold[anchor]))
                        final=bounds(a,c,gold[anchor])
                        length=lambda j:np.where(j[2],j[1]-j[0],0.)
                        assert np.all(length(start)>=length(final))
                        diagnostics.append(dict(model=b,alpha=alpha,seed=sd,order=order,informative=len(ix),best=fixed,
                            **{k:100*np.mean(v) for k,v in dict(early=length(early),fixed_old=length(start),final=length(final),
                                shrunk=length(start)>length(final),impossible=start[2]&~final[2],
                                recoverable=(length(start)>length(final))&final[2],
                                avg_lost_recoverable=(start[0]<.5)&(start[1]>.5)&start[2]&final[2]&((final[0]>.5)|(final[1]<.5))).items()}))
        print(b,sd,flush=True)
    np.savez_compressed(outdir/f'{b}_refine.npz',**pred)
    save(str(outdir/f'{b}_shrink'),diagnostics)
if __name__=='__main__':
    for b in ['mini','t5']:run(b)
