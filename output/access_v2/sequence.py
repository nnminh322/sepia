from interval import *
from online import OnlineRouter
def run(b):
    with np.load(W/f'sgd_{b}_short.npz') as z:
        f={k:z[k].astype(float) for k in z}
    pred={};history=[]
    for sd in seeds:
        _,_,tr,_=sets('sgd',data,sd)
        for alpha in (1.,.1):
            for order in seeds:
                router=OnlineRouter(f['a'].shape[1],alpha)
                perm=np.random.default_rng(order).permutation(len(labels))
                for step,t in enumerate(perm,1):
                    ix=tr[y[tr]==t];router.update(*(f[k][ix] for k in 'acb'))
                    history.append(dict(model=b,seed=sd,alpha=alpha,order=order,step=step,label=labels[t],n=router.n,rate=router.rate))
                    if step in (8,16,24):
                        test=router.predict_scores(*(f[k][te] for k in 'acb'))
                        for name,v in test.items():
                            values=perm[v.argmax(1)]
                            pred[f'{sd}_{order}_{alpha}_{step}_{name}']=np.where(np.isin(gold,perm[:step]),values,-1).astype(np.int8)
                        if step==24:
                            with np.load(outdir/f'{b}_scores.npz') as z:
                                for v,ref in zip(['local','window'],z[f'{sd}_{alpha}']):
                                    np.testing.assert_allclose(test[v],ref[:,perm],atol=1e-7)
                del router
        print(b,sd,flush=True)
        np.savez_compressed(outdir/f'{b}_sequence.npz',**pred)
        save(str(outdir/f'{b}_history'),history)
if __name__=='__main__':
    for b in ('t5','mini'):run(b)
