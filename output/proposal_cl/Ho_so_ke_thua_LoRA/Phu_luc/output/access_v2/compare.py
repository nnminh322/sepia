from results import *
def main():
    results=[]
    for b in ('mini','t5'):
        with np.load(outdir/f'{b}_survival.npz') as z:out=dict(z)
        for alpha in (1.,.1):
            def scores_of(method,step=24):
                return np.stack([out[f'{sd}_{order}_{alpha}_{step}_{method}'] for sd in seeds for order in seeds])
            ref=scores_of('concat')==gold
            old=np.stack([np.isin(gold,np.random.default_rng(order).permutation(len(labels))[:8]) for sd in seeds for order in seeds])
            for m in ('local','window','concat','avg','binary','rank','frames'):
                now=scores_of(m)==gold
                first=scores_of(m,8)==gold
                delta=now.astype(float)-ref
                lo,hi=ci(delta.mean(0),masks['all'])
                def percent(u):return 100*u.mean()
                vals=dict(acc=percent(now),first=percent(now[:,~g]),seen=percent(now[:,g]),base8=percent(first[old]),old24=percent(now[old]),new24=percent(now[~old]),loss=percent(first[old]&~now[old]),recover=percent(~first[old]&now[old]),diff=percent(delta),lo=lo,hi=hi,prior=percent(scores_of(m)==prior))
                results.append(dict(model=b,alpha=alpha,method=m,**vals))
                print(b,alpha,m,*[round(v,2) for v in vals.values()])
    save(str(outdir/'survival'),results)
if __name__=='__main__':main()
