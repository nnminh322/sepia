from interval import *
def metrics(b):
    with np.load(outdir/f'{b}_survival.npz') as z:out=dict(z)
    with np.load(outdir/f'{b}_interval.npz') as z:
        for key in z:
            if key in out:assert np.array_equal(out[key],z[key])
            out[key]=z[key]
    curves=[];comparisons=[]
    for alpha in (1.,.1):
        def get(m,s=24):
            return np.stack([out[f'{sd}_{o}_{alpha}_{s}_{m}'] for sd in seeds for o in seeds])
        old=np.stack([np.isin(gold,np.random.default_rng(o).permutation(len(labels))[:8]) for sd in seeds for o in seeds])
        avg=get('avg')==gold
        for m in ('local','window','avg','constant','interval','rank','binary','frames','concat'):
            first=get(m,8)==gold;final=get(m)==gold;delta=final.astype(float)-avg
            low,high=ci(delta.mean(0),masks['all'])
            v=np.array([final.mean(),final[:,~g].mean(),final[:,g].mean(),first[old].mean(),final[old].mean(),final[~old].mean(),delta.mean(),(final&~avg).mean(),(~final&avg).mean()])
            comparisons.append(dict(model=b,alpha=alpha,method=m,**dict(zip(['acc','first','seen','old8','old24','new24','delta','rescued','harmed'],100*v)),lo=low,hi=high))
            if m in ('avg','constant','interval'):print(b,alpha,m,*np.round(100*v,2),round(low,2),round(high,2))
        with np.load(outdir/f'{b}_scores.npz') as z:
            a,c=np.stack([z[f'{sd}_{alpha}'] for sd in seeds],axis=1)
            for w in np.linspace(0,1,11):
                ok=((1-w)*a+w*c).argmax(-1)==gold
                curves.append(dict(model=b,alpha=alpha,w=w,**{k:100*ok[:,mask].mean() for k,mask in masks.items()}))
        D=read(str(outdir/f'{b}_bounds'))
        for group in masks:
            mat=np.array([[float(v) for v in list(row.values())[4:]] for row in D if float(row['alpha'])==alpha and row['subset']==group])
            print(b,alpha,group,mat.mean(0).round(2))
    return curves,comparisons
if __name__=='__main__':
    a,c=metrics('mini');d,e=metrics('t5')
    save(str(outdir/'curve'),a+d);save(str(outdir/'comparison'),c+e)
