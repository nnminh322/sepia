from results import *
def run():
    rows=[]
    for b in ['mini','t5']:
        out={}
        for file in ['survival','interval','refine']:
            with np.load(outdir/f'{b}_{file}.npz') as z:
                for k in z:out[k.replace('_constant','_constant_'+file)]=z[k]
        for alpha in (1.,.1):
            d=[list(q.values())[4:] for q in read(str(outdir/f'{b}_shrink')) if float(q['alpha'])==alpha]
            print(b,alpha,np.mean(np.array(d,float),0).round(2))
            def get(m,s=24):
                return np.stack([out[f'{sd}_{o}_{alpha}_{s}_{m}'] for sd in seeds for o in seeds])
            old=np.stack([np.isin(gold,np.random.default_rng(o).permutation(len(labels))[:8]) for sd in seeds for o in seeds])
            avg=get('avg')==gold
            for m in ['avg','grid','informative','endpoint','constant_refine','interval']:
                final=get(m)==gold;first=get(m,8)==gold
                z=final.astype(float)-avg
                a=np.array([final.mean(),final[:,~g].mean(),final[:,g].mean(),first[old].mean(),final[old].mean(),final[~old].mean(),z.mean(),(final&~avg).mean(),(~final&avg).mean()])
                low,high=ci(z.mean(0),masks['all'])
                rows.append(dict(model=b,alpha=alpha,method=m,**dict(zip(['acc','first','seen','old8','old24','new24','delta','rescued','harmed'],100*a)),lo=low,hi=high))
                print(m,*np.round(100*a,2),round(low,2),round(high,2))
    save(str(outdir/'refined'),rows)
if __name__=='__main__':run()
