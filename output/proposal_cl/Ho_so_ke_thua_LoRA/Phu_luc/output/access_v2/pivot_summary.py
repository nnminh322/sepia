from results import *
def run():
    rows=[]
    for b in ['mini','t5']:
        with np.load(outdir/f'{b}_pivot.npz') as z:P=dict(z)
        with np.load(outdir/f'{b}_sequence.npz') as z:S=dict(z)
        with np.load(outdir/f'{b}_held.npz') as z:H=dict(z)
        for alpha in [1.,.1]:
            old=np.stack([np.isin(gold,np.random.default_rng(o).permutation(24)[:8]) for sd in seeds for o in seeds])
            sizes=[r for r in read(str(outdir/f'{b}_sizes')) if int(r['step'])==24 and float(r['alpha'])==alpha]
            hist=[r for r in read(str(outdir/f'{b}_history')) if int(r['step'])==24 and float(r['alpha'])==alpha]
            assert [r['n'] for r in hist]==[r['conflict'] for r in sizes]
            def get(z,suffix):
                return np.stack([z[f'{sd}_{o}_{alpha}_{suffix}'] for sd in seeds for o in seeds])
            fixed=get(S,'24_fixed')==gold
            for method in ['fixed','online','all_dims','pivot_dims','all_margins','pivot_margins']:
                if '_' in method:
                    first,held,final=[get(P,s+method)==gold for s in ['8_8_','24_8_','24_24_']]
                else:
                    first,held,final=[get(z,s+method)==gold for z,s in [(S,'8_'),(H,'24_'),(S,'24_')]]
                diff=final.astype(float)-fixed
                low,high=ci(diff.mean(0),masks['all'])
                vals=np.array([final.mean(),first[old].mean(),final[old].mean(),final[~old].mean(),(held&~final)[old].mean(),(~held&final)[old].mean(),diff.mean()])
                rows.append(dict(model=b,alpha=alpha,method=method,n_all=np.mean([int(r['conflict']) for r in sizes]),n_pivot=np.mean([int(r['pivotal']) for r in sizes]),**dict(zip(['acc','start','early','later','lost','regained','delta'],vals*100)),lo=low,hi=high))
                print(b,alpha,method,*np.round(np.array(list(rows[-1].values())[3:]),2),flush=True)
    save(str(outdir/'pivot'),rows)
if __name__=='__main__':run()
