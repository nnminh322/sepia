from core import *
def run():
    output=[]
    for b in ['t5','mini']:
        rows=fetch(b+'_ablation')
        with np.load(O/f'{b}_rank.npz') as z:
            R=dict(z)
        for alpha in (1.,.1):
            def get(m):
                return np.stack([R[f'{sd}_{alpha}_{o}_{m}'] for sd in seeds for o in seeds])
            for m,ref in [('fixed','online'),('online','online'),('replay','online'),('class','online'),('avg_class','online'),('stale','online'),('masked','online'),('class','avg_class'),('class','masked'),('masked','stale')]:
                D=[r for r in rows if r['method']==m and float(r['alpha'])==alpha]
                assert len(D)==25
                out={k:np.mean([float(r[k]) for r in D]) for k in ['acc','early','late','expected8','expected_loss','last_rival']}
                assert np.isclose(out['acc'],100*(get(m)==0).mean())
                diff=(get(m)==0)*1.-(get(ref)==0)
                lower,upper=ci(diff.mean(0),np.ones(len(te),bool))
                output.append(dict(model=b,alpha=alpha,method=m,**out,ref=ref,delta=100*diff.mean(),lo=lower,hi=upper))
                print(b,alpha,m,ref,*np.round([out['acc'],out['early'],out['late'],out['expected_loss'],100*diff.mean(),lower,upper],3))
    write('ablation',output)
if __name__=='__main__':run()
