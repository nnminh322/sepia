"""Post-hoc, CPU-only. Does frozen transfer survive holding the score offset fixed?"""
from heads import fit,th
from engine import *
def get(t,s,i,c):
    tag='' if c=='related' else c+'-'
    with np.load(Z/f'{tag}features-{t}-{s}-{i}.npz') as tr, np.load(P/'pred'/f'direct-{t}-{s}-{c}.npz') as te:
        return dict(h=tr['h'].astype(float),z=tr['scores'].astype(float),x=np.load(Z/f'{tag}testh-{t}-{s}.npy').astype(float),o=te['scores'].astype(float),y=tr['y'],yt=te['y'],it=tr['idx'],ie=te['idx'])
def main():
    (P/'cross').mkdir(exist_ok=True)
    rows=[]
    for t in SRC:
        for s in SEEDS:
            for i in DRAWS:
                dct={k:get(t,s,i,k) for k in ['related','base','shuffle']}
                a=dct['related']
                for k in ['y','yt','it','ie']:
                    assert all(np.array_equal(a[k],v[k]) for v in dct.values())
                o=dict(idx=a['ie'],y=a['yt'])
                for u,d1 in dct.items():
                    for v,d2 in dct.items():
                        if u!=v and 'related' not in [u,v]:continue
                        w,cv,j,f=fit(d1['h'],d2['z'],a['y'],s)
                        prob=th.logits(d1['x'],d2['o'],w)
                        pred=prob.argmax(1)
                        if u==v:
                            tag='' if u=='related' else u+'-'
                            with np.load(P/'pred'/f'{tag}head-{t}-{i}-{s}-128.npz') as orig:
                                np.testing.assert_array_equal(orig['head'],pred)
                        o[u+'__'+v]=pred
                        rows.append(dict(t=t,draw=i,seed=s,h=u,offset=v,forced=100*np.mean(pred==a['yt']),nll=th.nll(prob,a['yt']).mean(),cv=cv[j],choice=j))
                atomic_npz(P/'cross'/f'{t}-{i}-{s}.npz',**o)
    save(P/'cross.csv',rows)
    for t in SRC:
        print(t,[(h[:2],z[:2],round(np.mean([r['forced'] for r in rows if r['t']==t and r['h']==h and r['offset']==z]),2)) for h,z in dict.fromkeys((r['h'],r['offset']) for r in rows)])
if __name__=='__main__':main()
