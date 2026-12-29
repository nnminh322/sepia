"""Compare readability before/after LoRA updates. Head-fit examples are disjoint from LoRA training."""
from engine import *
from heads import fit,th
OUT=P/'probe'
OUT.mkdir(exist_ok=True)
def extract(m,t,i,s):
    key=f'{t}-{i}-{s}-related'
    event=key+'-64-16'
    stamp=next(r for r in read(P/'runs'/f'{key}.json')['stages'] if r['n']==64 and r['k']==16)
    assert sorted(sum([r['indices'] for r in stamp['trace']],[]))==sorted(list(range(64))*2)
    path=Z/'weights'/f'{event}.npz'
    assert digest(path)==stamp['weights']
    u=mx.load(str(path))
    p=(u['A'],u['B'])
    rows=trainset[t][i]
    assert len({r['group'] for r in rows})==128
    # Do not use any head-fit example in the first 64 updates' examples.
    tr=evaluate(m,p,t,rows[64:],True)
    test=evaluate(m,p,t,datasets[t][128:],True)
    with np.load(Z/f'features-{t}-{s}-{i}.npz') as a,np.load(P/'pred'/f'direct-{t}-{s}-related.npz') as b:
        old={k:a[k][64:] for k in a}
        base=dict(b)
        base['h']=np.load(Z/f'testh-{t}-{s}.npy')
    for a,b in [(old,tr),(base,test)]:
        for k in ['y','idx']:np.testing.assert_array_equal(a[k],b[k])
    # The same label space and CV folds are used for all fits.
    y=old['y'];out=dict(y=test['y'],idx=test['idx'],train=tr['idx'],sha=stamp['weights'])
    for side,a,b in [('pre',old,base),('post',tr,test)]:
        out[side+'_forced']=b['forced']
        out[side+'_greedy']=b['greedy']
        for var in ['linear','head']:
            x=a['h'].astype(float)
            offset=a['scores'].astype(float)*int(var=='head')
            w,cv,j,f=fit(x,offset,y,s)
            if 'folds' not in out:out['folds']=f
            np.testing.assert_array_equal(f,out['folds'])
            z=th.logits(b['h'].astype(float),b['scores'].astype(float)*int(var=='head'),w)
            out[side+'_'+var]=z.argmax(1)
            out[side+'_'+var+'_sel']=j
            if var=='linear' and side=='pre':
                out['unchanged_linear']=th.logits(test['h'].astype(float),np.zeros_like(z),w).argmax(1)
    atomic_npz(OUT/f'{t}-{i}-{s}.npz',**out)
    mx.clear_cache()
if __name__=='__main__':
    start=time.monotonic()
    m=T5()
    for t in ['yelp','amazon','rte','cb']:
        for i in DRAWS:
            for s in SEEDS:
                if (OUT/f'{t}-{i}-{s}.npz').exists():continue
                extract(m,t,i,s)
                print('PROBE',t,i,s,round(time.monotonic()-start,1),flush=True)
