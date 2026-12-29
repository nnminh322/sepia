"""Sensitivity only. Use the single MNLI checkpoint from the earlier pool."""
from stream import (ROOT,PREV,ORDER,SEEDS,N,DATA,v,OLD,lock,load,digest,write,store,
                    inputs,labelset,forward,train,folds_for,features,VARIANTS,GRID,
                    predict,arrays,T5,mx)
from extract import adapter
from shared import keypath
import time
import numpy as np

def main():
    tag=lock()
    data=load(DATA)
    home=ROOT/'historical'
    home.mkdir(exist_ok=True)
    meta=dict(design=tag,protocol=digest(ROOT/'sensitivity.md'),code=digest(ROOT/'historical.py'),
              historical=v.source_sha('mnli'),results={})
    model=T5()
    assert model.names==load(OLD/'weights/modules.json')
    params,sha=adapter(model,'cb','mnli')
    assert sha==meta['historical']
    for t in ORDER[1:]:
        start=time.monotonic()
        rows=inputs(t,data[t])
        code=labelset(rows[:N])
        labels=list(code)
        cached=keypath(t,'mnli')
        if cached.exists():
            old=arrays(cached)
            assert old['ckpt'].item()==sha and list(old['labels'])==labels
            assert old['design'].item()==digest(PREV/'design.json')
            assert list(old['idx'])==[r['index'] for r in data[t]]
            tr={k:old[k][:N] for k in ('h','z')}
            te={k:old[k][N:] for k in ('h','z')}
        else:
            tr=forward(model,params,rows[:N],code)
            te=forward(model,params,rows[N:],code)
        ref={z['group']:z for z in v.check_pred(t,'mnli','predictions',sha)}
        for z,row in zip(te['z'],data[t][N:]):
            prior=ref[row['group']]
            assert labels[z.argmax()]==prior['forced']
            assert abs(float(z[labels.index(row['gold'])])-float(prior['gold_logp']))<1e-4
        y=np.array([labels.index(r['gold']) for r in rows[:N]])
        outcome={}
        for seed in SEEDS:
            f=folds_for(y,seed)
            head={}
            for mode in VARIANTS:
                w,cv,j,err=train(*features(tr,mode),y,f,GRID)
                assert err<2e-6 and cv.argmin()==j
                head[mode]=w
                outcome[f'{mode}_{seed}_cv']=cv
            for m,guess in predict(te,head).items():
                outcome[f'{m}_{seed}']=guess
        dest=home/f'{t}.npz'
        store(dest,dict(**outcome,labels=labels,ckpt=sha,design=tag))
        meta['results'][t]=digest(dest)
        print('historical',t,'cached',cached.exists(),'s',round(time.monotonic()-start,1),flush=True)
        mx.clear_cache()
    write(home/'audit.json',meta)
    print('HISTORICAL COMPLETE',flush=True)

if __name__=='__main__':
    main()
