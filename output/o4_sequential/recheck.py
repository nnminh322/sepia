"""Reload final bundles in a new process. Re-encode every test prompt from its token IDs."""
from stream import (ROOT,SEEDS,ORDER,MODES,DATA,N,lock,load,arrays,digest,inputs,labelset,
                    signature,source,v,predict,mx,T5,save,write,store,check)
from inference import Predictor
import time
import numpy as np

def main():
    tag=lock()
    data=load(DATA)
    model=T5()
    all_checks=[]
    for seed in SEEDS:
        home=ROOT/f'seed{seed}'
        done=load(home/'done.json')
        path=ROOT/'models'/f'{seed}.npz'
        assert done['design']==tag and digest(path)==done['bundle']
        alt=ROOT/'models'/f'{seed}-linear.npz'
        store(alt,dict(seed=seed,design=tag,**{t:arrays(home/f'{t}.npz')['linear'] for t in ORDER[1:]}))
        system=Predictor(model,path)
        linear=Predictor(model,path,linear=True)
        check(model,linear.params,signature(arrays(source(seed))))
        assert system.order==ORDER and system.seed==seed and system.design==tag
        check(model,system.params,signature(arrays(source(seed))))
        for t in ORDER:
            start=time.monotonic()
            task=inputs(t,data[t])
            code=labelset(task[:N])
            assert list(system.code[t].items())==list(code.items())
            ids=[r['ids'] for r in task[N:]]
            final,feat=system.evaluate(t,ids)
            truth=np.array([list(code).index(r['gold']) for r in task[N:]])
            first=arrays(home/f'{t}.arrival.npz')
            head=arrays(home/f'{t}.npz')
            if t!=ORDER[0]:
                np.testing.assert_array_equal(head['residual'],system.head[t])
            fresh=predict(feat,head)
            np.testing.assert_array_equal(final,fresh['residual'])
            if t in linear.head:
                # Validate the standalone classifier on freshly computed first-step decoder states.
                w=linear.head[t]
                np.testing.assert_array_equal(w,head['linear'])
                independent=(feat['h'].astype(float)@w[:-1]+w[-1]).argmax(axis=1)
                np.testing.assert_array_equal(independent,fresh['linear'])
            assert first['features'].item()==signature(feat)
            np.testing.assert_array_equal(first['y'],truth)
            for m in MODES:
                np.testing.assert_array_equal(first[m],fresh[m])
            store(home/f'{t}.final.npz',dict(**fresh,y=truth,features=signature(feat),bundle=done['bundle']))
            all_checks.append(dict(seed=seed,task=t,n=len(ids),features=signature(feat),
                                   arrival=digest(home/f'{t}.arrival.npz'),final=digest(home/f'{t}.final.npz'),
                                   changed=int(np.sum(first['residual']!=final)),correct=int(np.sum(final==truth))))
            print('reload',seed,t,'n',len(ids),'changed',all_checks[-1]['changed'],'s',round(time.monotonic()-start,1),flush=True)
            mx.clear_cache()
        check(model,system.params,signature(arrays(source(seed))))
        del system,linear
    save(ROOT/'reload.csv',all_checks)
    write(ROOT/'reload.json',dict(design=tag,code=digest(ROOT/'recheck.py'),inference=digest(ROOT/'inference.py'),
                                  rows=digest(ROOT/'reload.csv')))
    print('RELOAD COMPLETE',len(all_checks),sum(r['n'] for r in all_checks),flush=True)

if __name__=='__main__':
    main()
