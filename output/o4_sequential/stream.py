"""Chronological O4 learner. Checkpoints of tasks other than MNLI are never loaded."""
from pathlib import Path
import gc, sys, time, json, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / 'o4_readout'
sys.path.insert(0, str(PREV))
from shared import v, OLD, digest, load, write, save
from train_heads import train, folds_for, features, logits, VARIANTS
from extract import WORK, mx, T5, chunks, batch

ORDER, SEEDS = v.ORDER, v.SEEDS
GRID = [None, 1., .1, .01, .001, .0001, .00001]
DATA = WORK / 'o4-direct.json'
N = 128
MODES = ('fixed', *VARIANTS)

def source(seed):
    return OLD / 'weights' / f'{seed}-mnli.npz'

def lock():
    assert ORDER[0]=='mnli' and len(ORDER)==15 and SEEDS==[7,27,47]
    assert digest(DATA)==v.D['cache']
    weights = {str(s):v.check_student('mnli',s) for s in SEEDS}
    assert len(set(weights.values()))==len(SEEDS)
    assert all(digest(source(s))==weights[str(s)] for s in SEEDS)
    paths = [ROOT/'protocol.md', ROOT/'stream.py', PREV/'train_heads.py', PREV/'extract.py',
             PREV.parent/'ag128/t5mlx.py', OLD/'weights/modules.json']
    d = dict(order=ORDER,seeds=SEEDS,data=digest(DATA),split=v.TAG,backbone=v.BHASH,
             mnli=weights,shots=N,grid=GRID,variants=list(VARIANTS),
             code={str(p.relative_to(ROOT.parent)):digest(p) for p in paths})
    path = ROOT/'design.json'
    if path.exists():
        assert load(path)==d, 'Design mismatch'
    else:
        write(path,d)
    return digest(path)

def arrays(path):
    with np.load(path,allow_pickle=False) as a:
        return {k:a[k] for k in a.files}

def store(path,obj):
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**obj)
    tmp.replace(path)

def inputs(t, rows):
    assert len(rows)==len(v.D['tasks'][t]['rows'])
    assert all(len({r[k] for r in rows})==len(rows) for k in ('token_hash','group','prompt_hash'))
    for r,ref in zip(rows,v.D['tasks'][t]['rows']):
        assert all(r[k]==ref[k] for k in ('index','group','token_hash','y','gold'))
        assert v.sha(json.dumps(r['ids']))==r['token_hash']
    # Drop all geometry fields, including those computed with historical experts.
    return [{k:r[k] for k in ('ids','gold','y')} for r in rows]

def labelset(support):
    assert len(support)==N
    code={r['gold']:r['y'] for r in support}
    assert all(r['y']==code[r['gold']] and r['y'][-1]==1 for r in support)
    return code

def forward(model, params, rows, code):
    h=np.empty((len(rows),1024),np.float32)
    z=np.empty((len(rows),len(code)),np.float32)
    for ix in chunks(rows, range(len(rows)), 24):
        h[ix],z[ix]=batch(model,params,[rows[i]['ids'] for i in ix],list(code.values()))
    assert np.isfinite(h).all() and np.isfinite(z).all()
    return dict(h=h,z=z)

def fit(model, params, support, code, seed):
    a=forward(model,params,support,code)
    y=np.array([list(code).index(r['gold']) for r in support])
    folds=folds_for(y,seed)
    obj={'folds':folds}
    for mode in VARIANTS:
        w,cv,choice,err=train(*features(a,mode),y,folds,GRID)
        assert np.isfinite(w).all() and choice==cv.argmin() and err<2e-6
        obj.update({mode:w, mode+'_loss':cv, mode+'_choice':choice, mode+'_grad':err})
    return obj

def predict(a,head):
    out={'fixed':a['z'].argmax(1)}
    for m in VARIANTS:
        out[m]=logits(*features(a,m),head[m]).argmax(1) if m in head else out['fixed']
    return out

def signature(obj):
    h=hashlib.sha256()
    for k in sorted(obj):
        a=np.array(obj[k])
        h.update(str((k,a.dtype,a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()

def check(model, params, expected):
    assert model.names==load(OLD/'weights/modules.json')
    assert signature(dict(zip('AB',params)))==expected

def bundle(seed,tag,adapter,heads):
    payload={**adapter,'design':tag,'seed':seed,'order':np.array(ORDER),'backbone':v.BHASH}
    for t,head in heads.items():
        payload[t+'_code']=head['code']
        if t!=ORDER[0]:
            payload[t+'_W']=head['residual']
    dest=ROOT/'models'/f'{seed}.npz'
    store(dest,payload)
    assert signature(arrays(dest))==signature(payload)
    return digest(dest)

def run(model, data, seed, tag):
    adapter=arrays(source(seed))
    assert set(adapter)=={'A','B'} and all(x.dtype==np.float32 for x in adapter.values())
    params=tuple(mx.array(adapter[k]) for k in 'AB')
    hash0=signature(adapter)
    check(model,params,hash0)
    home=ROOT/f'seed{seed}'
    home.mkdir(exist_ok=True)
    heads={}; chain={}; tests={}; matrix=[]; states=[]
    for stage,t in enumerate(ORDER,1):
        start=time.monotonic()
        task=inputs(t,data[t])
        support=task[:N]
        code=labelset(support)
        dest=home/f'{t}.npz'
        meta=dict(design=tag,seed=seed,stage=stage,task=t,adapter=hash0,code=json.dumps(code))
        # Resume a completed stage only if its inputs and code match.
        if dest.exists():
            rec=arrays(dest)
            assert all(rec[k].item()==val for k,val in meta.items())
        else:
            head=fit(model,params,support,code,seed) if stage>1 else {}
            store(dest,{**meta, **head})
        heads[t]=arrays(dest)
        check(model,params,hash0)
        chain[t]=digest(dest)
        assert all(digest(home/f'{u}.npz')==sha for u,sha in chain.items())
        assert list(chain)==ORDER[:stage]
        total=sum(x.size for x in adapter.values())+sum(w['residual'].size for w in heads.values() if 'residual' in w)
        states.append(dict(stage=stage,task=t,adapter=hash0,files=chain.copy(),params=total))
        write(home/'state.json',states)
        # The evaluation cache is separate from fit. Only test token IDs reach the model.
        test=task[N:]
        a=forward(model,params,test,code)
        y=np.array([list(code).index(r['gold']) for r in test])
        tests[t]=(a,y)
        preds=predict(a,heads[t])
        store(home/f'{t}.arrival.npz',dict(**preds,y=y,stage=stage,design=tag,features=signature(a)))
        for u,(feat,truth) in tests.items():
            p=predict(feat,heads[u])
            matrix.append(dict(seed=seed,stage=stage,last=t,task=u,n=len(truth),
                               **{m:int(np.sum(p[m]==truth)) for m in MODES}))
        save(home/'matrix.csv',matrix)
        print('arrival',seed,stage,t,'correct',matrix[-1],'params',total,'s',round(time.monotonic()-start,1),flush=True)
        mx.clear_cache()
        gc.collect()
    check(model,params,hash0)
    file_hash=bundle(seed,tag,adapter,heads)
    write(home/'done.json',dict(design=tag,seed=seed,bundle=file_hash,states=digest(home/'state.json'),
                                matrix=digest(home/'matrix.csv')))
    print('BUNDLE',seed,file_hash,flush=True)

def main():
    tag=lock()
    print('design',tag,flush=True)
    (ROOT/'models').mkdir(exist_ok=True)
    model=T5()
    data=load(DATA)
    for seed in SEEDS:
        run(model,data,seed,tag)
    print('STREAM COMPLETE',flush=True)

if __name__=='__main__':
    main()
