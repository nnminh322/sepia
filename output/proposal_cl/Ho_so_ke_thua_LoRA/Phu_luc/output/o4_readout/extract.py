"""Export first-step decoder states and teacher-forced sequence scores with no gold inputs."""
from shared import *
from sweep import WORK, mx, T5, chunks, RUN, torch
from replicate import R43
from t5mlx import shift
import time,gc

def adapter(model,t,src):
    if src=='base':return None,v.BHASH
    if src.endswith('_s43'):
        ref=load(OLD/'sensitivity/design.json')['sources'][t]
        assert src==ref['forced_task']+'_s43'
        h=ref.get('forced_hashes',ref['hashes'])
        folder=R43
    else:
        h=v.D['old'][src]
        folder=RUN
    p=[]
    for tag in 'AB':
        name=next(k for k in h if k.endswith(tag+'.pt'))
        assert digest(folder/name)==h[name]
        raw=torch.load(folder/name,weights_only=True,map_location='cpu')
        assert set(raw)==set(model.names)
        mat=np.stack([raw[k].float().numpy() for k in model.names])
        assert np.isfinite(mat).all()
        p.append(mx.array(mat))
    return tuple(p),sha(json.dumps(h,sort_keys=True))

def batch(model,params,ids,candidates):
    n=len(ids); width=((max(map(len,ids))+7)//8)*8
    x=np.zeros((n,width),np.int32)
    for i,r in enumerate(ids):x[i,:len(r)]=r
    f=model.factors(params)
    context=model.encode(mx.array(x),f)
    enc,pad=context
    cache={}
    hidden=model.stack('decoder',mx.zeros((n,1),dtype=mx.int32),pad,enc,f,False,cache)
    mx.eval(hidden)
    scores=[]
    for seq in candidates:
        y=mx.broadcast_to(mx.array(seq,dtype=mx.int32)[None,:],(n,len(seq)))
        logits=model.decode(context,shift(y),f,cache=cache)
        lp=mx.take_along_axis(logits,y[...,None],axis=-1)[...,0]-mx.logsumexp(logits,axis=-1)
        scores.append(lp.sum(axis=-1))
    return np.array(hidden[:,0].astype(mx.float32)),np.array(mx.stack(scores,axis=-1))

def main():
    d=lock()
    if (OUT/'design.json').exists():assert load(OUT/'design.json')==d
    else:write(OUT/'design.json',d)
    tag=digest(OUT/'design.json')
    q=WORK/'o4-direct.json'
    assert digest(q)==v.D['cache']
    sets=load(q)
    model=T5()
    assert model.names==load(OLD/'weights/modules.json')
    print('design',tag,'groups',sum(len(set(views(d,t).values())) for t in v.ORDER),flush=True)
    for t in v.ORDER:
        rows=sets[t]; labels=order_labels(t)
        code={r['gold']:r['y'] for r in rows[:128]}
        assert list(code)==labels
        for src in dict.fromkeys(views(d,t).values()):
            start=time.monotonic()
            params,h=adapter(model,t,src)
            dest=keypath(t,src)
            if dest.exists():
                with np.load(dest) as a:assert a['design'].item()==tag and a['ckpt'].item()==h
                continue
            rep=np.empty((len(rows),1024),np.float32)
            scores=np.empty((len(rows),len(labels)),np.float32)
            for which in (range(128),range(128,len(rows))):
                # o4_direct uses 16 for its seed-43 sensitivity scores, 24 for primary scores.
                batch_width=16 if src.endswith('_s43') else 24
                for idx in chunks(rows,which,batch_width):
                    rep[idx],scores[idx]=batch(model,params,[rows[i]['ids'] for i in idx],list(code.values()))
            assert np.isfinite(rep).all() and np.isfinite(scores).all()
            expected=refrows(d,t,src)
            assert {r['sha256'] for r in expected}=={h}
            bad=sum(labels[np.argmax(p)]!=z['forced'] for p,z in zip(scores[128:],expected))
            err=max(abs(float(p[labels.index(z['gold'])])-float(z['gold_logp'])) for p,z in zip(scores[128:],expected))
            print(t,src,'n',len(rows),'mismatches',bad,'logp error',err,'s',round(time.monotonic()-start,1),flush=True)
            assert not bad and err<1e-4
            tmp=dest.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,h=rep,z=scores,design=tag,ckpt=h,labels=np.array(labels),idx=np.array([r['index'] for r in rows]))
            tmp.replace(dest)
            mx.clear_cache()
            gc.collect()
        print('DONE',t,flush=True)
if __name__=='__main__':main()
