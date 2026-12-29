from pathlib import Path
import sys,json,time,hashlib,numpy as np
P=Path(__file__).resolve().parent;D=P.parent/'o4_direct'
sys.path.insert(0,str(P.parent/'ag128'))
from t5mlx import T5,mx,WORK,chunks
data=json.loads((WORK/'o4-direct.json').read_text())
layout=json.loads((D/'design.json').read_text())
assert hashlib.sha256((WORK/'o4-direct.json').read_bytes()).hexdigest()==layout['cache']
sources=json.loads((P.parent/'o4_readout/design.json').read_text())['sources']
fork='--imdb' in sys.argv
own='--own-yelp' in sys.argv
assert not (own and fork)
out=WORK/('acquisition_own_yelp' if own else 'acquisition_imdb' if fork else 'acquisition')
out.mkdir(exist_ok=True)
model=T5();start=time.time()
assert model.names==json.loads((D/'weights/modules.json').read_text())
for sd in (7,27,47):
 for t in layout['order'][1:]:
    if fork and t not in ('amazon','sst2'):continue
    if own and t!='yelp':continue
    s=t if own else 'imdb' if fork else sources[t]['old7']
    assert own or layout['order'].index(s)<layout['order'].index(t)
    path=D/'weights'/f'{sd}-{s}.npz'
    if f'{sd}-{s}' in layout['reuse']:path=P.parent/layout['reuse'][f'{sd}-{s}']['path']
    dest=out/f'{t}_{sd}.npz'
    if dest.exists():
        with np.load(dest) as existing:
            assert existing['sha']==hashlib.sha256(path.read_bytes()).hexdigest()
        continue
    with np.load(path) as a:params=tuple(mx.array(a[k]) for k in 'AB')
    factors=model.factors(params)
    rows=data[t];e=np.empty((len(rows),1024),np.float32);d=np.empty_like(e)
    for subset in (range(128),range(128,len(rows))):
        for ix in chunks(rows,subset,24):
            width=(max(len(rows[i]['ids']) for i in ix)+7)//8*8
            a=np.zeros((len(ix),width),np.int32)
            for j,i in enumerate(ix):a[j,:len(rows[i]['ids'])]=rows[i]['ids']
            ids=mx.array(a);enc,mask=model.encode(ids,factors)
            z=model.stack('decoder',mx.zeros((len(ix),1),dtype=mx.int32),mask,enc,factors,False,{})
            m=(ids!=0).astype(mx.float32)[:,:,None]
            e[ix]=np.array((enc.astype(mx.float32)*m).sum(1)/m.sum(1))
            d[ix]=np.array(z[:,0].astype(mx.float32))
    assert np.isfinite(e).all() and np.isfinite(d).all()
    np.savez(dest,e=e,d=d,source=s,sha=hashlib.sha256(path.read_bytes()).hexdigest(),idx=[r['index'] for r in rows])
    print(t,s,sd,round(time.time()-start,1),flush=True)
