"""Nested, equal exposure learning curves. No future support reaches an earlier budget."""
from shared4 import *
from t5mlx import data,shift
from train import update,loss_parts
import math
meta=read(P/'design.json')
assert digest(Z/'samples.json')==meta['cache'] and digest(P/'plan.md')==meta['protocol']
trainset=read(Z/'samples.json')
def code(t):
    labels=d['tasks'][t]['labels']
    codebook={q['gold']:q['y'] for q in trainset[t][0][:16]}
    assert sorted(codebook)==labels and len(set(map(tuple,codebook.values())))==len(labels)
    return [codebook[k] for k in labels]
def yy(rows,t):
    return np.array([d['tasks'][t]['labels'].index(q['gold']) for q in rows])
def batch(m,f,x,seqs):
    context=m.encode(x,f);h,pad=context
    cache={};scores=[];hits=[];length=max(map(len,seqs))
    for j,seq in enumerate(seqs):
        y=mx.broadcast_to(mx.array(seq,mx.int32)[None],(x.shape[0],len(seq)))
        # Identical tensor shapes for all alternatives avoid bfloat16 prefix disagreements.
        decoder=mx.pad(shift(y),((0,0),(0,length-len(seq))))
        hid=m.stack('decoder',decoder,pad,h,f,False,cache)
        if j==0:first=hid[:,0].astype(mx.float32)
        z=((hid*(1/32))@m.w['shared.weight'].T).astype(mx.float32)[:,:len(seq)]
        scores.append((mx.take_along_axis(z,y[...,None],axis=-1)[...,0]-mx.logsumexp(z,axis=-1)).sum(axis=1))
        hits.append(mx.all(z.argmax(axis=-1)==y,axis=1))
    a=mx.stack(scores,axis=1);b=mx.stack(hits,axis=1)
    mx.eval(a,b,first)
    return np.array(a),np.array(b),np.array(first)
def evaluate(m,p,t,rows,features=False):
    seqs=code(t);f=m.factors(p)
    a=np.empty((len(rows),len(seqs)),'f');b=np.zeros_like(a,dtype=bool);H=np.empty((len(rows),1024),'f')
    for ix in chunks(rows,range(len(rows)),24):
        x,_=data(rows,ix)
        a[ix],b[ix],H[ix]=batch(m,f,x,seqs)
    assert np.isfinite(a).all() and np.isfinite(H).all() and b.sum(1).max()<=1,(np.isfinite(a).all(),np.isfinite(H).all(),b.sum(1).max())
    result=dict(idx=np.array([q['index'] for q in rows]),y=yy(rows,t),scores=a,greedy=np.where(b.any(1),b.argmax(1),-1),forced=a.argmax(1))
    if features:result['h']=H
    return result
def opt(m,rows,cur,ixs,s):
    p,state,steps=cur
    steps=list(steps)
    for ix in ixs:
        k=len(steps)+1;x,y=data(rows,ix)
        def loss(q):
            z=m.forward(x,y,q,train=True)
            return loss_parts(z,y,mx.ones((len(ix),)),0)[0]
        mx.random.seed(s*10000+k)
        ce,g=mx.value_and_grad(loss)(p)
        p,state,gn=update(p,g,state,k)
        mx.eval(p,state,ce,gn)
        assert math.isfinite(ce.item()) and math.isfinite(gn.item())
        steps.append(dict(step=k,indices=ix,ce=ce.item(),norm=gn.item()))
    return p,state,steps
def atomic_npz(dest,**fields):
    tmp=dest.with_suffix('.part.npz')
    np.savez_compressed(tmp,**fields);tmp.replace(dest)
def run(m,t,draw,s,arm):
    key=f'{t}-{draw}-{s}-{arm}'
    start=time.monotonic()
    path=P/'runs'/f'{key}.json'
    version=digest(Path(__file__))+digest(P/'design.json')
    if path.exists():
        assert read(path)['version']==version
        return
    rows=trainset[t][draw]
    p=m.init(s) if arm=='ind' else source(t,s,arm)
    cur=p,[(mx.zeros_like(v),mx.zeros_like(v)) for v in p],[]
    n0=0;stages=[]
    for n in N:
        cur=opt(m,rows,cur,chunks(rows,range(n0,n),8,100*s+n),s)
        checkpoints=[]
        if n==64:checkpoints.append(cur)
        checkpoints.append(opt(m,rows,cur,chunks(rows,range(n),8,s*100+1),s))
        for weights,state,trace in checkpoints:
            k=len(trace)
            assert sorted(sum([q['indices'] for q in trace],[]))==sorted(list(range(n))*(k*8//n))
            test=datasets[t][128:] if n==128 else datasets[t][128:224]
            a=evaluate(m,weights,t,test)
            event=f'{key}-{n}-{k}'
            f=P/'pred'/f'{event}.npz'
            atomic_npz(f,**a)
            wpath=Z/'weights'/f'{event}.npz'
            mx.savez(str(wpath),A=weights[0],B=weights[1])
            stages.append(dict(n=n,k=k,trace=trace,pred=digest(f),weights=digest(wpath)))
            print('stage',event,'sec',round(time.monotonic()-start,1),flush=True)
        n0=n
        del checkpoints,weights,state
    write(path,dict(version=version,t=t,draw=draw,s=s,arm=arm,stages=stages,elapsed=time.monotonic()-start))
    mx.clear_cache()
def main():
    for name in ['runs','pred']:(P/name).mkdir(exist_ok=True)
    m=T5();assert m.names==read(O/'o4_direct/weights/modules.json')
    start=time.monotonic()
    for draw in DRAWS:
        for s in SEEDS:
            for t in (sys.argv[1:] or list(SRC)):
                for arm in ['ind','related','shuffle','other']:
                    run(m,t,draw,s,arm)
                print('DONE',t,draw,s,'total',round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()
