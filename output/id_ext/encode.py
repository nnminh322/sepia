"""A no-adapter encoder path using t5mlx.py tensors and exposing intermediate states."""
from common import *
import time
sys.path.insert(0,str(H.parent/'ag128'))
from t5mlx import T5,buckets,mx
def layers(model,ids):
    w=model.w
    b,l=ids.shape
    bias=w['encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight'][buckets(l,False)].transpose(2,0,1)[None,:,:,:]
    bias=bias+mx.where(ids[:,None,None,:]==0,-1e9,0.).astype(model.dt)
    x=w['shared.weight'][ids]
    yield 0,x
    for j in range(24):
        key=f'encoder.block.{j}.layer.'
        def norm(x,k):return mx.fast.rms_norm(x,w[k+'layer_norm.weight'],1e-6)
        z=norm(x,key+'0.')
        def proj(k):return (z@w[key+'0.SelfAttention.'+k+'.weight'].T).reshape(b,l,16,64).transpose(0,2,1,3)
        c=mx.fast.scaled_dot_product_attention(proj('q'),proj('k'),proj('v'),scale=1.,mask=bias)
        x=x+c.transpose(0,2,1,3).reshape(b,l,1024)@w[key+'0.SelfAttention.o.weight'].T
        z=norm(x,key+'1.')
        x=x+mx.maximum(z@w[key+'1.DenseReluDense.wi.weight'].T,0.)@w[key+'1.DenseReluDense.wo.weight'].T
        if j+1 in (12,18):yield j+1,x
    yield 24,mx.fast.rms_norm(x,w['encoder.final_layer_norm.weight'],1e-6)
def run(model,name):
    data=(W/f'{name}.json').read_bytes()
    rows=json.loads(data);p=W/f'{name}.npz'
    tag=sha(data+Path(__file__).read_bytes())
    if p.exists():
        with np.load(p) as f:
            if f['tag']==tag:return
    cache={}
    def put(k,y):
        if k not in cache:cache[k]=np.empty((len(rows),1024),np.float32)
        cache[k][ix]=np.array(y)
    order=sorted(range(len(rows)),key=lambda i:len(rows[i]['ids']),reverse=True)
    n=0;start=time.time()
    while n<len(rows):
        l=(len(rows[order[n]]['ids'])+7)//8*8
        ix=order[n:n+min(96,3072//l)]
        ids=np.zeros((len(ix),l),np.int32)
        for j,i in enumerate(ix):ids[j,:len(rows[i]['ids'])]=rows[i]['ids']
        a=mx.array(ids)
        mask=(a!=0).astype(mx.float32)[:,:,None]
        head=(mx.arange(l)[None,:]<mx.array([rows[i]['head'] for i in ix])[:,None]).astype(mx.float32)[:,:,None]
        for layer,x in layers(model,a):
            xf=x.astype(mx.float32)
            put('all'+str(layer),(xf*mask).sum(1)/mask.sum(1))
            if name in ('mams','wnut'):
                put('head'+str(layer),(xf*head).sum(1)/head.sum(1))
                if layer==24:put('body24',(xf*(mask-head)).sum(1)/(mask-head).sum(1))
        if n==0:
            ref,_=model.encode(a,{})
            np.testing.assert_allclose(np.array(ref.astype(mx.float32)),np.array(xf),atol=1e-6)
        n+=len(ix)
        if n%500<len(ix) or n==len(rows):print(name,n,round(time.time()-start,1),flush=True)
    assert all(np.isfinite(v).all() for v in cache.values())
    if name in ('mams','wnut'):
        for j in range(0,len(rows),2):
            if sorted(rows[j]['ids'])==sorted(rows[j+1]['ids']):
                for k in ['all0','head0']:
                    np.testing.assert_allclose(cache[k][j],cache[k][j+1],atol=2e-5,rtol=1e-4)
                    cache[k][j+1]=cache[k][j]
    np.savez(p,tag=tag,**cache)
    mx.clear_cache()
if __name__=='__main__':
    model=T5()
    for name in sys.argv[1:] or ['bank','clinc','super','mams','wnut']:run(model,name)
