"""Functional T5-Large, frozen backbone + LoRA on all q,v. Cross-check in verify_model.py."""
import os,math,time,hashlib,json
from functools import lru_cache
from pathlib import Path
import numpy as np
import mlx.core as mx
DIR=Path(__file__).resolve().parent
WORK=Path(os.environ['AGWORK'])
TASKS=('rte','amazon','multirc')
DT=mx.bfloat16
mx.set_cache_limit(1_000_000_000)

def read_task(t):
    return json.loads((WORK/f'{t}.json').read_text())

def chunks(rows,which,batch=8,seed=None):
    idx=sorted(which,key=lambda i:len(rows[i]['ids']))
    out=[idx[i:i+batch] for i in range(0,len(idx),batch)]
    if seed is not None:np.random.default_rng(seed).shuffle(out)
    return out

def data(rows,idx):
    def pad(key,k):
        n=(max(len(rows[i][key]) for i in idx)+k-1)//k*k
        a=np.zeros((len(idx),n),np.int32)
        for j,i in enumerate(idx):
            s=rows[i][key]
            a[j,:len(s)]=s
        return mx.array(a)
    return pad('ids',8),pad('y',1)

def shift(y):return mx.concatenate([mx.zeros_like(y[:,:1]),y[:,:-1]],axis=1)

@lru_cache(maxsize=256)
def buckets(n,is_decoder):
    p=np.arange(n,dtype=np.int32)
    r=p[None,:]-p[:,None]
    parts=32 if is_decoder else 16
    half=parts//2
    d=np.maximum(0,-r) if is_decoder else np.abs(r)
    b=0 if is_decoder else (r>0)*16
    far=half+(np.log(np.maximum(d,half)/half)/math.log(128/half)*(parts-half)).astype('int32')
    return mx.array((b+np.where(d<half,d,np.minimum(far,parts-1))).astype(np.int32))

def drop(x,train):
    if not train:return x
    return mx.where(mx.random.bernoulli(.9,shape=x.shape),x*(1/.9),mx.zeros((),dtype=x.dtype))

class T5:
    def __init__(self,dtype=DT):
        self.dt=dtype
        p=WORK/'t5/model.safetensors'
        with p.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()=='bb566a699a6939ffa2ac2fa7eb26fd02b13d4d14956186d7af1e46ce19c67d32'
        self.w={k:v.astype(dtype) for k,v in mx.load(str(p)).items() if k.endswith('.weight')}
        mx.eval(self.w)
        self.names=sorted(k[:-7] for k in self.w if k.endswith(('Attention.q.weight','Attention.v.weight')))
        assert len(self.names)==144
    def old(self,u):
        if u=='base':return None
        f=np.load(WORK/f'{u}-old.npz',allow_pickle=False)
        with f:
            assert len(f.files)==288
            return tuple(mx.array(np.stack([f[k+'.'+tag] for k in self.names])) for tag in 'AB')
    def init(self,seed=7):
        rng=np.random.default_rng(seed)
        a=rng.uniform(-1/32,1/32,size=(144,8,1024)).astype(np.float32)
        return mx.array(a),mx.zeros((144,1024,8),dtype=mx.float32)
    def factors(self,p):
        if p is None:return {}
        a,b=p
        return {k:(u[0].T,v[0].T) for k,u,v in zip(self.names,mx.split(a.astype(self.dt),144),mx.split(b.astype(self.dt),144))}
    def encode(self,x,f,train=False):
        pad=mx.where(x[:,None,None,:]==0,-1e9,0.).astype(self.dt)
        return self.stack('encoder',x,pad,None,f,train),pad
    def decode(self,context,decoder,f,train=False,cache=None):
        h,pad=context
        z=self.stack('decoder',decoder,pad,h,f,train,cache)
        return ((z*(1/32))@self.w['shared.weight'].T).astype(mx.float32)
    def forward(self,x,y,p,train=False):
        f=self.factors(p)
        return self.decode(self.encode(x,f,train),shift(y),f,train)
    def stack(self,side,ids,pad,h,f,train,cache=None):
        w=self.w
        def lin(x,name):
            z=x@w[name+'.weight'].T
            if name in f:
                a,b=f[name]
                z=z+4*((x@a)@b)
            return z
        def norm(x,name):
            return mx.fast.rms_norm(x,w[name+'.weight'],1e-6)
        dec=side=='decoder'
        b,l=ids.shape
        u=w[side+'.block.0.layer.0.SelfAttention.relative_attention_bias.weight']
        rel=u[buckets(l,dec)].transpose(2,0,1)[None,:,:,:]
        if dec:
            n=mx.arange(l)
            rel=rel+mx.where(n[:,None]<n[None,:],-1e9,0.).astype(self.dt)
        else:rel=rel+pad
        x=drop(w['shared.weight'][ids],train)
        for j in range(24):
            prefix=f'{side}.block.{j}.layer.'
            for a in range(1+int(dec)):
                key=prefix+str(a)+'.'
                z=norm(x,key+'layer_norm')
                att=key+('EncDecAttention.' if a else 'SelfAttention.')
                kv=h if a else z
                def heads(q):
                    return q.reshape(b,-1,16,64).transpose(0,2,1,3)
                q=heads(lin(z,att+'q'))
                if a and cache is not None and j in cache:k,v=cache[j]
                else:
                    k=heads(lin(kv,att+'k'))
                    v=heads(lin(kv,att+'v'))
                    if a and cache is not None:cache[j]=(k,v)
                bias=pad if a else rel
                if train:
                    scores=q@k.swapaxes(2,3)+bias
                    prob=mx.softmax(scores,axis=-1,precise=True)
                    c=drop(prob,True)@v
                else:
                    c=mx.fast.scaled_dot_product_attention(q,k,v,scale=1.,mask=bias)
                x=x+drop(lin(c.transpose(0,2,1,3).reshape(b,l,1024),att+'o'),train)
            key=prefix+('2.' if dec else '1.')
            z=norm(x,key+'layer_norm')
            z=drop(mx.maximum(lin(z,key+'DenseReluDense.wi'),0.),train)
            x=x+drop(lin(z,key+'DenseReluDense.wo'),train)
        return drop(norm(x,side+'.final_layer_norm'),train)
