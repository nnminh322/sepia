"""Extract frozen T5 representations and verify source alignment. Run from sepia root."""
import os, time, json, hashlib, itertools, math
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
torch.set_num_threads(4)
torch.set_grad_enabled(False)
out=Path(__file__).resolve().parent
cache=Path(os.getenv('AGWORK',str(Path.home()/'Library/Caches/sepia-ag128')))
repo=Path('output')
orig=repo/'o4_direct'
tf=cache/'transfer4'
tok=Tokenizer.from_file(str(cache/'t5/tokenizer.json'))
samples=json.loads((tf/'samples.json').read_text())
src={'yelp':'imdb','amazon':'yelp'}
names=json.loads((orig/'weights/modules.json').read_text())
w=load_file(cache/'t5/model.safetensors')
emb=w['shared.weight']
assert len(names)==144 and emb.dtype==torch.float32
def bias(L):
    p=np.arange(L); rel=p[None,:]-p[:,None]; d=np.abs(rel)
    far=8+(np.log(np.maximum(d,8)/8)/math.log(16)*8).astype(int)
    idx=(rel>0)*16+np.where(d<8,d,np.minimum(far,15))
    return w['encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight'][idx].permute(2,0,1)[None]
def features(h,rel,mask):
    f={}
    outputs={}
    # T5-large as in output/ag128/t5mlx.py. No padding. Only first decoder token.
    def lin(z,k):
        y=z@w[k+'.weight'].T
        if k in f:
            a,b=f[k]
            y=y+4*((z@a)@b)
        return y
    def norm(z,k):
        return (z*torch.rsqrt(z.square().mean(dim=-1,keepdim=True)+1e-6))*w[k+'.weight']
    def heads(z):
        return z.reshape(z.shape[0],-1,16,64).transpose(1,2)
    for side in ['encoder','decoder']:
        dec=side=='decoder'
        if dec:
            ctx=h
            h=emb[0].reshape(1,1,-1).expand(ctx.shape[0],1,-1)
        for i in range(24):
            prefix=f'{side}.block.{i}.layer.'
            for c in range(1+int(dec)):
                key=prefix+str(c)+'.'
                z=norm(h,key+'layer_norm')
                att=key+('EncDecAttention.' if c else 'SelfAttention.')
                kv=ctx if c else z
                v=lin(kv,att+'v')
                if dec and not c:
                    y=v  # Causal decoder, key length = 1.
                else:
                    q=heads(lin(z,att+'q'))
                    k=heads(lin(kv,att+'k'))
                    logits=q@k.transpose(-2,-1)
                    if not dec: logits=logits+rel
                    logits=logits.masked_fill(~mask[:,None,None,:],-1e9)
                    y=(logits.softmax(-1)@heads(v)).transpose(1,2).reshape(h.shape)
                h=h+lin(y,att+'o')
            key=prefix+('2.' if dec else '1.')
            z=norm(h,key+'layer_norm')
            h=h+lin(torch.relu(lin(z,key+'DenseReluDense.wi')),key+'DenseReluDense.wo')
            if i in (11,17,23):
                y=h if i!=23 else norm(h,side+'.final_layer_norm')
                outputs[side+str(i+1)]=y[:,0] if dec else (y*mask[:,:,None]).sum(1)/mask.sum(1,keepdims=True)
        h=norm(h,side+'.final_layer_norm')
    return outputs
def extract(t):
    dataset=json.loads((cache/'o4-direct.json').read_text())[t][128:]
    allrows=samples[t][0]+samples[t][1]+dataset
    start=time.time()
    length=np.array([len(r['ids']) for r in allrows])
    order=np.argsort(length)
    store={}
    for i in range(0,len(order),8):
        jj=order[i:i+8]
        L=length[jj].max()
        ix=torch.tensor([allrows[j]['ids']+[0]*(L-length[j]) for j in jj])
        mask=torch.arange(L)[None,:]<torch.tensor(length[jj])[:,None]
        vecs=features(emb[ix],bias(L),mask)
        for key,val in vecs.items():
            if key not in store:store[key]=np.empty((len(length),1024),'f')
            store[key][jj]=val.numpy()
        if i%80==0:print(t,i,round(time.time()-start,1),flush=True)
    ref=np.vstack([np.load(tf/f'base-features-{t}-7-{r}.npz')['h'] for r in (0,1)]+[np.load(tf/f'base-testh-{t}-7.npy')])
    v=store['decoder24']
    cos=(ref*v).sum(1)/(np.linalg.norm(v,axis=1)*np.linalg.norm(ref,axis=1))
    print(t,'cos',cos.min(),np.median(cos),'time',round(time.time()-start,1),flush=True)
    assert np.median(cos)>.99
    np.savez(out/f'private_{t}.npz',**store,idx=np.array([row['index'] for row in allrows]))
d=json.loads((orig/'design.json').read_text())
dat=cache/'o4-direct.json'
assert hashlib.sha256(dat.read_bytes()).hexdigest()==d['cache']
rows=json.loads(dat.read_text())
for t in ['mnli','yelp','imdb']:
    targets={'yelp':['amazon'],'imdb':['yelp'],'mnli':['rte','cb']}[t]
    z=rows[t][:128]
    for target in targets:
        assert not ({u['group'] for u in z} & {u['group'] for u in (rows[target][128:]+samples[target][0]+samples[target][1])})
    assert all(d['tasks'][t]['rows'][i]['index']==p['index'] for i,p in enumerate(z))
    for s in [7,27]:
        log=json.loads((orig/'logs'/f'{s}-{t}.json').read_text())
        assert log['design']==hashlib.sha256((orig/'design.json').read_bytes()).hexdigest()
        assert hashlib.sha256((orig/'weights'/f'{s}-{t}.npz').read_bytes()).hexdigest()==log['sha256']
        assert sorted(sum([st['idx'] for st in log['steps']],[]))==sorted(list(range(128))*2)
    if (out/f'private_train_{t}.npz').exists():continue
    length=np.array([len(a['ids']) for a in z]); order=np.argsort(length)
    h=np.empty((128,1024),np.float32)
    for i in range(0,128,8):
        jj=order[i:i+8];L=length[jj].max()
        ix=torch.tensor([z[j]['ids']+[0]*(L-length[j]) for j in jj])
        mask=torch.arange(L)[None,:]<torch.tensor(length[jj])[:,None]
        h[jj]=features(emb[ix],bias(L),mask)['encoder24'].numpy()
        if i%32==0:print(t,i,flush=True)
    y=np.array([d['tasks'][t]['labels'].index(a['gold']) for a in z])
    np.savez(out/f'private_train_{t}.npz',h=h,y=y)
    print(t,np.bincount(y),flush=True)

for t in ['rte','cb','yelp','amazon']:
    if not (out/f'private_{t}.npz').exists():extract(t)
