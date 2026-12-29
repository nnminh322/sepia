"""BANKING77 raw PolyAI split, SEQ* 7 groups. Cache frozen features separately."""
from pathlib import Path
import sys,os,json,csv,hashlib,time
import numpy as np
from tokenizers import Tokenizer
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'ag128'))
from t5mlx import mx,T5,WORK
labels=json.loads((H/'categories.json').read_text())
assert len(labels)==len(set(labels))==77
def load():
    out=[]
    tok=Tokenizer.from_file(str(WORK/'t5/tokenizer.json'));tok.no_truncation()
    checks={j:i for i,j in [line.split() for line in (H.parent/'id_ext/sources.sha256').read_text().splitlines()]}
    for split in ['train','test']:
        p=WORK/'id_ext'/('bank_'+split+'.csv')
        assert hashlib.sha256(p.read_bytes()).hexdigest()==checks[p.name]
        with p.open(newline='') as f:
            for i,r in enumerate(csv.DictReader(f)):
                z=tok.encode(r['text'],add_special_tokens=False).ids+[1]
                assert 1<=len(z)<=512
                out.append((split,i,labels.index(r['category']),z))
    return out
def encode(rows):
    path=WORK/'routing_bank7.npz'
    tag=hashlib.sha256(Path(__file__).read_bytes()+json.dumps(rows).encode()).hexdigest()
    if path.exists():
        with np.load(path) as f:
            if f['tag']==tag:return f['z'].astype(float)
    model=T5();start=time.time()
    z=np.empty((2,len(rows),1024),np.float32)
    ix=sorted(range(len(rows)),key=lambda i:-len(rows[i][-1]))
    n=0
    while n<len(ix):
        l=(len(rows[ix[n]][-1])+7)//8*8
        batch=ix[n:n+min(96,3072//l)]
        a=np.zeros((len(batch),l),np.int32)
        for j,i in enumerate(batch):a[j,:len(rows[i][-1])]=rows[i][-1]
        x=mx.array(a);h=model.encode(x,{})[0].astype(mx.float32)
        for j,m in enumerate([x!=0,(x!=0)&(mx.arange(l)[None,:]<32)]):
            w=m.astype(mx.float32)[:,:,None]
            z[j,batch]=np.array((h*w).sum(1)/w.sum(1))
        n+=len(batch)
        if n%1000<len(batch):print(n,round(time.time()-start,1),flush=True)
    assert np.isfinite(z).all()
    np.savez(path,tag=tag,z=z)
    return z.astype(float)
if __name__=='__main__':
    rows=load()
    for s in ('train','test'):
        a=[r for r in rows if r[0]==s]
        print(s,len(a),sum(len(r[-1])<=32 for r in a))
    encode(rows)
