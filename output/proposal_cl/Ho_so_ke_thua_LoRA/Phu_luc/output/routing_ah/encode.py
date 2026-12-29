"""Offline per-example encoding only. Streaming learners see disjoint training indices."""
import os,sys,time,hashlib,csv,json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'ag128'))
from t5mlx import mx,T5,WORK
Z=WORK/'ah'
def rows(ds):
    checks={j:i for i,j in [line.split() for line in (H.parent/'id_ext/sources.sha256').read_text().splitlines()]}
    checks.update({'data_with_marker.json':'2f781b172761ee1f2afb554e6a82c8e8fbd4ef17e8ad90c072c438a2500a062f','id2label.json':'157dcfe66976f72b2b2954629c73367c7659279bf4fc6a56551829f3475f2c4b'})
    def read(p):
        assert hashlib.sha256(p.read_bytes()).hexdigest()==checks[p.name]
        return p.read_text()
    D=WORK/'id_ext'
    data=[]
    if ds=='bank':
        labels=json.loads((H.parent/'routing_benchmarks/categories.json').read_text())
        for s in ['train','test']:
            for r in csv.DictReader(read(D/f'bank_{s}.csv').splitlines()):
                data.append((r['text'],labels.index(r['category']),s=='train'))
    elif ds=='clinc':
        d=json.loads(read(D/'clinc_source.json'))
        labels=sorted(set(l for _,l in d['train']))
        for s in ['train','test']:
            for t,l in d[s]:data.append((t,labels.index(l),s=='train'))
    else:
        assert ds=='few'
        labels=json.loads(read(Z/'id2label.json'))
        for l,v in json.loads(read(Z/'data_with_marker.json')).items():
            assert len(v)==700
            for r in v:
                t=' '.join(r['tokens'])
                for j,m in enumerate(('[E11]','[E12]','[E21]','[E22]')):
                    t=t.replace(m,f'<extra_id_{j}>')
                data.append((t,labels.index(l),False))
    return data,labels
def run(ds,model):
    start=time.time()
    tok=Tokenizer.from_file(str(WORK/'t5/tokenizer.json'));tok.no_truncation()
    data,labels=rows(ds)
    ids=[tok.encode(t,add_special_tokens=False).ids+[1] for t,_,_ in data]
    lengths=np.array(list(map(len,ids)))
    print(ds,len(data),lengths.max(),lengths.sum(),(lengths<=32).mean())
    assert lengths.max()<=512
    entity=np.zeros((len(ids),4),int)
    if ds=='few':
        markers=[tok.token_to_id(f'<extra_id_{k}>') for k in range(4)]
        for i,r in enumerate(ids):entity[i]=[r.index(k) for k in markers]
        print('empty spans',np.sum(entity[:,1::2]-entity[:,::2]<=1))
    ix=np.argsort(lengths)[::-1];pos=np.empty_like(ix)
    pos[ix]=lengths[ix].cumsum()-lengths[ix]
    hmap=np.memmap(Z/f'{ds}.bin',mode='w+',dtype='float16',shape=(lengths.sum(),1024))
    z=np.empty((3 if ds=='few' else 2,len(data),1024),np.float32)
    n=0
    while n<len(ix):
        l=(lengths[ix[n]]+7)//8*8
        batch=ix[n:n+min(96,3072//l)]
        a=np.zeros((len(batch),l),np.int32)
        for j,i in enumerate(batch):a[j,:lengths[i]]=ids[i]
        out=np.array(model.encode(mx.array(a),{})[0].astype(mx.float16))
        for j,i in enumerate(batch):
            h=out[j,:lengths[i]]
            hmap[pos[i]:pos[i]+len(h)]=h
            f=h.astype(np.float32)
            z[0,i]=f.mean(0);z[1,i]=f[:32].mean(0)
            if ds=='few':
                a1,b1,a2,b2=entity[i]
                z[2,i]=(f[a1+1:max(b1,a1+2)].mean(0)+f[a2+1:max(b2,a2+2)].mean(0))*.5
        n+=len(batch)
        if n%2000<len(batch):print(ds,n,round(time.time()-start,1))
    hmap.flush()
    assert np.isfinite(z).all()
    np.savez(Z/f'{ds}.npz',z=z,pos=pos,length=lengths,y=np.array([r[1] for r in data]),train=np.array([r[2] for r in data]),labels=labels)
    print('done',ds,round(time.time()-start,1))
if __name__=='__main__':
    model=T5()
    for ds in sys.argv[1:]:run(ds,model)
