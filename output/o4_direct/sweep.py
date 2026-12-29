"""O4 prefix sweep. Score the frozen prefix, the base model and no-KD 128-shot students."""
import csv,sys,json,hashlib,time,gc,os
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
AG=H.parent/'ag128'
sys.path[:0]=[str(H.parent/'yelp_amazon'),str(AG),str(H.parent/'gap_audit')]
import experiment as runner
from experiment import mx, T5, Tokenizer, outputs, chunks, WORK, digest, write
from design import RUN
import torch
runner.HERE=H

def read(p):return json.loads(p.read_text())
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def frozen(model,d):
    params={}
    for name,hashes in d['old'].items():
        pair=[]
        for k in 'AB':
            file=next(key for key in hashes if key.endswith(k+'.pt'))
            path=RUN/file
            assert digest(path)==hashes[file]
            a=torch.load(path,weights_only=True,map_location='cpu')
            assert set(a)==set(model.names)
            v=np.stack([a[key].float().numpy() for key in model.names])
            assert v.shape==((144,8,1024) if k=='A' else (144,1024,8)) and np.isfinite(v).all()
            pair.append(mx.array(v))
        params[name]=tuple(pair)
        if (WORK/f'{name}-old.npz').exists():
            for u,v in zip(params[name],model.old(name)):np.testing.assert_array_equal(np.array(u),np.array(v))
    return params

def score(home,t,name,which,params,weight_id,rows,labels,tok,model,tag):
    dest=H/home/f'{t}__{name}.csv'
    if dest.exists():
        with dest.open() as fp:prior=list(csv.DictReader(fp))
        assert len(prior)==len(which) and {r['sha256'] for r in prior}=={weight_id} and {r['design'] for r in prior}=={tag}
        return prior
    start=time.monotonic()
    result=[]
    for idx in chunks(rows,which,batch=24 if home=='predictions' else 16):
        result.extend(dict(target=t,source=name,design=tag,sha256=weight_id,**z) for z in outputs(model,params,rows,idx,labels,tok))
    assert len(result)==len(which)==len(set(z['group'] for z in result))
    tmp=dest.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,list(result[0]))
        w.writeheader()
        w.writerows(sorted(result,key=lambda z:z['index']))
    tmp.replace(dest)
    print(home,t,name,len(result),'s',round(time.monotonic()-start,2),flush=True)
    return result

def main():
    d=read(H/'design.json')
    tag=digest(H/'design.json')
    assert digest(H/'protocol.md')==d['protocol'] and digest(WORK/'o4-direct.json')==d['cache']
    sets=read(WORK/'o4-direct.json')
    model=T5()
    assert model.names==read(AG/'weights/modules.json')
    write(H/'weights/modules.json',model.names)
    old=frozen(model,d)
    hashes={name:sha(json.dumps(h,sort_keys=True)) for name,h in d['old'].items()}
    tok=Tokenizer.from_file(str(WORK/'t5/tokenizer.json'))
    print('Verified',len(old),'frozen adapters',flush=True)
    for j,t in enumerate(d['order']):
        rows=sets[t]
        labels={r['gold']:r['y'] for r in rows[:128]}
        assert sorted(labels)==d['tasks'][t]['labels'] and all(labels[r['gold']]==r['y'] for r in rows)
        prefix=d['order'][:j]
        test=range(128,len(rows))
        print('START',t,flush=True)
        cal={}
        for source in prefix:
            pred=score('selection',t,source,range(d['cal']),old[source],hashes[source],rows,labels,tok,model,tag)
            cal[source]=dict(correct=sum(int(r['em']) for r in pred),nll=sum(float(r['nll']) for r in pred)/len(pred))
        pick=min(prefix,key=lambda u:(-cal[u]['correct'],cal[u]['nll'],prefix.index(u))) if j else None
        path=H/f'selection/{t}.json'
        obj=dict(design=tag,chosen=pick,cal=cal)
        if path.exists():assert read(path)==obj
        else:write(path,obj)
        for source in prefix:
            score('predictions',t,source,test,old[source],hashes[source],rows,labels,tok,model,tag)
        score('predictions',t,'base',test,None,'bb566a699a6939ffa2ac2fa7eb26fd02b13d4d14956186d7af1e46ce19c67d32',rows,labels,tok,model,tag)
        mx.clear_cache()
        for seed in d['seeds']:
            key=f'{seed}-{t}'
            if key in d['reuse']:
                entry=d['reuse'][key]
                p=H.parent/entry['path']
                weight_id=entry['sha256']
            else:
                rec=runner.train(model,rows,None,seed,t,dict(weights=[0.]*128),tag)
                p=H/f'weights/{key}.npz'
                weight_id=rec['sha256']
            assert digest(p)==weight_id
            u=mx.load(str(p))
            score('predictions',t,f'new{seed}',test,(u['A'],u['B']),weight_id,rows,labels,tok,model,tag)
            del u
            gc.collect()
            mx.clear_cache()
        print('COMPLETE',j+1,t,flush=True)
    print('DONE',flush=True)
if __name__=='__main__':main()
