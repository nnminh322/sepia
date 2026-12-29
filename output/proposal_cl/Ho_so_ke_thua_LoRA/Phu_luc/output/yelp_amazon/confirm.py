"""Score the locked holdout. Run the four primary conditions before the exploratory arms."""
from pathlib import Path
import sys,os,json,hashlib,csv,time
import numpy as np
HERE=Path(__file__).resolve().parent
AG=HERE.parent/'ag128'
sys.path.insert(0,str(AG))
sys.path.insert(0,str(HERE.parent/'gap_audit'))
from design import split,make,token_ids,TMP,RUN
ARMS=['none','all','sig50','rnd50','sig25','rnd25','sig75','rnd75']
def sha(x):return hashlib.sha256(x.encode()).hexdigest()
def key(x):return sha(' '.join(x.lower().split()))
def fresh():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(TMP/'t5',local_files_only=True)
    am=split('amazon','train')
    old=json.loads((TMP/'amazon.json').read_text())['rows']
    seen={tuple(r['ids']) for r in old}
    support={int(r['index']) for r in csv.DictReader(open(HERE.parent/'gap_audit/support.csv')) if r['task']=='amazon'}
    excluded={int(r['index']) for r in old}|support
    omit={key(am['Instances'][i]['input']) for i in excluded}
    for task,subset in [('amazon','test'),('yelp','train')]:
        omit.update(key(r['input']) for r in split(task,subset)['Instances'])
    rng=np.random.default_rng(314159)
    rows=[]
    for i in rng.permutation(len(am['Instances'])):
        r=am['Instances'][i]
        group=key(r['input'])
        if i in excluded or group in omit:continue
        s=make('amazon',r,am,'original')
        ids=token_ids(tok,s)
        if tuple(ids) in seen:continue
        seen.add(tuple(ids));omit.add(group)
        rows.append(dict(index=int(i),group=group,gold=r['output'],prompt_hash=sha(s),y=tok.encode(r['output']),ids=ids,
                         truncated=int(len(tok.encode(s,verbose=False))>512)))
        if len(rows)==192:break
    assert len(rows)==192 and not excluded.intersection(r['index'] for r in rows)
    public=[{k:v for k,v in row.items() if k!='ids'} for row in rows]
    target=HERE/'confirm_rows.json'
    if target.exists():assert public==json.loads(target.read_text())
    else:target.write_text(json.dumps(public,indent=1))
    (TMP/'amazon-fresh.json').write_text(json.dumps(rows))
    print('Locked 192 new cases',sha(json.dumps(public)),flush=True)

def verify_yelp(model):
    from experiment import read_task,data,chunks,mx
    import torch
    rows=read_task('amazon')['rows'][:128]
    path=RUN/'9-yelp'/'saved_weights'
    old=model.old('yelp')
    for k,x in zip('AB',old):
        given=torch.load(path/f'lora_weights_{k}.pt',weights_only=True,map_location='cpu')
        np.testing.assert_array_equal(np.array(x),np.stack([given[n].float().numpy() for n in model.names]))
    expected=np.load(TMP/'amazon-yelp.npy',mmap_mode='r')
    max_err=0.
    matches=0
    for idx in chunks(rows,range(128),batch=8):
        x,y=data(rows,idx)
        z=np.array(model.forward(x,y,old).astype(mx.float16))
        ref=expected[idx,:y.shape[1]]
        max_err=max(max_err,float(np.abs(z-ref).max()))
        matches+=int((z==ref).all(axis=(1,2)).sum())
    print('Cached Yelp check',matches,max_err,flush=True)
    assert max_err<0.01
    (HERE/'teacher_check.json').write_text(json.dumps(dict(matched=matches,max_abs=max_err,checked=128)))

def main():
    from experiment import T5,read_task,Tokenizer,outputs,chunks,digest,mx
    from collections import Counter
    data=json.loads((TMP/'amazon-fresh.json').read_text())
    assert [{k:v for k,v in r.items() if k!='ids'} for r in data]==json.loads((HERE/'confirm_rows.json').read_text())
    plan=json.loads((HERE/'design.json').read_text())
    model=T5()
    verify_yelp(model)
    tok=Tokenizer.from_file(str(TMP/'t5/tokenizer.json'))
    labels={r['gold']:r['y'] for r in read_task('amazon')['rows'][:128]}
    for seed,arm in [(s,a) for arms in (ARMS[:4],ARMS[4:]) for s in plan['seeds'] for a in arms]:
        name=f'{seed}-{arm}'
        rec=json.loads((HERE/'logs'/(name+'.json')).read_text())
        path=HERE/'weights'/(name+'.npz')
        assert digest(path)==rec['sha256'] and rec['design']==digest(HERE/'design.json')
        dest=HERE/'confirm'/(name+'.csv')
        if dest.exists() and len(list(csv.DictReader(dest.open())))==192:continue
        start=time.monotonic()
        params=mx.load(str(path))
        p=params['A'],params['B']
        out=[]
        for idx in chunks(data,range(192),batch=12):
            out.extend(dict(seed=seed,arm=arm,sha256=rec['sha256'],**r) for r in outputs(model,p,data,idx,labels,tok))
        assert len(out)==192 and len({r['group'] for r in out})==192
        temp=dest.with_suffix('.tmp')
        with temp.open('w',newline='') as fp:
            w=csv.DictWriter(fp,list(out[0]))
            w.writeheader();w.writerows(sorted(out,key=lambda r:r['index']))
        temp.replace(dest)
        print('confirm',name,'correct',sum(r['em'] for r in out),'seconds',round(time.monotonic()-start,2),flush=True)
        mx.clear_cache()
if __name__=='__main__':
    if '--prepare' in sys.argv:fresh()
    else:main()
