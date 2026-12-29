"""Run matched KD with two frozen teachers, using the previous training function unchanged."""
import json,csv,sys,hashlib,time,gc
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'yelp_amazon'
AG=HERE.parent/'ag128'
sys.path[:0]=[str(PREV),str(AG),str(HERE.parent/'gap_audit')]
import experiment as runner
from experiment import T5, mx, WORK, chunks, data, outputs, Tokenizer, digest, write
from design import RUN
runner.HERE=HERE

def load(p):return json.loads(p.read_text())

def teacher_logits(model,p,rows):
    z=np.zeros((128,3,32128),np.float16)
    for idx in chunks(rows,range(128),8):
        x,y=data(rows,idx)
        z[idx,:y.shape[1]]=np.array(model.forward(x,y,p,train=False).astype(mx.float16))
    assert np.isfinite(z).all()
    return z

def evaluate(model,p,splits,tok,labels,path,sha):
    n=sum(len(rows) for _,rows in splits)
    if path.exists():
        with path.open() as f:prior=list(csv.DictReader(f))
        if len(prior)==n and {r['sha256'] for r in prior}=={sha}:return
        raise ValueError(path)
    start=time.monotonic()
    out=[]
    for split,rows in splits:
        for idx in chunks(rows,range(len(rows)),12):
            out.extend(dict(split=split,sha256=sha,**r) for r in outputs(model,p,rows,idx,labels,tok))
    assert len(out)==len(set(r['group'] for r in out))==n
    with path.with_suffix('.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,list(out[0]))
        w.writeheader()
        w.writerows(sorted(out,key=lambda r:(r['split'],r['index'])))
    path.with_suffix('.tmp').replace(path)
    print('eval',path.stem,'rows',n,'s',round(time.monotonic()-start,1),flush=True)

def main():
    plan=load(HERE/'design.json')
    tag=digest(HERE/'design.json')
    assert plan['protocol']==digest(HERE/'protocol.md') and digest(PREV/'design.json')==plan['previous']
    path=WORK/'amazon-teacher-inputs.json'
    assert digest(path)==plan['cache_hash']
    sets=load(path)
    assert all(digest(RUN/file)==h for file,h in plan['sources'].items())
    tok=Tokenizer.from_file(str(WORK/'t5/tokenizer.json'))
    model=T5()
    write(HERE/'weights/modules.json',model.names)
    assert model.names==load(PREV/'weights/modules.json')
    teachers={k:model.old(k) for k in ('base','yelp')}
    assert teachers['base'] is None
    import torch
    for k,tensor in zip('AB',teachers['yelp']):
        src=torch.load(RUN/f'9-yelp/saved_weights/lora_weights_{k}.pt',weights_only=True,map_location='cpu')
        np.testing.assert_array_equal(np.array(tensor),np.stack([src[n].float().numpy() for n in model.names]))
    holdout=[('new',sets['holdout'])]
    old=load(WORK/'amazon.json')['rows']
    confirm=load(WORK/'amazon-fresh.json')
    assert [{k:v for k,v in r.items() if k!='ids'} for r in confirm]==load(PREV/'confirm_rows.json')
    legacy=[('original',old[128:]),('confirm',confirm)]
    labels={r['gold']:r['y'] for r in sets['D0']}
    assert len(labels)==5 and all(labels[r['gold']]==r['y'] for rows in sets.values() for r in rows)
    order=['D0','D1','D2','D3','D4','D5']
    for draw in order:
        train=sets[draw]
        legacy_mode=(draw=='D0')
        test=legacy if legacy_mode else holdout
        zs={k:teacher_logits(model,p,train) for k,p in teachers.items()}
        hashes={k:hashlib.sha256(z.tobytes()).hexdigest() for k,z in zs.items()}
        assert hashes['base']!=hashes['yelp']
        if legacy_mode:
            for k,z in zs.items():
                q=WORK/f'amazon-{k}.npy'
                if q.exists():np.testing.assert_array_equal(z,np.load(q))
            assert digest(WORK/'amazon-yelp.npy')==load(PREV/'design.json')['source_hashes']['amazon-yelp.npy']
        stats=HERE/f'teachers/{draw}.json'
        if stats.exists():assert load(stats)==hashes
        else:write(stats,hashes)
        print('teacher logits verified',draw,flush=True)
        for seed,w in plan['masks'][draw].items():
            for arm in (['base'] if legacy_mode else ['none','base','yelp']):
                a=draw+'_'+arm
                rec=runner.train(model,train,zs.get(arm),int(seed),a,dict(weights=([0.0]*128 if arm=='none' else w)),tag)
                student=mx.load(str(HERE/'weights'/(rec['name']+'.npz')))
                evaluate(model,(student['A'],student['B']),test,tok,labels,HERE/'predictions'/(rec['name']+'.csv'),rec['sha256'])
                del student
                mx.clear_cache()
                gc.collect()
            print('paired',draw,seed,flush=True)
        del zs
        print('complete',draw,flush=True)
    for k,p in teachers.items():
        teacher_id=digest(WORK/'t5/model.safetensors') if k=='base' else hashlib.sha256(json.dumps(plan['sources'],sort_keys=True).encode()).hexdigest()
        evaluate(model,p,holdout,tok,labels,HERE/f'teachers/{k}.csv',teacher_id)
    print('ALL COMPLETE',flush=True)

if __name__=='__main__':main()
