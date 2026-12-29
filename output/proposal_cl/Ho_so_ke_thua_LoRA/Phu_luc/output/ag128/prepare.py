"""Use only 128 target embeddings to fit geometry. Independent frozen prefixes."""
from pathlib import Path
import sys, hashlib, json, os, csv
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'gap_audit'))
from design import ORDER, TMP, RUN, train_cache, split, make, token_ids, verify
from src.sigroute.router.router import TBDPENRouter
from src.sigroute.expert.directed_teacher import DirectedReclaimController, DRConfig
from transformers import AutoTokenizer
import copy,torch

TASKS=('rte','amazon','multirc')
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def labelgroup(t,x):
    return ' '.join((x.partition('question:')[0] if t=='multirc' else x).casefold().split())
def sha(x):return hashlib.sha256(x.encode()).hexdigest()
def adapter(u):
    return RUN/f'{ORDER.index(u)+1}-{u}'/'saved_weights'
def sample(t,tok):
    d=split(t,'train')
    earlier={int(r['index']) for r in csv.DictReader(open(HERE.parent/'gap_audit/support.csv')) if r['task']==t}
    excluded={labelgroup(t,d['Instances'][j]['input']) for j in earlier}
    random=np.random.default_rng(12807+ORDER.index(t))
    rows=[]
    seen=set()
    for j in random.permutation(len(d['Instances'])):
        row=d['Instances'][j]
        key=labelgroup(t,row['input'])
        if key in excluded:continue
        prompt=make(t,row,d,'original')
        ids=token_ids(tok,prompt)
        if tuple(ids) in seen: continue
        seen.add(tuple(ids))
        excluded.add(key)
        rows.append(dict(index=int(j),group=sha(key),prompt_hash=sha(prompt),ids=ids,
                     y=tok.encode(row['output']),gold=row['output'],truncated=int(len(tok.encode(prompt,verbose=False))>512)))
        if len(rows)==320:break
    assert len(rows)==320, (t,len(rows))
    return rows

def make_task(t,rows,router):
    j=ORDER.index(t)
    training=rows[:128]
    x=train_cache(t)[[r['index'] for r in training]]
    router.add_task(t,x.astype(float))
    ctrl=DirectedReclaimController(router,ORDER,j,DRConfig(enabled=True,log=False))
    s,p=ctrl.assign_teacher(x)
    g=router.training_geometry(x,t)
    geom=np.maximum(g['bprox'],g['component_entropy'])
    raw=np.clip((g['component_pi']+1e-8)**(-.6),.5,3)*(1+geom)
    eligible=[u for u,active in ctrl.active.items() if active]
    keep=np.flatnonzero(s>=0)
    f=[ORDER[i] if i>=0 else '' for i in s]
    rng=np.random.default_rng(4207+j)
    perm=rng.permutation(keep)
    rand=rng.choice(eligible,len(keep)) if len(keep) else []
    for i,r in enumerate(training):
        r.update(boundary=float(geom[i]),raw=float(raw[i]),prox=float(p[i]),F=f[i],G='',D='')
    for i,k,d in zip(keep,perm,rand):
        training[i].update(G=f[k],D=str(d))
    np.testing.assert_allclose(g['bprox'][keep],p[keep],atol=.00001)
    print(t,'train labels',Counter(r['gold'] for r in training),'overlap',ctrl.overlap,
          'eligible',eligible,'F',Counter(f),'change',sum(r['F']!=r['G'] for r in training),
          'trunc',sum(r['truncated'] for r in training),sum(r['truncated'] for r in rows[128:]),flush=True)
    assert len(keep)>=12
    obj=dict(task=t,options=eligible,overlaps=ctrl.overlap,rows=rows,cal=[int(i) for i in keep[:12]])
    (HERE/f'{t}.json').write_text(json.dumps({**obj,'rows':[{k:v for k,v in r.items() if k!='ids'} for r in rows]},indent=1))
    (TMP/f'{t}.json').write_text(json.dumps(obj))
    return eligible

def main():
    verify()
    tok=AutoTokenizer.from_pretrained(TMP/'t5',local_files_only=True)
    router=TBDPENRouter(d=1024,K=5,til_degradation=False,router_mode='copula',copula_rank=0,partition_seed=7,device='cpu')
    old=set()
    for t in ORDER:
        if t in TASKS:old.update(make_task(t,sample(t,tok),copy.deepcopy(router)))
        if t==TASKS[-1]:break
        router.add_task(t,train_cache(t).astype(float))
    hashes={}
    for u in sorted(old):
        mat={}
        for key in 'AB':
            path=adapter(u)/f'lora_weights_{key}.pt'
            hashes[str(path.relative_to(RUN))]=digest(path)
            m=torch.load(path,weights_only=True,map_location='cpu')
            assert len(m)==144
            mat.update({k+'.'+key:v.float().numpy() for k,v in m.items()})
        np.savez(TMP/(u+'-old.npz'),**mat)
    (HERE/'checkpoints.json').write_text(json.dumps(hashes,indent=2))
if __name__=='__main__':main()
