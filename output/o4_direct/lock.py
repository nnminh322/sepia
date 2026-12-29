"""Freeze the chronological inventory, train sets, calibration slices and held-out test inputs."""
from pathlib import Path
import json, hashlib, sys, csv, copy
import numpy as np
H=Path(__file__).resolve().parent
AG=H.parent/'ag128'
PREV=H.parent/'yelp_amazon'
sys.path[:0]=[str(H.parent/'gap_audit'),str(AG)]
from design import ORDER, RUN, DATA, TMP, split, make, token_ids, train_cache, verify
from src.sigroute.router.router import TBDPENRouter
from transformers import AutoTokenizer

def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def key(t,s):
    v=s.partition('question:')[0] if t=='multirc' else s
    return sha(' '.join(v.casefold().split()))
def build(t,d,i,tok):
    r=d['Instances'][i]; s=make(t,r,d,'original')
    ids=token_ids(tok,s)
    return dict(index=int(i),group=key(t,r['input']),prompt_hash=sha(s),token_hash=sha(json.dumps(ids)),
                ids=ids,y=tok.encode(r['output']),gold=r['output'],truncated=int(len(tok.encode(s,verbose=False))>512))
def main():
    verify()
    assert (RUN/'task_order.txt').read_text().strip().split(',')==ORDER and len(ORDER)==15
    tok=AutoTokenizer.from_pretrained(TMP/'t5',local_files_only=True)
    router=TBDPENRouter(d=1024,K=5,til_degradation=False,router_mode='copula',copula_rank=0,partition_seed=7,device='cpu')
    d=dict(order=ORDER,seeds=[7,27,47],cal=32,protocol=digest(H/'protocol.md'),tasks={},old={},reuse={})
    sets={}; forbidden=set()
    with (H.parent/'gap_audit/support.csv').open() as f:pilot=list(csv.DictReader(f))
    for j,t in enumerate(ORDER):
        tr=split(t,'train'); te=split(t,'test')
        assert te['Instances']==split(t,'dev')['Instances']
        omit={key(t,tr['Instances'][int(r['index'])]['input']) for r in pilot if r['task']==t}
        forbidden.update(key(t,r['input']) for r in tr['Instances'])
        rows=[]; seen=set()
        for i in np.random.default_rng(12807+j).permutation(len(tr['Instances'])):
            if key(t,tr['Instances'][i]['input']) in omit:continue
            r=build(t,tr,i,tok)
            if r['token_hash'] in seen:continue
            rows.append(r); omit.add(r['group']); seen.add(r['token_hash'])
            if len(rows)==128:break
        labels=sorted({r['gold'] for r in rows})
        assert len(rows)==128 and set(labels)=={r['output'] for r in tr['Instances']},t
        emb=train_cache(t)
        x=emb[[r['index'] for r in rows]]
        local=copy.deepcopy(router)
        local.add_task(t,x.astype(float))
        g=local.training_geometry(x,t)
        b=np.maximum(g['bprox'],g['component_entropy'])
        raw=np.clip((g['component_pi']+1e-8)**(-.6),.5,3)*(1+b)
        for k,r in enumerate(rows):r.update(raw=float(raw[k]),boundary=float(b[k]))
        if t in ('rte','multirc','amazon'):
            for r,v in zip(rows,read(AG/f'{t}.json')['rows'][:128]):
                assert all(r[a]==v[a] for a in ('index','group','prompt_hash','gold','y','raw','boundary'))
            for seed in ([7,27,47] if t=='amazon' else [7]):
                home,name=(AG,f'{t}-7-B') if seed==7 else (PREV,f'{seed}-none')
                log=home/('' if seed==7 else 'logs')/f'{name}.json'
                p=home/f'weights/{name}.npz'
                assert digest(p)==read(log)['sha256'] and len(read(log)['steps'])==32
                d['reuse'][f'{seed}-{t}']=dict(path=str(p.relative_to(H.parent)),log=str(log.relative_to(H.parent)),sha256=digest(p))
        used=set()
        for i in np.random.default_rng(410070+j).permutation(len(te['Instances'])):
            item=te['Instances'][i]
            if not item['output'].strip('- '):continue
            assert item['output'] in labels
            group=key(t,item['input'])
            if group in forbidden or group in used:continue
            r=build(t,te,i,tok)
            if r['token_hash'] in seen:continue
            used.add(group); seen.add(r['token_hash']); rows.append(r)
            if len(rows)==320:break
        assert len(rows)>=178 and len(set(r['group'] for r in rows))==len(rows)
        if j<14:
            router.add_task(t,emb.astype(float))
            d['old'][t]={str(p.relative_to(RUN)):digest(p) for p in [RUN/f'{j+1}-{t}/saved_weights/lora_weights_{a}.pt' for a in 'AB']}
        sets[t]=rows
        d['tasks'][t]=dict(labels=labels,n_test=len(rows)-128,train_sha=digest(DATA/t/'train.json'),test_sha=digest(DATA/t/'test.json'),
                    rows=[{k:v for k,v in r.items() if k!='ids'} for r in rows])
        print(t,'test',len(rows)-128,'truncated',sum(r['truncated'] for r in rows[128:]),flush=True)
    d['cache']=sha(json.dumps(sets))
    path=H/'design.json'
    if path.exists():assert read(path)==d
    else:path.write_text(json.dumps(d,indent=1))
    (TMP/'o4-direct.json').write_text(json.dumps(sets))
    print('locked',digest(path))
if __name__=='__main__':main()
