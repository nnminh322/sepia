"""Lock a disjoint holdout and five draws. No teacher probabilities enter the primary masks."""
import hashlib, csv, sys, json, copy, os
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'yelp_amazon'
AG=HERE.parent/'ag128'
sys.path[:0]=[str(HERE.parent/'gap_audit'),str(AG)]
from design import verify, TMP, split, make, token_ids, ORDER, train_cache, RUN, DATA
from src.sigroute.router.router import TBDPENRouter
from transformers import AutoTokenizer

def load(p):return json.loads(p.read_text())
def sha(x):return hashlib.sha256(x.encode()).hexdigest()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(s):return ' '.join(s.casefold().split())
def lock(path,d):
    if path.exists():
        assert load(path)==d, path
    else:
        tmp=path.with_suffix('.partial')
        tmp.write_text(json.dumps(d,indent=1))
        tmp.replace(path)

def main():
    verify()
    ref=load(PREV/'design.json')
    assert all(digest(RUN/file)==h for file,h in ref['adapter_hashes'].items())
    assert abs(ref['mass']-1.068855338145324)<1e-12
    tok=AutoTokenizer.from_pretrained(TMP/'t5',local_files_only=True)
    am=split('amazon','train')
    inputs=am['Instances']
    old=load(TMP/'amazon.json')['rows']
    assert [{k:v for k,v in r.items() if k!='ids'} for r in old]==load(AG/'amazon.json')['rows']
    fresh=load(PREV/'confirm_rows.json')
    pilot={int(r['index']) for r in csv.DictReader(open(HERE.parent/'gap_audit/support.csv')) if r['task']=='amazon'}
    excluded=pilot|{r['index'] for r in old+fresh}
    omit={key(inputs[i]['input']) for i in excluded}
    for t,s in [('yelp','train'),('amazon','test')]:
        omit.update(key(r['input']) for r in split(t,s)['Instances'])
    def prompt(i):return make('amazon',inputs[i],am,'original')
    seen={tuple(token_ids(tok,prompt(i))) for i in excluded}
    cases=[]
    for ix in np.random.default_rng(602214).permutation(len(inputs)):
        i=int(ix)
        s=key(inputs[i]['input'])
        if s in omit:continue
        q=prompt(i)
        ids=token_ids(tok,q)
        if tuple(ids) in seen:continue
        omit.add(s)
        seen.add(tuple(ids))
        gold=inputs[i]['output']
        cases.append(dict(index=i,group=sha(s),prompt_hash=sha(q),token_hash=sha(json.dumps(ids)),
                          y=tok.encode(gold),gold=gold,truncated=int(len(tok.encode(q,verbose=False))>512),ids=ids))
        if len(cases)==384+5*128:break
    assert len(cases)==1024
    router=TBDPENRouter(d=1024,K=5,til_degradation=False,router_mode='copula',copula_rank=0,partition_seed=7,device='cpu')
    for t in ORDER:
        if t=='amazon':break
        router.add_task(t,train_cache(t).astype(float))
    embeddings=train_cache('amazon')
    def geometry(rows):
        x=embeddings[[r['index'] for r in rows]]
        rt=copy.deepcopy(router)
        rt.add_task('amazon',x.astype(float))
        g=rt.training_geometry(x,'amazon')
        b=np.maximum(g['bprox'],g['component_entropy'])
        raw=np.clip((g['component_pi']+1e-8)**(-.6),.5,3)*(1+b)
        for i,r in enumerate(rows):
            if 'boundary' in r:
                assert abs(r['boundary']-b[i])<1e-6 and abs(r['raw']-raw[i])<1e-6
            else:r.update(boundary=float(b[i]),raw=float(raw[i]))
    sets={'holdout':cases[:384],'D0':old[:128]}
    geometry(sets['D0'])
    plan={'mass':ref['mass'],'masks':{},'sources':ref['adapter_hashes'],'protocol':digest(HERE/'protocol.md'),
          'previous':digest(PREV/'design.json'),'amazon_train':digest(DATA/'amazon/train.json')}
    plan['masks']['D0']={str(s):ref['masks'][str(s)]['rnd50']['weights'] for s in ref['seeds']}
    for k in range(1,6):
        name=f'D{k}'
        rows=cases[384+(k-1)*128:384+k*128]
        assert len({r['gold'] for r in rows})==5
        geometry(rows)
        sets[name]=rows
        plan['masks'][name]={}
        for seed in [7,27,47]:
            m=np.zeros(128)
            m[np.random.default_rng(900000+1000*k+seed).permutation(128)[:64]]=8*ref['mass']/64
            plan['masks'][name][str(seed)]=m.tolist()
    for m in plan['masks'].values():
        for w in m.values():
            assert np.count_nonzero(w)==64 and abs(sum(w)/8-ref['mass'])<1e-10
    plan['rows']={k:[{a:b for a,b in r.items() if a!='ids'} for r in rows] for k,rows in sets.items()}
    plan['cache_hash']=sha(json.dumps(sets))
    lock(HERE/'design.json',plan)
    (TMP/'amazon-teacher-inputs.json').write_text(json.dumps(sets))
    print('Locked',digest(HERE/'design.json'),{k:len(r) for k,r in sets.items()},flush=True)
if __name__=='__main__':main()
