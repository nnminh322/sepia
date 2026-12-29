"""Additional random draws with a fixed 32-example supervised source-selection budget."""
from shared import *
from lock import verify,TMP,ORDER,split,key,build,train_cache,TBDPENRouter,AutoTokenizer,copy
from collections import Counter
HERE=OUT/'draws'
def main():
    verify()
    main=load(OUT/'design.json')
    assert digest(TMP/'o4-direct.json')==v.D['cache']
    original=load(TMP/'o4-direct.json')
    tok=AutoTokenizer.from_pretrained(TMP/'t5',local_files_only=True)
    router=TBDPENRouter(d=1024,K=5,til_degradation=False,router_mode='copula',copula_rank=0,partition_seed=7,device='cpu')
    plan=dict(parent=digest(OUT/'design.json'),protocol=digest(OUT/'draws.md'),samples={})
    sets={}
    pilot=v.csvrows(OUT.parent/'gap_audit/support.csv')
    for j,t in enumerate(ORDER):
        tr=split(t,'train')
        data=original[t]
        forbidden={key(t,tr['Instances'][int(r['index'])]['input']) for r in pilot if r['task']==t}
        forbidden.update(r['group'] for r in data[:32]+data[128:])
        hashes={r['token_hash'] for r in data[:32]+data[128:]}
        emb=train_cache(t)
        for s in [27,47]:
            name=f'{s}-{t}'
            rng=np.random.default_rng(210000+1000*s+j)
            for attempt in range(1,101):
                omit=forbidden.copy();seen=hashes.copy()
                rows=copy.deepcopy(data[:32])
                for ix in rng.permutation(len(tr['Instances'])):
                    if key(t,tr['Instances'][ix]['input']) in omit:continue
                    r=build(t,tr,ix,tok)
                    if r['token_hash'] in seen:continue
                    rows.append(r); omit.add(r['group']);seen.add(r['token_hash'])
                    if len(rows)==128:break
                counts=Counter(r['gold'] for r in rows)
                if len(rows)==128 and set(counts)==set(order_labels(t)) and min(counts.values())>=3:break
            else:raise ValueError(t)
            x=emb[[r['index'] for r in rows]]
            local=copy.deepcopy(router)
            local.add_task(t,x.astype(float))
            g=local.training_geometry(x,t)
            b=np.maximum(g['bprox'],g['component_entropy'])
            raw=np.clip((g['component_pi']+1e-8)**(-.6),.5,3)*(1+b)
            for i,r in enumerate(rows):r.update(raw=float(raw[i]),boundary=float(b[i]))
            sets[name]=rows
            overlap=len(set(r['index'] for r in data[:128])&set(r['index'] for r in rows))
            plan['samples'][name]=dict(seed=s,task=t,attempt=attempt,original_overlap=overlap,source=views(main,t).get('old7','base'),
                                      rows=[{k:val for k,val in r.items() if k!='ids'} for r in rows])
            print(name,'overlap',overlap,'attempt',attempt,flush=True)
        if j<14:router.add_task(t,emb.astype(float))
    cache=TMP/'o4-readout-draws.json'
    cache.write_text(json.dumps(sets))
    plan['cache']=digest(cache)
    dest=HERE/'design.json'
    if dest.exists():assert load(dest)==plan
    else:write(dest,plan)
    print('locked',digest(dest))
if __name__=='__main__':main()
