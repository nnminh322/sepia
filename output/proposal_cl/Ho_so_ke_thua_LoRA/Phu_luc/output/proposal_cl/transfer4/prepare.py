from shared4 import *
from collections import Counter
sys.path.insert(0,str(O/'o4_direct'))
from lock import build,split,key,AutoTokenizer,DATA
tok=AutoTokenizer.from_pretrained(WORK/'t5',local_files_only=True)
out={};plan=dict(protocol=digest(P/'plan.md'),seed=SEEDS,order=d['order'],targets={})
for t in SRC:
    tr=split(t,'train')
    assert digest(DATA/t/'train.json')==d['tasks'][t]['train_sha'] and digest(DATA/t/'test.json')==d['tasks'][t]['test_sha']
    labels=d['tasks'][t]['labels']
    tst=datasets[t][128:]
    avoid={q['group'] for q in tst};tok_avoid={q['token_hash'] for q in tst}
    used=set();hashes=set()
    for v in [SRC[t],OTHER[t]]:
        avoid.update(q['group'] for q in datasets[v][:128])
    meta=dict(source=SRC[t],other=OTHER[t],test=[r['index'] for r in tst],draws=[])
    out[t]=[]
    for draw in DRAWS:
        seed=90351+50*d['order'].index(t)+draw
        rng=np.random.default_rng(seed)
        order=rng.permutation(len(tr['Instances']))
        rows=[];seen=set();ht=set()
        for repeat in [False,True]:
            for i in order:
                group=key(t,tr['Instances'][i]['input'])
                if group in avoid or group in seen or ((group in used)!=repeat):continue
                r=build(t,tr,i,tok)
                if r['token_hash'] in ht|tok_avoid or (not repeat and r['token_hash'] in hashes):continue
                rows.append(r);seen.add(group);ht.add(r['token_hash'])
                if len(rows)==128:break
            if len(rows)==128:break
        assert len(rows)==128 and {r['gold'] for r in rows}==set(labels)
        for z in range(1000):
            ix=rng.permutation(128)
            if set(rows[i]['gold'] for i in ix[:16])==set(labels):break
        else:raise ValueError(t)
        rows=[rows[i] for i in ix]
        assert all(q['y']==next(a['y'] for a in datasets[t][:128] if a['gold']==q['gold']) for q in rows)
        out[t].append(rows)
        adm=dict(draw=draw,seed=seed,overlap=len(used&seen),token_overlap=len(hashes&ht),idx=[q['index'] for q in rows],counts={str(n):dict(Counter(q['gold'] for q in rows[:n])) for n in N},truncated=sum(q['truncated'] for q in rows))
        print(t,draw,adm['overlap'],adm['counts']['16'],adm['counts']['128'],adm['truncated'])
        meta['draws'].append(adm);used.update(seen);hashes.update(ht)
    plan['targets'][t]=meta
write(Z/'samples.json',out)
plan['cache']=digest(Z/'samples.json')
if (P/'design.json').exists():assert plan==read(P/'design.json')
else:write(P/'design.json',plan)
