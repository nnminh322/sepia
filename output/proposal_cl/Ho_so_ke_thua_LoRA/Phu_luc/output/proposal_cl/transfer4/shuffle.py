from shared4 import *
from collections import Counter
ex.HERE=Z
for sub in ['logs','weights']:(Z/sub).mkdir(exist_ok=True)
m=T5();start=time.time()
for t in ['yelp','mnli','imdb']:
    for s in SEEDS:
        rows=datasets[t][:128]
        p=np.random.default_rng(71000+100*d['order'].index(t)+s).permutation(128)
        shuffled=[dict(r,gold=rows[i]['gold'],y=rows[i]['y']) for r,i in zip(rows,p)]
        assert Counter(r['gold'] for r in shuffled)==Counter(r['gold'] for r in rows)
        eq=sum(a['gold']==b['gold'] for a,b in zip(shuffled,rows))
        tag=digest(Path(__file__))
        old=log(t,s)
        rec=ex.train(m,shuffled,None,s,'shuffle-'+t,dict(weights=[0.]*128),tag)
        assert rec['init']==old['init'] and [a['idx'] for a in rec['steps']]==[a['idx'] for a in old['steps']]
        write(P/f'shuffle_{t}_{s}.json',dict(src=t,seed=s,assign=p.tolist(),same=eq,counts=dict(Counter(a['gold'] for a in rows)),old=old['sha256'],new=rec['sha256'],init=rec['init']))
        print('SOURCE',t,s,eq,round(time.time()-start,1))
        mx.clear_cache()
