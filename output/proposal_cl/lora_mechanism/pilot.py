"""O4 128-shot transfer. Whole or partial initialisation followed by the same full LoRA training."""
import sys,json,hashlib,csv,time,os
from pathlib import Path
P=Path(__file__).resolve().parent
O=P.parents[1];D=O/'o4_direct'
sys.path[:0]=[str(O/'yelp_amazon'),str(O/'ag128')]
import experiment as ex
from experiment import mx, T5, Tokenizer, outputs, chunks, WORK, digest, write, np
d=json.loads((D/'design.json').read_text())
assert digest(WORK/'o4-direct.json')==d['cache']
datasets=json.loads((WORK/'o4-direct.json').read_text())
seeds=[7,27,47]
def log(t,s):
    key=f'{s}-{t}';reuse=d['reuse'].get(key)
    p=O/reuse['log'] if reuse else D/'logs'/f'{key}.json'
    return json.loads(p.read_text())
def student(t,s):
    key=f'{s}-{t}';reuse=d['reuse'].get(key)
    p=O/reuse['path'] if reuse else D/'weights'/f'{key}.npz'
    assert digest(p)==log(t,s)['sha256']
    x=mx.load(str(p));return x['A'],x['B']
def save(p,a):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,list(a[0]));w.writeheader();w.writerows(a)
def group(k):
    if k.startswith('encoder'):return 'enc'
    return 'cross' if 'EncDecAttention' in k else 'self'
def combine(m,source,target,groups):
    g=mx.array([group(k) in groups for k in m.names])[:,None,None]
    return tuple(mx.where(g,u,v) for u,v in zip(source,target))
def init(m,s,arm):
    a,b=T5.init(m,s)
    src='mnli' if arm=='otherA' else 'yelp'
    assert ex.sha_array(a)==log(src,s)['init']==log('sst2',s)['init']
    A,B=student(src,s)
    if arm=='all':return A,B
    if arm in ['enc','self','cross']:return combine(m,(A,B),(a,b),[arm])
    if arm=='randomA':
        # Random signed permutation of input coordinates per projection, identical spectrum.
        rng=np.random.default_rng(9821+s);X=np.array(A)
        A=mx.array(np.stack([v[:,rng.permutation(1024)]*rng.choice([-1.,1.],1024) for v in X]).astype('f'))
        np.testing.assert_allclose(X@X.transpose(0,2,1),np.array(A@A.swapaxes(1,2)),atol=2e-5)
    if arm in ['randomA','otherA','A']:return A,b
    if arm=='ind':return a,b
    raise ValueError(arm)
def score(m,p,t,tok):
    rows=datasets[t];labels={r['gold']:r['y'] for r in rows[:128]}
    out=[]
    for ix in chunks(rows,range(128,len(rows)),batch=24):
        out.extend(outputs(m,p,rows,ix,labels,tok))
    return sorted(out,key=lambda x:x['index'])
if __name__=='__main__':
    ex.HERE=P
    for name in ['logs','weights','predictions']:(P/name).mkdir(exist_ok=True)
    start=time.time()
    m=T5();tok=Tokenizer.from_file(str(WORK/'t5/tokenizer.json'))
    assert m.names==json.loads((D/'weights/modules.json').read_text())
    tag=digest(Path(__file__))
    for arm in sys.argv[1:] or ['A','randomA','all','otherA','enc','cross','self']:
        for s in seeds:
            m.init=lambda seed:init(m,seed,arm)
            rec=ex.train(m,datasets['sst2'],None,s,arm,dict(weights=[0.]*128),tag)
            assert [r['idx'] for r in rec['steps']]==[r['idx'] for r in log('sst2',s)['steps']]
            u=mx.load(str(P/'weights'/f'{s}-{arm}.npz'))
            out=score(m,(u['A'],u['B']),'sst2',tok)
            save(P/'predictions'/f'{s}-{arm}.csv',out)
            print('END',arm,s,round(time.time()-start,1),sum(r['em'] for r in out),flush=True)
            mx.clear_cache()
