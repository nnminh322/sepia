"""Independent reaggregation from rounded CSV cells and logs, not model retraining."""
import csv,re,ast
from pathlib import Path
from collections import defaultdict
import numpy as np
H=Path(__file__).resolve().parent
F=H.parent/'proposal_cl'/'claude review'/'turn2'
def tables(pattern):
    out=[]
    for p in sorted((F/'so_lieu').glob(pattern)):
        with p.open(newline='') as f:out+=list(csv.DictReader(f))
    return out
def arm(r):
    return r['attention']+r['doichung']
def key(r):
    return tuple(int(r[c]) for c in ('k','tap','seed'))
text=(F/'ket_qua_2x2.txt').read_text()
control=ast.literal_eval(next(l for l in text.splitlines() if l.startswith('32 token dau {')).split('dau ')[1])
main=tables('2x2*.csv')
assert len(main)==156
by={(key(r),arm(r)):r for r in main}
K=sorted(set(key(r) for r in main))
assert len(K)==39 and len(by)==156
print('Main results, 39 settings per cell')
for col in ['cos_mt','cos_vl','cos_mtvl','cos_mt_cuoi','cos_mtvl_cuoi','maha_mt','maha_vl','maha_mtvl','maha_mt_cuoi','maha_mtvl_cuoi']:
    a,b,c,d=np.array([[float(by[k,cell][col]) for k in K] for cell in ['00','01','10','11']])
    print(col, 'ABCD',*[round(np.mean(v),3) for v in (a,b,c,d)],'D-B',round((d-b).mean(),3),'32',control[col],'D>32',sum(d>control[col]),'D=32',sum(d==control[col]))
    if col=='cos_mt':
        means=np.array([(d-b)[[k[:2]==v for k in K]].mean() for v in sorted(set(k[:2] for k in K))])
        rng=np.random.default_rng(0)
        print('13 groups, bootstrap as source, descriptive only',np.quantile([rng.choice(means,len(means)).mean() for _ in range(5000)],[.025,.975]))
        for k0 in (2,3,5,7):
            print(k0,'D',d[[k[0]==k0 for k in K]].mean())
seen=defaultdict(list)
for seed,a,b,x,y in re.findall(r'seed (\d+) attention (\d) doi chung (\d) .*?mau thuan ([.\d]+) .*?viet lai ([.\d]+)',text):
    seen[a+b].append([float(x),float(y)])
print('Same family; n and means for conflict and rewritten conflict')
for k,v in sorted(seen.items()):print(k,len(v),np.mean(v,0))
for cell in ['10','11']:
    arr=np.full((10,4),np.nan)
    for r in main+tables('them_seed*.csv'):
        k,j,s=key(r)
        if arm(r)==cell and k in (3,5) and j in (0,1):
            m=j+2*(k==5)
            assert np.isnan(arr[s,m]);arr[s,m]=float(r['cos_mt'])
    assert np.isfinite(arr).all()
    mean=arr.mean()
    a=arr.mean(1).var()/arr.var()
    b=arr.mean(0).var()/arr.var()
    c=arr.reshape(10,2,2).mean((0,2)).var()/arr.var()
    print(cell,mean,'min/max',arr.min(),arr.max(),'seed, k, set within k, residual',100*np.array([a,c,b-c,1-b-a]))
