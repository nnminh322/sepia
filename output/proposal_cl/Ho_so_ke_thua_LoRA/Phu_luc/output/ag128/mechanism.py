"""Teacher mass and post-hoc Amazon diagnostic. Only NumPy and saved CSVs needed."""
from summary import *
def masses():
    out=[]
    for task in TASKS:
        meta=obj(task+'_kd.json')
        sample=obj(task+'.json')['rows'][:128]
        assign=meta['assignments']
        for m in 'DEFG':
            w=np.array([z['coef'][m] for z in assign])
            effective=float(w.sum()**2/(w@w))
            for teacher in meta['cal']:
                partner=np.array([r[m]==teacher for r in assign])
                weight_pct=float(w[partner].sum()/w.sum()*100)
                out.append(dict(task=task,arm=m,teacher=teacher,n=int(partner.sum()),weight_pct=r(weight_pct),
                                effective_examples_all_teachers=r(effective)))
    dump('teacher_mass.csv',out)

def placebo():
    a=obj('amazon.json')['rows'][:128]
    v=obj('amazon_placebo.json')
    assert len(v)==128 and sorted(v)==list(range(128))
    assert all(bool(a[i]['F'])==(i!=j) and (a[i]['F'],a[i]['y'])==(a[j]['F'],a[j]['y']) for i,j in enumerate(v))
    step=lambda m:[s['idx'] for s in obj('amazon-7-'+m+'.json')['steps']]
    assert step('F')==step('H')
    pop={k:arrays('amazon',k,7) for k in AB+['C0','H']}
    dump('amazon_detail.csv',[aggregate('amazon',m,arr) for m,arr in pop.items()])
    rng=np.random.default_rng(73954)
    for _ in [0,1]:idx=rng.integers(192,size=(10000,192),dtype=np.int32)
    inter=[contrast('amazon',m,n,pop[m],pop[n],idx) for m,n in [('F','H'),('H','B'),('H','C0'),('F','G'),('F','B')]]
    dump('amazon_placebo_contrasts.csv',inter)
    print(inter[0])
def classes():
    out=[]
    for t in TASKS:
        for m in AB+['C0']+(['H'] if t=='amazon' else []):
            data=read(f'{t}-7-{m}.csv')
            for label in sorted({r['gold'] for r in data}):
                subset=[r for r in data if r['gold']==label]
                out.append(dict(task=t,arm=m,label=label,gold_count=len(subset),pred_count=sum(r['pred']==label.lower() for r in data),
                                correct=sum(int(r['em']) for r in subset)))
    dump('classes.csv',out)
if __name__=='__main__':
    masses()
    placebo()
    classes()
