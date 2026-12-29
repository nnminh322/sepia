"""Independent checks from saved outputs, plus gradient checks in original feature coordinates."""
from shared import *
from scipy.special import softmax
from collections import defaultdict
def check(partial=False):
    d=load(OUT/'design.json')
    worst=0.
    n=0
    for t in v.ORDER:
        labels=order_labels(t)
        y=np.array([labels.index(r['gold']) for r in v.D['tasks'][t]['rows'][:128]])
        for src in dict.fromkeys(views(d,t).values()):
            file=keypath(t,src)
            path=OUT/'heads'/file.name
            if partial and not path.exists():continue
            with np.load(file) as f,np.load(path) as w:
                for variant in ('residual','linear','scores'):
                    z=f['z'][:128].astype(float)
                    raw=z if variant=='scores' else f['h'][:128].astype(float)
                    offset=np.zeros_like(z) if variant=='linear' else z
                    center=raw.mean(axis=0)
                    scale=np.sqrt(np.linalg.norm(raw-center)**2/128) or 1.
                    x=np.column_stack(((raw-center)/scale,np.ones(128)))
                    for j,coef in enumerate(w[variant+'_weights']):
                        n+=1
                        lam=d['grid'][int(w[variant+'_choice'][j])]
                        if not lam:
                            assert not np.count_nonzero(coef)
                            continue
                        std=np.vstack((coef[:-1]*scale,coef[-1]+center@coef[:-1]))
                        logits=raw@coef[:-1]+coef[-1]
                        np.testing.assert_allclose(x@std,logits,rtol=1e-9,atol=1e-9)
                        dp=softmax(logits+offset,axis=1)
                        dp[np.arange(128),y]-=1
                        err=abs(x.T@dp/128+lam*std).max()
                        assert err<4e-6,(t,src,variant,err)
                        worst=max(worst,err)
    print('Full-space head checks',n,'max abs gradient',worst)
    if partial:return
    assert n==468
    raw={}
    for f in sorted((OUT/'detail').glob('*.csv')):
        t,src=f.stem.split('__')
        obs=v.csvrows(f)
        assert len(obs)==3*v.D['tasks'][t]['n_test']
        for r in obs:
            k=(t,src,r['seed'])
            vls=np.array([v.norm(r[fld])==v.norm(r['gold']) for fld in ('greedy_old','forced_old','residual','forced_new','greedy_new','scores','linear')],int)
            raw.setdefault(k,[]).append(vls)
    assert len(raw)==156
    checks=0
    for row in v.csvrows(OUT/'by_seed.csv'):
        q=raw[row['task'],row['source'],row['seed']]
        expect=np.mean(q,axis=0)*100
        np.testing.assert_allclose(expect,[float(row[k]) for k in ('L1','L2','L3','L4','L4_greedy','scores','linear')],atol=1e-10)
        checks+=1
    assert checks==171
    for row in v.csvrows(OUT/'macro.csv'):
        view=row['selector']
        cases=[q for q in v.csvrows(OUT/'by_task.csv') if q['selector']==view and q['task']!='mnli']
        assert len(cases)==14
        for k in ('L1','L2','L3','L4','L4_greedy','scores','linear','base_head'):
            assert abs(float(row[k])-np.mean([float(q[k]) for q in cases]))<1e-9
        closed=100*(float(row['L3'])-float(row['L2']))/(float(row['L4'])-float(row['L2']))
        assert abs(closed-float(row['closed_pct']))<1e-8
    r={q['target']:q for q in v.csvrows(OLD/'summary.csv') if q['metric']=='forced' and q['target']!='mnli'}
    for q in v.csvrows(OUT/'by_task.csv'):
        if q['selector']=='old7':
            ref=r[q['task']]
            assert q['source']==ref['chosen']
            np.testing.assert_allclose([float(q['L2']),float(q['L4'])],[float(ref['chosen_em']),float(ref['student'])])
    print('Verified saved predictions and',checks,'paired seed records against all four summaries')
if __name__=='__main__':check('--partial' in sys.argv)
