from report import *
from replay import calibrated
import sklearn,scipy,platform
def check():
    audits=[]
    for sd in seeds:
        _,tr,extra=layout(sd,7)
        audits.append(dict(seed=sd,train=len(tr),extra=len(extra),shared_rows=len(set(tr)&set(extra)),shared_dialogues=len(set(group[tr])&set(group[extra])),duplicate_train=len(tr)-len(set(group[tr]))))
    write('overlap',audits)
    comparisons=0;fits=0
    summary=fetch('summary')
    for b in ['t5','mini']:
        f=features_v3(b)
        with np.load(outdir/f'{b}_sequence.npz') as z:ref=dict(z)
        for sd,order,alpha,ids,P in arrays(b):
            for v in ['fixed','online','local','window']:
                for k in [8,16,24]:
                    assert np.array_equal(P[f'{k}_{v}'],ref[f'{sd}_{order}_{alpha}_{k}_{v}'])
                    comparisons+=1
            if order!=7:continue
            _,tr,ext=layout(sd,order)
            for view in ('a','c'):
                x=f[view]
                for k,(loo,h,e,G) in enumerate(ridge_steps(x,tr,ext,alpha),1):
                    if k not in [9,24]:continue
                    t=tr[:k*46];Y=np.repeat(np.eye(k),46,axis=0)
                    repeated=next((i for i,r in enumerate(t) if (group[t]==group[r]).sum()>1),0)
                    for grouped,i in [(False,2),(False,len(t)-1),(True,repeated)]:
                        keep=group[t]!=group[t[i]] if grouped else np.arange(len(t))!=i
                        clf=Ridge(alpha=alpha,fit_intercept=False,solver='cholesky').fit(x[t[keep]],Y[keep])
                        np.testing.assert_allclose(clf.predict(x[t[i:i+1]])[0],(G if grouped else loo)[i],atol=1e-8)
                        fits+=1
                    clf=Ridge(alpha=alpha,fit_intercept=False,solver='cholesky').fit(x[t],Y)
                    np.testing.assert_allclose(clf.predict(x[ext[:len(t)]]),e,atol=1e-8)
                    np.testing.assert_allclose(clf.predict(x[te]),h,atol=1e-8)
        for old in read(str(outdir/f'{b}_final')):
            if old['method']=='rate':continue
            new=next(q for q in summary if q['model']==b and q['method']==old['method'] and q['alpha']==old['alpha'])
            for v in ['acc','first','seen','old8','old24','held8','displaced','lost']:
                assert abs(float(new[v])-float(old[v]))<1e-7
    for a in summary:
        for lhs,rhs,delta in [('held8','old24','displaced'),('prev_held','prev','incident_loss')]:
            assert abs(float(a[lhs])-float(a[rhs])-float(a[delta]))<1e-7
    rng=np.random.default_rng(2026)
    for n in range(3,103):
        d=np.round(rng.normal(size=n),2)
        y=rng.integers(0,3,size=n);right=y==1;enter=y==2
        val,bias=offset(d,right,enter)
        expected=max((enter&(d<w)).sum()-(right&(d<w)).sum() for w in [*d,d.max()+1])
        assert val==expected==((enter&(d<bias)).sum()-(right&(d<bias)).sum())
    payload=dict(reference_vectors=comparisons,independent_support_refits=fits,bias_cases=100,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
     sources={f.name:digest(f.read_bytes()) for f in (W/'sgd_t5_short.npz',W/'sgd_mini_short.npz',W/'sgd_rows.json')})
    (O/'validation.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(payload)
if __name__=='__main__':check()
