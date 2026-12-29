from pilot import *
labels,y,tr,te=sets('sgd',data,7)
gold=y[te];r=np.arange(len(te))
seen=np.array([int(a['seen']) for a in read(str(outdir/'audit'))],bool)
g=seen[te]
masks={'all':np.ones(len(gold),bool),'first':~g,'seen':g}
groups=np.unique([data[i]['group'] for i in te],return_inverse=True)[1]
prior=np.array([labels.index(data[i]['prior']) if data[i]['prior'] in labels else -1 for i in te])
def ci(delta,mask):
    count=np.bincount(groups,weights=mask.astype(float));total=np.bincount(groups,weights=mask*delta)
    rng=np.random.default_rng(2026)
    ix=rng.integers(0,len(count),(5000,len(count)),dtype=np.int32)
    return np.percentile(100*total[ix].sum(1)/count[ix].sum(1),[2.5,97.5])
def run():
    effect=[];decisions=[];stream=[]
    for b in ['mini','t5']:
        report=read('sgd_'+b+'_pred');suf='6' if b=='mini' else '24'
        with np.load(outdir/f'{b}_control.npz') as d:
            pred={v:np.stack([d[f'{sd}_{v}'] for sd in seeds]) for v in [n[2:] for n in d if n.startswith('7_')]}
        for v in ('maha_query'+suf,'ridge_query'+suf,'maha_only'+suf,'maha_full'+suf):
            pred[v]=np.array([int(t[v]) for t in report]).reshape(5,-1)
        assert np.array_equal(pred['q_intercept'],pred['ridge_query'+suf])
        for v,value in pred.items():
            for name,mask in masks.items():
                ok=value==gold;local=pred['q']==gold
                delta=(ok.astype(float)-local).mean(0)
                lo,hi=ci(delta,mask) if v in ('qp','qsu','ab') else ('','')
                def pct(a):return 100*a[:,mask].mean()
                effect.append(dict(model=b,view=v,subset=name,n=mask.sum(),acc=pct(ok),gain=pct(ok&~local),loss=pct(~ok&local),
                    delta=100*delta[mask].mean(),lo=lo,hi=hi,prior=pct(value==prior),macro=np.mean([pct2 for j in np.unique(gold[mask]) for pct2 in [100*ok[:,mask&(gold==j)].mean()]])))
        with np.load(outdir/f'{b}_stream.npz') as z:
            cache=dict(z)
        for v in ['qp','qsu']:
            for method in ['local','joint','avg','stack','pair','oracle']:
                M=[]
                for sd in seeds:
                    for order in seeds:
                        old=np.isin(gold,np.random.default_rng(order).permutation(len(labels))[:8])
                        early=cache[f'{sd}_{order}_{v}_8_{method}']==gold
                        now=cache[f'{sd}_{order}_{v}_24_{method}']==gold
                        joint=cache[f'{sd}_{order}_{v}_24_joint']==gold
                        M.append([early[old].mean(),now[old].mean(),now[~old].mean(),now.mean(),(now&~joint).mean(),(~now&joint).mean()])
                stream.append(dict(model=b,view=v,method=method,**dict(zip(['base8','old24','next16','all','gain_over_joint','loss_over_joint'],100*np.mean(M,0)))))
    save(str(outdir/'effects'),effect);save(str(outdir/'policies'),stream)
    for b in ('mini','t5'):
        for v in dict.fromkeys(a['view'] for a in effect if a['model']==b):
            print(b,v,*[round(a['acc'],2) for a in effect if a['view']==v and a['model']==b])
    for a in stream:print(a['model'],a['view'],a['method'],*[round(t,2) for t in list(a.values())[3:]])
if __name__=='__main__':run()
