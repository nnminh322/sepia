"""Paired early vs final learning and mass/decision decomposition of first token probabilities."""
from report import *
def group_rows(vals,keys):
    return {k:[v for v in vals if tuple(v[j] for j in keys)==k] for k in sorted({tuple(v[j] for j in keys) for v in vals})}
def ablation():
    z=read(P/'interventions.csv')
    stats=[]
    for (src,mask,seed),rows in group_rows(z,['source','mask','seed']).items():
        assert len(rows)==192
        gap=np.array([float(r['gap']) for r in rows]);pos=np.array([r['positive']=='1' for r in rows])
        rel=np.where(pos,gap,-gap);mxlog=np.array([float(r['vocab']) for r in rows])
        cost=-mxlog-np.logaddexp(gap/2,-gap/2)
        decision=np.logaddexp(0,-rel)
        assert cost.min()>-1e-4
        np.testing.assert_allclose(cost+decision,-mxlog-rel/2,atol=1e-6)
        a=gap[pos,None]-gap[None,~pos]
        stats.append(dict(source=src,mask=mask,seed=seed,valid=100*mean(rows,'legal'),auc=100*((a>0).mean()+.5*(a==0).mean()),within=100*(rel>0).mean(),tie=100*(rel==0).mean(),valid_cost=cost.mean(),decision_cost=decision.mean()))
    save(P/'token_cost.csv',stats)
    table=[]
    for (src,mask),rows in group_rows(stats,['source','mask']).items():
        table.append(dict(source=src,mask=mask,**{k:mean(rows,k) for k in ['auc','within','tie','valid','valid_cost','decision_cost']}))
    save(P/'token_summary.csv',table)
    print('First token',[(r['source'],r['mask'],round(r['auc'],2)) for r in table])
def curve():
    early=read(P/'early.csv')+read(P/'early_blocks.csv')
    for r in read(P/'per_seed.csv'):
        if r['arm'] in ['ind','all','enc','cross','self']:early.append(dict(**r,step='32',EM=r['oracle']))
    table=[];vals={}
    assert len(read(P/'routes.csv'))==192*5 and all(r['pred']=='sst2' for r in read(P/'routes.csv'))
    for (arm,step),rows in group_rows(early,['arm','step']).items():
        if len(rows)!=3:continue
        v={}
        for r in rows:
            s=int(r['seed'])
            path=P/'predictions'/f'early-{step}-{arm}-{s}.csv'
            if step=='32' and arm!='other':
                path=D/'predictions'/f'sst2__new{s}.csv' if arm=='ind' else P/'predictions'/f'{s}-{arm}.csv'
            a=read(path)
            assert list(map(lambda x:int(x['index']),a))==sorted(q['index'] for q in datasets['sst2'][128:])
            v[s]=np.array([[int(q[k]) for k in ['em','forced_em','invalid']] for q in a])
            np.testing.assert_allclose(100*v[s].mean(0),[float(r[k]) for k in ['EM','forced','invalid']])
        vals[arm,step]=np.stack([v[s] for s in seeds])
        table.append(dict(arm=arm,step=int(step),**{k:mean(rows,k) for k in ['EM','forced','invalid','nll']},**{f'EM{s}':100*v[s][:,0].mean() for s in seeds}))
    save(P/'curve.csv',table)
    pairs=[]
    for (arm,step),v in vals.items():
        for base in ['ind','other']:
            if arm==base or (base,step) not in vals:continue
            diff=(v-vals[base,step])*100
            for j,k in enumerate(['EM','forced','invalid']):
                ds=diff[:,:,j]
                b=np.random.default_rng(2026).choice(ds.mean(0),(10000,192)).mean(1)
                pairs.append(dict(arm=arm,step=step,ref=base,metric=k,gain=ds.mean(),lo=np.percentile(b,2.5),hi=np.percentile(b,97.5),wins=int((ds.mean(1)>0).sum())))
    save(P/'curve_contrasts.csv',pairs)
if __name__=='__main__':ablation();curve()
