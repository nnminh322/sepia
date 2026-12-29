"""Verify the chronological audit, then join predictions by task, seed and held-out example."""
import json
import numpy as np
from stream import (ROOT,ORDER,SEEDS,MODES,PREV,OLD,N,VARIANTS,GRID,arrays,lock,load,write,save,
                    digest,signature,source,folds_for,v)
from shared import order_labels,refrows
from evaluate_heads import unpack,resample,interval

PRE = load(PREV/'design.json')
K = ('residual','linear','scores','fixed')
FIELDS = [*K,'lora'] + [k if m=='residual' else k+'_'+m for k in ('base','history','pool') for m in K]
METRICS = [('residual','pool'),('residual','lora'),('residual','base'),('residual','fixed'),
           ('linear','residual'),('linear','pool_linear'),('linear','lora'),('linear','base_linear'),
           ('scores','residual'),('history','residual'),('pool','history'),('history_linear','linear'),
           ('pool_linear','history_linear'),('lora','base'),('fixed','base_fixed'),('pool','base')]
R = 20000

def audit_state(seed,tag,checks):
    home=ROOT/f'seed{seed}'
    done=load(home/'done.json')
    assert done['seed']==seed and done['design']==tag
    for f,key in [('state.json','states'),('matrix.csv','matrix')]:
        assert done[key]==digest(home/f)
    assert done['bundle']==digest(ROOT/'models'/f'{seed}.npz')
    model=arrays(ROOT/'models'/f'{seed}.npz')
    init=arrays(source(seed))
    fingerprint=signature(init)
    assert signature({k:model[k] for k in 'AB'})==fingerprint
    assert list(model['order'])==ORDER and int(model['seed'])==seed and model['design'].item()==tag
    states=load(home/'state.json')
    matrix=v.csvrows(home/'matrix.csv')
    assert len(states)==len(ORDER) and len(matrix)==len(ORDER)*(len(ORDER)+1)//2
    checkpoints={}; observed={}; fits=[]; trajectory=[]
    nparam=sum(z.size for z in init.values())
    assert nparam==2359296
    for i,t in enumerate(ORDER,1):
        st=states[i-1]
        f=home/f'{t}.npz'
        checkpoints[t]=digest(f)
        assert st['files']==checkpoints and st['task']==t and st['stage']==i and st['adapter']==fingerprint
        head=arrays(f)
        assert head['design'].item()==tag and int(head['seed'])==seed and head['task'].item()==t
        assert head['adapter'].item()==fingerprint and int(head['stage'])==i
        labels=order_labels(t)
        rows=v.D['tasks'][t]['rows']
        code={r['gold']:r['y'] for r in rows[:N]}
        assert head['code'].item()==model[t+'_code'].item()==json.dumps(code)
        y=np.array([labels.index(r['gold']) for r in rows])
        if i>1:
            np.testing.assert_array_equal(head['folds'],folds_for(y[:N],seed))
            np.testing.assert_array_equal(head['residual'],model[t+'_W'])
            nparam+=head['residual'].size
            for m in VARIANTS:
                param=head[m]
                loss=head[m+'_loss']
                j=int(head[m+'_choice'])
                err=float(head[m+'_grad'])
                assert param.shape==((len(labels) if m=='scores' else 1024)+1,len(labels))
                assert np.isfinite(param).all() and np.isfinite(loss).all() and len(loss)==len(GRID)
                assert j==loss.argmin() and err<2e-6 and (j or not param.any())
                fits.append(dict(seed=seed,task=t,variant=m,nparam=param.size,penalty=GRID[j] or 'off',
                                 grad_max=err,cv_nll=loss[j],cv_off=loss[0]))
        else:
            assert not set(K).intersection(head) and t+'_W' not in model
            # MNLI has its own constrained label scorer and no fitted head.
        if i>1:
            with np.load(ROOT/'models'/f'{seed}-linear.npz',allow_pickle=False) as extra:
                np.testing.assert_array_equal(extra[t],head['linear'])
        assert nparam==st['params']
        chk=checks[seed,t]
        first=arrays(home/f'{t}.arrival.npz')
        last=arrays(home/f'{t}.final.npz')
        assert chk['arrival']==digest(home/f'{t}.arrival.npz') and chk['final']==digest(home/f'{t}.final.npz')
        assert first['design'].item()==tag and int(first['stage'])==i and done['bundle']==last['bundle'].item()
        assert first['features'].item()==last['features'].item()==chk['features']
        assert int(chk['changed'])==0 and int(chk['n'])==len(y)-N
        np.testing.assert_array_equal(last['y'],y[N:])
        for k in (*K,'y'):
            np.testing.assert_array_equal(first[k],last[k])
            assert last[k].min()>=0 and last[k].max()<len(labels)
        observed[t]={k:last[k] for k in (*K,'y')}
        now=[r for r in matrix if int(r['stage'])==i]
        assert [r['task'] for r in now]==ORDER[:i]
        for r in now:
            p=observed[r['task']]
            assert int(r['seed'])==seed and r['last']==t and int(r['n'])==len(p['y'])
            for k in MODES:
                assert int(r[k])==np.sum(p[k]==p['y'])
        trajectory.append(dict(seed=seed,stage=i,last=t,params=nparam,
                 **{k:np.mean([int(r[k])/int(r['n']) for r in now])*100 for k in K}))
    assert nparam==2417721
    stats=[]
    for m in K:
        bwt=[];forget=[]
        for t in ORDER[:-1]:
            vals=np.array([100*int(r[m])/int(r['n']) for r in matrix if r['task']==t])
            bwt.append(vals[-1]-vals[0])
            forget.append(vals[:-1].max()-vals[-1])
        stats.append(dict(seed=seed,variant=m,final=trajectory[-1][m],
                          mean_over_stages=np.mean([r[m] for r in trajectory]),BWT=np.mean(bwt),
                          forgetting=np.mean(forget),changed=sum(int(checks[seed,t]['changed']) for t in ORDER)))
    return observed,trajectory,stats,fits,matrix

def reference(t,seed,archived,history,trial):
    labels=order_labels(t)
    rows=v.D['tasks'][t]['rows'][N:]
    new=refrows(PRE,t,'new'+str(seed))
    assert v.check_student(t,seed)==new[0]['sha256']
    assert all(q['group']==r['group'] and q['gold']==r['gold'] and int(q['index'])==r['index'] for q,r in zip(new,rows))
    p={m:trial[m] for m in K}
    p['lora']=np.array([labels.index(r['forced']) for r in new])
    if t==ORDER[0]:
        for m in K:
            np.testing.assert_array_equal(p[m],p['lora'])
        for name in FIELDS:
            p[name]=p['lora']
        return p
    chosen=PRE['sources'][t]['old7']
    assert ORDER.index(chosen)<ORDER.index(t)
    for key,source_name in [('pool',chosen),('base','base'),('history','mnli')]:
        if key!='history':
            old=archived[t,source_name][seed]
            assert len(old)==len(rows)
            for q,r,student in zip(old,rows,new):
                assert q['group']==r['group'] and int(q['index'])==r['index'] and q['gold']==r['gold']
                assert q['forced_new']==student['forced'] and q['seed']==seed
        for m in K:
            keyname=key if m=='residual' else key+'_'+m
            if key=='history':
                p[keyname]=history[f'{m}_{seed}']
                if chosen=='mnli':
                    np.testing.assert_array_equal(p[keyname],p['pool' if m=='residual' else 'pool_'+m])
            else:
                field='forced_old' if m=='fixed' else m
                p[keyname]=np.array([labels.index(r[field]) for r in old])
    return p

def summaries(x):
    vals=100*x.mean(axis=(0,1))
    return dict(zip(FIELDS,vals))

def bootstrapped(all_x):
    rng=np.random.default_rng(20261223)
    seeds=rng.multinomial(3,[1/3]*3,size=R)/3
    sims={}; points={}; out=[]
    for t in ORDER:
        sims[t]=resample(all_x[t],rng,seeds)
        points[t]=summaries(all_x[t])
    groups={'binary':[t for t in ORDER[1:] if len(order_labels(t))==2],
            'multiclass':[t for t in ORDER[1:] if len(order_labels(t))>2]}
    save(ROOT/'exploratory.csv',[dict(group=g,tasks=' '.join(ts),n_tasks=len(ts),
         **{k:np.mean([points[t][k] for t in ts]) for k in FIELDS}) for g,ts in groups.items()])
    strata={'all':ORDER,'after_mnli':ORDER[1:],**groups}
    for scope in ORDER[1:]+list(strata):
        tasks=strata.get(scope,[scope])
        b=np.mean([sims[t] for t in tasks],axis=0)
        for a,c in METRICS:
            delta=np.array([points[t][a]-points[t][c] for t in tasks])
            lo,hi=interval(b[:,FIELDS.index(a)]-b[:,FIELDS.index(c)])
            out.append(dict(scope=scope,method=a,reference=c,delta=delta.mean(),lo=lo,hi=hi,
                            wins=int((delta>1e-8).sum()),ties=int((abs(delta)<=1e-8).sum()),losses=int((delta<-1e-8).sum())))
    save(ROOT/'contrasts.csv',out)
    return points

def main():
    tag=lock()
    assert PRE['primary']==v.TAG and PRE['seeds']==SEEDS and GRID==PRE['grid']
    assert load(ROOT/'reload.json')==dict(design=tag,code=digest(ROOT/'recheck.py'),
           inference=digest(ROOT/'inference.py'),rows=digest(ROOT/'reload.csv'))
    checks={(int(r['seed']),r['task']):r for r in v.csvrows(ROOT/'reload.csv')}
    assert len(checks)==45
    hmeta=load(ROOT/'historical/audit.json')
    assert hmeta['design']==tag and hmeta['historical']==v.source_sha('mnli')
    assert hmeta['code']==digest(ROOT/'historical.py') and hmeta['protocol']==digest(ROOT/'sensitivity.md')
    trial={}; stats=[]; fits=[]; trajectory=[]; matrix=[]
    for seed in SEEDS:
        trial[seed],tr,st,fs,mat=audit_state(seed,tag,checks)
        trajectory+=tr
        stats+=st
        fits+=fs
        matrix+=mat
    assert len(fits)==126
    save(ROOT/'stages.csv',trajectory)
    save(ROOT/'retention.csv',stats)
    save(ROOT/'fits.csv',fits)
    save(ROOT/'matrix.csv',matrix)
    archived={}; detail=[]; tasks={}; by_seed=[]
    for t in ORDER:
        history=None
        if t!=ORDER[0]:
            path=ROOT/'historical'/f'{t}.npz'
            assert digest(path)==hmeta['results'][t]
            history=arrays(path)
            assert list(history['labels'])==order_labels(t) and history['design'].item()==tag
            for src in ('base',PRE['sources'][t]['old7']):
                _,hist,_=unpack(t,src)
                archived[t,src]={s:[r for r in hist if r['seed']==s] for s in SEEDS}
        labels=order_labels(t)
        all_seeds=[]
        for seed in SEEDS:
            q=trial[seed][t]
            pred=reference(t,seed,archived,history,q)
            c=np.column_stack([pred[m]==q['y'] for m in FIELDS]).astype(float)
            all_seeds.append(c)
            for j,r in enumerate(v.D['tasks'][t]['rows'][N:]):
                detail.append(dict(seed=seed,task=t,index=r['index'],group=r['group'],gold=r['gold'],
                           **{m:labels[pred[m][j]] for m in FIELDS}))
            by_seed.append(dict(seed=seed,task=t,n=len(c),**dict(zip(FIELDS,c.mean(axis=0)*100))))
        tasks[t]=np.stack(all_seeds)
    assert len(detail)==7629
    save(ROOT/'predictions.csv',detail)
    save(ROOT/'by_seed.csv',by_seed)
    points=bootstrapped(tasks)
    save(ROOT/'by_task.csv',[dict(task=t,n=tasks[t].shape[1],pool_source=PRE['sources'][t].get('old7',''),
        **points[t],**{'vs_'+k:points[t]['residual']-points[t][k] for k in ('lora','pool','base','history','fixed')}) for t in ORDER])
    macro=[]
    for scope,which in [('after_mnli',ORDER[1:]),('all',ORDER)]:
        for s in ['mean',*SEEDS]:
            vals=np.stack([tasks[t].mean(axis=1) for t in which]).mean(axis=0)*100
            result=vals.mean(axis=0) if s=='mean' else vals[SEEDS.index(s)]
            macro.append(dict(scope=scope,seed=s,**dict(zip(FIELDS,result))))
    save(ROOT/'macro.csv',macro)
    prior=next(r for r in v.csvrows(PREV/'macro.csv') if r['selector']=='old7')
    for now,prev in [('lora','L4'),('pool','L3'),('base','base_head'),('pool_linear','linear'),('pool_fixed','L2')]:
        np.testing.assert_allclose(macro[0][now],float(prior[prev]),atol=1e-10,rtol=0)
    for row in stats:
        avg=next(r for r in macro if r['scope']=='all' and r['seed']==row['seed'])
        assert abs(avg[row['variant']]-row['final'])<1e-9 and row['BWT']==row['forgetting']==row['changed']==0
    print('Audit OK',len(stats),'retention rows',len(fits),'fits',len(detail),'held-out predictions per method')
    for r in macro:
        print(r['scope'],r['seed'],*[f'{k}={r[k]:.3f}' for k in ('residual','linear','fixed','base','history','pool','lora')])
    for t,p in points.items():
        print(t,*[f'{p[k]:.2f}' for k in ('residual','linear','fixed','base','history','pool','lora')])
if __name__=='__main__':
    main()
