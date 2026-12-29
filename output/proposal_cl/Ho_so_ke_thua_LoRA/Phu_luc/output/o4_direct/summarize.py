"""Report all direct old-to-target results. Oracle and calibration selectors remain separate."""
from collections import Counter
from verify import *

def relation(s,t):
    a,b=[set(norm(y) for y in D['tasks'][u]['labels']) for u in (s,t)]
    return 'same' if a==b else 'partial' if (a&b) else 'disjoint'
def mean(a):return float(np.mean(a))
def pct(a):return 100*mean(a)
def vec(rows,k):return np.array([float(r[k]) for r in rows])
def score(rows):
    return dict(n=len(rows),em=pct(vec(rows,'em')),forced=pct(vec(rows,'forced_em')),nll=mean(vec(rows,'nll')),
                invalid=pct(vec(rows,'invalid')),unfinished=pct(vec(rows,'unfinished')),
                n_valid=int(len(rows)-sum(int(r['invalid']) for r in rows)))
def paired(old,new):
    diff=old-new.mean(axis=0)
    return dict(delta=pct(diff),beats_seeds=int((old.sum()>new.sum(axis=1)).sum()),
                ties_seeds=int((old.sum()==new.sum(axis=1)).sum()),
                correct_extra=int(((old==1)&(new==0)).sum()),correct_lost=int(((old==0)&(new==1)).sum()))

def ci(x,rng):
    """Cases are paired, seeds are held fixed. Resample a target only within its test set."""
    n=len(x)
    means=np.concatenate([x[rng.integers(0,n,size=(500,n))].mean(axis=1) for _ in range(40)])
    lo,hi=np.quantile(100*means,[.025,.975])
    return float(lo),float(hi)
def robust(a):return 'win' if a>1e-8 else ('loss' if a< -1e-8 else 'tie')
def analyze(tasks):
    matrix=[]; results=[]; scores=[]; selected=[]
    for j,t in enumerate(ORDER):
        if t not in tasks:continue
        cal,pred,pick=tasks[t]
        prefix=ORDER[:j]
        for s,p in pred.items():
            kind='old' if s in prefix else ('student' if s in STUDENTS else 'base')
            scores.append(dict(target=t,source=s,role=kind,**score(p)))
        n=len(pred['base'])
        tr=D['tasks'][t]['rows'][:128]
        majority=Counter(r['gold'] for r in tr).most_common(1)[0][0]
        maj=np.array([float(r['gold']==majority) for r in pred['base']])
        labs=[relation(s,t) for s in prefix]
        group=next((x for x in ('same','partial','disjoint') if x in labs),'first')
        choices={}
        for metric,k in [('greedy','em'),('forced','forced_em')]:
            students=np.stack([vec(pred[s],k) for s in STUDENTS])
            row=dict(target=t,stage=j+1,metric=metric,group=group,n_test=n,majority_label=majority,majority=pct(maj),
                base=pct(vec(pred['base'],k)),student=pct(students),sd_student=float(np.std(100*students.mean(axis=1),ddof=1)),
                **{s:pct(v) for s,v in zip(STUDENTS,students)})
            if not prefix:
                results.append(row)
                continue
            cg={s:vec(cal[s],k) for s in prefix}
            tg={s:vec(pred[s],k) for s in prefix}
            best=max(a.sum() for a in tg.values())
            tied=[s for s in prefix if tg[s].sum()==best]
            chosen=min(prefix,key=lambda s:(-cg[s].sum(),sum(float(r['nll']) for r in cal[s]),prefix.index(s)))
            if metric=='greedy':assert chosen==pick
            choices[metric]=chosen
            x=tg[chosen]; dif=paired(x,students)
            lo,hi=ci(x-students.mean(axis=0),np.random.default_rng(407000+j))
            row.update(chosen=chosen,chosen_relation=relation(chosen,t),cal_em=pct(cg[chosen]),
                       cal_ties=sum(a.sum()==cg[chosen].sum() for a in cg.values()),chosen_em=pct(x),
                       chosen_invalid=score(pred[chosen])['invalid'],result=robust(dif['delta']),**dif,
                       lo95=lo,hi95=hi,beats_majority=int(x.sum()>maj.sum()),
                       beats_base=int(x.sum()>vec(pred['base'],k).sum()),vs_majority=pct(x-maj),
                       oracle_sources='|'.join(tied),oracle_em=100*best/n,oracle_delta=100*best/n-row['student'],
                       oracle_ties=len(tied),oracle_match=int(chosen in tied),
                       greedy_choice=pick,greedy_choice_score=pct(tg[pick]),uniform_old=mean([pct(v) for v in tg.values()]),
                       winning_sources=sum(v.sum()*len(STUDENTS)>students.sum() for v in tg.values()))
            results.append(row)
            for i,r in enumerate(pred[chosen]):
                selected.append(dict(target=t,metric=metric,index=r['index'],gold=r['gold'],chosen=chosen,
                            chosen_correct=int(x[i]),student_correct=int(students[:,i].sum()),
                            paired_delta=float(x[i]-students[:,i].mean()),majority_correct=int(maj[i])))
        for s in prefix:
            row=dict(stage=j+1,target=t,source=s,source_stage=ORDER.index(s)+1,relation=relation(s,t),
                     **score(pred[s]),cal_em=score(cal[s])['em'],cal_nll=score(cal[s])['nll'],cal_forced=score(cal[s])['forced'],
                     chosen=int(s==pick),chosen_forced=int(s==choices['forced']))
            for pre,k in [('', 'em'),('forced_', 'forced_em')]:
                y=vec(pred[s],k)
                new=np.stack([vec(pred[u],k) for u in STUDENTS])
                row.update({pre+f:v for f,v in paired(y,new).items()})
                row[pre+'student']=pct(new)
                row[pre+'best_on_test']=int(y.sum()==max(vec(pred[u],k).sum() for u in prefix))
                row[pre+'vs_majority']=pct(y-maj)
            matrix.append(row)
    return results,matrix,scores,selected

def groups(results):
    out=[]
    for mode in ['greedy','forced']:
        for name in ('all','same','partial','disjoint','no_exact','semantic_pairs','other'):
            r=[x for x in results if x['metric']==mode and x['stage']>1]
            if name in ('semantic_pairs','other'):
                r=[x for x in r if (x['target'] in ('cb','amazon','sst2'))==(name=='semantic_pairs')]
            elif name=='no_exact':r=[x for x in r if x['group']!='same']
            elif name!='all':r=[x for x in r if x['group']==name]
            if not r:continue
            out.append(dict(metric=mode,group=name,n=len(r),tasks='|'.join(x['target'] for x in r),
                **{a:mean([x[a] for x in r]) for a in ['student','chosen_em','delta','oracle_em','oracle_delta','majority','base','uniform_old']},
                wins=sum(x['result']=='win' for x in r),ties=sum(x['result']=='tie' for x in r),losses=sum(x['result']=='loss' for x in r),
                vs_all_seeds=sum(x['beats_seeds']==3 for x in r),
                beats_student_and_majority=sum(x['result']=='win' and x['beats_majority'] for x in r),
                beats_student_majority_base=sum(x['result']=='win' and x['beats_majority'] and x['beats_base'] for x in r),
                ci_low_positive=sum(x['lo95']>1e-8 for x in r),oracle_wins=sum(x['oracle_delta']>1e-8 for x in r)))
    return out
def main():
    partial='--partial' in sys.argv
    r,m,s,p=analyze(audit(partial))
    for x in r:
        if x['metric']=='greedy' and x['stage']>1:
            print(x['target'],x['chosen'],*[round(x[k],2) for k in ['chosen_em','student','delta','lo95','hi95','majority']],x['oracle_sources'],round(x['oracle_em'],2))
    if partial:return
    assert len(m)==105 and len(s)==165 and len(r)==30
    save('summary.csv',sorted(r,key=lambda x:x['stage']==1))
    save('matrix.csv',m)
    save('scores.csv',s)
    save('paired.csv',p)
    save('groups.csv',groups(r))
if __name__=='__main__':main()
