"""Preserve teacher mass on the correct class. Intervene only on other classes.
The online candidate selector reads no donor outputs. Exhaustive evaluation
is performed only in the separate audit below. Data from prepare.py --multiclass.
"""
import argparse
from pilot import (torch,F,np,save,init,forwarders,train_source,join,targets,
                   adapt,metrics,select,extra_baselines)
from scipy.stats import spearmanr

SEEDS=[13,31,53,71,103]
TARGETS=['agnews','yahoo','amazon','yelp']


def partition(data,seed):
    h,y,*head=data
    rng=np.random.default_rng(seed)
    ids=np.stack([rng.permutation(np.flatnonzero(y.numpy()==i))[:272] for i in range(len(head[1]))])
    def subset(l,r):
        ix=torch.tensor(rng.permutation(ids[:,l:r].reshape(-1)))
        return h[ix],y[ix]
    return head,subset(0,128),subset(128,136),subset(136,144),subset(144,272)


def modified(prob,y,mode):
    n,k=prob.shape
    assert k>=3
    mask=~F.one_hot(y,k).bool()
    wrong=prob[mask].reshape(n,k-1)
    q=prob.clone()
    if mode=='uniform':
        changed=wrong.mean(1,keepdim=True).expand_as(wrong)
    else:
        assert 1<=mode<k-1
        changed=wrong.roll(mode,dims=1)
    q[mask]=changed.reshape(-1)
    assert torch.equal(q[~mask],prob[~mask])
    assert torch.allclose(q.sum(1),torch.ones(n))
    if mode!='uniform':
        assert torch.equal(q.sort(1).values,prob.sort(1).values)
    return q


def class_gold(prob,y):
    # Preserve class-mean teacher confidence but remove all per-example info.
    result=torch.empty_like(prob)
    for k in range(prob.shape[1]):
        idx=(y==k)
        mass=prob[idx,k].mean()
        result[idx,:]=(1.-mass)/(prob.shape[1]-1)
        result[idx,k]=mass
    return result


def one_task(w,t,bank,centroids,task,seed):
    head,_,a,b,audit=t
    f,teacher=forwarders(w,head)
    p=init(seed+40)
    donors={s:v for s,v in bank.items() if s!=task}
    chosen,scores=select(f,teacher,p,a,b,donors)
    part=join(a,b)
    def assess(soft):
        return metrics(f,adapt(f,p,a,b,soft),b,audit)
    # Budget path. Use at most one old adapter on current examples.
    soft=targets(f,donors[chosen],part) if chosen!='ce' else None
    own=assess(soft)
    # Begin diagnostics. No data below feeds the selection.
    oldgrad,sim=extra_baselines(f,teacher,a,b,donors,centroids)
    results={'ce':assess(None),'base':assess(targets(f,p,part))}
    scores_audit=[]
    nulls={}
    for s,v in donors.items():
        prob=targets(f,v,part)
        results[s]=assess(prob)
        res=results[s]
        uniform=assess(modified(prob,part[1],'uniform'))
        variants=[assess(modified(prob,part[1],j)) for j in range(1,prob.size(1)-1)]
        rotated={k:float(np.mean([a[k] for a in variants])) for k in res}
        nulls[s]=(uniform,rotated)
        scores_audit.append(dict(seed=seed,target=task,source=s,chosen=int(chosen==s),
                      score=scores[s],direct=oldgrad[s],centroid=sim[s],
                      donor_fit_accuracy=float((prob.argmax(1)==part[1]).float().mean())*100,
                      gain_first=results['base']['first_loss']-res['first_loss'],
                      gain_final=results['base']['final_loss']-res['final_loss'],
                      final_loss=res['final_loss'],acc=res['accuracy'],uniform_loss=uniform['final_loss'],
                      uniform_acc=uniform['accuracy'],rotated_loss=rotated['final_loss'],
                      rotated_acc=rotated['accuracy']))
    assert results[chosen]==own
    uniform,rotated=nulls[chosen] if chosen!='ce' else (own,own)
    policies={'query':chosen,'ce':'ce','base':'base','centroid':max(sim,key=sim.get),
              'direct_gradient':max(oldgrad,key=oldgrad.get),
              'oracle_final':min(donors,key=lambda j:results[j]['final_loss'])}
    rows=[dict(seed=seed,target=task,method=m,donor=s,**results[s]) for m,s in policies.items()]
    rows.extend([dict(seed=seed,target=task,method='uniform_wrong',donor=chosen,**uniform),
                 dict(seed=seed,target=task,method='rotate_wrong',donor=chosen,**rotated)])
    if soft is not None:
        equal=torch.full_like(soft,1./soft.size(1))
        by_label=torch.cat([class_gold(v,z[1]) for v,z in zip(soft.split(len(a[1])),[a,b])])
        rows.append(dict(seed=seed,target=task,method='class_gold',donor=chosen,**assess(by_label)))
        rows.append(dict(seed=seed,target=task,method='flat',donor='none',**assess(equal)))
    expected={k:float(np.mean([results[j][k] for j in donors])) for k in own}
    rows.append(dict(seed=seed,target=task,method='uniform_expected',donor='all',**expected))
    return rows,scores_audit


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('cache')
    args=parser.parse_args()
    w,table=torch.load(args.cache,map_location='cpu',weights_only=True)
    rows,details=[],[]
    for seed in SEEDS:
        data={name:partition(block,seed) for name,block in table.items()}
        bank={name:train_source(forwarders(w,t[0])[0],t[1],seed) for name,t in data.items()}
        centroids={name:t[1][0].mean(0) for name,t in data.items()}
        for name in TARGETS:
            r,d=one_task(w,data[name],bank,centroids,name,seed)
            rows+=r
            details+=d
        print(seed,flush=True)
    save('multiclass.csv',rows)
    save('multiclass_rankings.csv',details)
    print('Skipped',sum(t['method']=='query' and t['donor']=='ce' for t in rows))
    for metric in ['gain_first','gain_final']:
        for k in ['score','centroid','direct']:
            rr=[details[i:i+5] for i in range(0,len(details),5)]
            print(metric,k,round(float(np.mean([spearmanr([t[k] for t in s],[t[metric] for t in s]).statistic for s in rr])),4))
    for m in dict.fromkeys(r['method'] for r in rows):
        group=[r for r in rows if r['method']==m]
        print(m,*(round(float(np.mean([r[k] for r in group])),5) for k in ['first_loss','final_loss','accuracy']))
    for task in TARGETS:
        group=[r for r in rows if r['target']==task]
        print(task,[r['donor'] for r in group if r['method']=='query'])
        for m in ['query','ce','centroid','direct_gradient','uniform_wrong','rotate_wrong','class_gold','flat','oracle_final']:
            print(m,*(round(float(np.mean([r[k] for r in group if r['method']==m])),4) for k in ['final_loss','accuracy']))


if __name__=='__main__':
    main()
