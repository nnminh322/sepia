"""Matched-student test: output-identical at start, same trainable size,
different frozen LoRA A matrices. For each pair swap their selected teachers.
The task, labels, split, donor bank and base weights are identical.
"""
from pilot import (torch, np, F, init, adapter, score, make_query, SHAPES, LR,
                   forwarders, split, train_source, join, targets, adapt, metrics,
                   argparse, save)
from collections import Counter

SEEDS=[5,23,41,59,83]


def student_view(base_fn,seed):
    p=init(seed)
    fixed=[v.detach() for v in p[1::2]]
    def fn(params,x):
        return base_fn(tuple(val for pair in zip(params,fixed) for val in pair),x)
    return fn,p[::2]


def run(w,t,bank,target,seed):
    head,_,a,b,audit=t
    f,teacher=forwarders(w,head)
    donors={s:d for s,d in bank.items() if s!=target}
    students=[student_view(f,seed+k) for k in (40,1040)]
    fit=join(a,b)
    outputs=[fn(p,fit[0]) for fn,p in students]
    assert torch.equal(*outputs)
    picks=[]
    for fn,p in students:
        query=make_query(fn,teacher,p,SHAPES,a,b,LR)
        scores={s:score(query,adapter(d)) for s,d in donors.items()}
        picks.append(max(scores,key=scores.get))  # force a choice for the swap test
    # Only after recording the pair of choices, evaluate selected and swapped.
    probs={k:targets(f,donors[k],fit) for k in set(picks)}
    rows=[]
    for i,(fn,p) in enumerate(students):
        own,other=picks[i],picks[1-i]
        for policy,src in [('own',own),('swap',other),('ce',None)]:
            result=adapt(fn,p,a,b,probs.get(src))
            rows.append(dict(seed=seed,target=target,student=i,method=policy,
                             teacher=src or 'ce',different=int(own!=other),**metrics(fn,result,b,audit)))
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('cache')
    args=parser.parse_args()
    w,table=torch.load(args.cache,map_location='cpu',weights_only=True)
    rows=[]
    for seed in SEEDS:
        data={name:split(block,seed) for name,block in table.items()}
        bank={name:train_source(forwarders(w,t[0])[0],t[1],seed) for name,t in data.items()}
        for target,t in data.items():
            rows+=run(w,t,bank,target,seed)
    save('crossover.csv',rows)
    for label,g in [('all',rows),('different',[r for r in rows if r['different']])]:
        print(label,len(g)//6,'pairs')
        for metric in ['probe_loss','first_loss','final_loss','accuracy']:
            avg={k:np.array([r[metric] for r in g if r['method']==k]).reshape(-1,2).mean(1)
                 for k in ['own','swap','ce']}
            gap=avg['swap']-avg['own']
            if metric=='accuracy':
                gap=-gap
            print(metric,*(round(float(z.mean()),6) for z in avg.values()),
                  'advantage',round(float(gap.mean()),6),'W/T/L',
                  int((gap>0).sum()),int((gap==0).sum()),int((gap<0).sum()))


if __name__=='__main__':
    main()
