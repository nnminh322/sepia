"""Follow-up policy experiment. One common query, at most one old expert per
update. Two 32-example halves alternate as fit and probe. Neither is the audit.
"""
import argparse
import time
from collections import Counter
from pilot import (torch, F, SHAPES, LR, STEPS, save, init, forwarders, split,
                   train_source, adapter, score, targets, class_shuffle, np)

MORE_SEEDS=[11,29,47,67,97]


def step(params,grads):
    return tuple((v-LR*g).detach().requires_grad_() for v,g in zip(params,grads))


@torch.no_grad()
def evaluate(fn,p,part):
    x,y=part
    z=fn(p,x)
    return float(F.cross_entropy(z,y)),float(z.argmax(1).eq(y).float().mean())*100


def proposal(fn,teacher,p,fit,probe,bank):
    x,y=fit
    xb,yb=probe
    z=fn(p,x)
    ce=F.cross_entropy(z,y)
    g=torch.autograd.grad(ce,p,retain_graph=True)
    cold=step(p,g)
    ce_loss=evaluate(fn,cold,probe)[0]
    zero=tuple(x.new_zeros(shape,requires_grad=True) for shape in SHAPES)
    soft=teacher(zero,x).softmax(-1)
    kd=F.cross_entropy(z,soft)
    grad_kd=torch.autograd.grad(kd,p,create_graph=True)
    ref=tuple(v-LR*(a+b) for v,a,b in zip(p,g,grad_kd))
    ref_loss=F.cross_entropy(fn(ref,xb),yb)
    q=torch.autograd.grad(-ref_loss,zero,retain_graph=True)
    offset=ce_loss-float(ref_loss.detach())
    scores={s:offset+score(q,adapter(d)) for s,d in bank.items()}
    best=max(scores,key=scores.get)
    return z,g,cold,ce_loss,best,scores[best],offset


def run_policy(policy,fn,teacher,seed,target,a,b,bank,centers,schedule=None):
    p=init(seed+40)
    initial=p
    trace=[]
    states=[]
    probed=0
    start=time.perf_counter()
    for i in range(STEPS):
        fit,probe=(a,b) if i%2==0 else (b,a)
        x,y=fit
        pred=offset=None
        if policy in ('online','confirm') or (policy=='static' and i==0):
            z,g,cold,ce_loss,best,pred,offset=proposal(fn,teacher,p,fit,probe,bank)
            chosen=best if pred>0. else 'ce'
        else:
            z=fn(p,x)
            g=torch.autograd.grad(F.cross_entropy(z,y),p,retain_graph=True)
            cold=step(p,g)
            chosen='ce'
            if policy=='static':
                chosen=trace[0]['used']
            elif policy=='base':
                chosen='base'
            elif policy=='shuffle':
                chosen=schedule[i]
            elif policy=='centroid_confirm':
                chosen=max(bank,key=lambda k:float(F.cosine_similarity(centers[k],x.mean(0),dim=0)))
            elif policy=='gradient_confirm':
                zero=tuple(x.new_zeros(shape,requires_grad=True) for shape in SHAPES)
                raw=torch.autograd.grad(-F.cross_entropy(teacher(zero,x),y),zero)
                chosen=max(bank,key=lambda k:score(raw,adapter(bank[k])))
            ce_loss=evaluate(fn,cold,probe)[0] if policy.endswith('confirm') else None
        accepted=chosen
        actual=None
        if chosen=='ce':
            p=cold
        else:
            if chosen=='base':
                soft=targets(fn,initial,fit)
            else:
                probed+=1
                soft=targets(fn,bank[chosen],fit)
            if policy=='shuffle':
                soft=class_shuffle(soft,y,seed+i)
            kd_g=torch.autograd.grad(F.cross_entropy(z,soft),p)
            taught=step(p,[v+t for v,t in zip(g,kd_g)])
            if policy.endswith('confirm'):
                actual=ce_loss-evaluate(fn,taught,probe)[0]
                if actual<=0.:
                    accepted='ce'
            p=cold if accepted=='ce' else taught
        states.append(tuple(v.detach() for v in p))
        trace.append(dict(seed=seed,target=target,method=policy,step=i+1,asked=chosen,
                          used=accepted,estimated_gain=pred,verified_gain=actual,offset=offset))
    elapsed=time.perf_counter()-start
    assert probed<=STEPS
    return states,trace,elapsed


def episode(w,data,bank,centers,target,seed):
    head,_,a,b,audit=data
    fn,teacher=forwarders(w,head)
    donors={k:v for k,v in bank.items() if k!=target}
    rows,traces=[],[]
    schedule=None
    for method in ['ce','base','static','online','confirm','gradient_confirm','centroid_confirm','shuffle']:
        states,trace,elapsed=run_policy(method,fn,teacher,seed,target,a,b,donors,centers,schedule)
        if method=='confirm':
            schedule=[r['used'] for r in trace]
        traces.extend(trace)
        # No audit input enters the policy.
        results=[evaluate(fn,p,audit) for p in states]
        rows.append(dict(seed=seed,target=target,method=method,
                n_asked=sum(t['asked'] not in ['ce','base'] for t in trace),
                n_used=sum(t['used'] not in ['ce','base'] for t in trace),
                first=results[0][0],mean_loss=float(np.mean([v[0] for v in results])),
                final_loss=results[-1][0],accuracy=results[-1][1],seconds=elapsed))
    return rows,traces


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('cache')
    args=parser.parse_args()
    w,table=torch.load(args.cache,map_location='cpu',weights_only=True)
    rows,traces=[],[]
    for seed in MORE_SEEDS:
        data={name:split(block,seed) for name,block in table.items()}
        bank={name:train_source(forwarders(w,t[0])[0],t[1],seed) for name,t in data.items()}
        centers={name:t[1][0].mean(0) for name,t in data.items()}
        for target,block in data.items():
            r,t=episode(w,block,bank,centers,target,seed)
            rows+=r
            traces+=t
        print(seed,flush=True)
    save('online.csv',rows)
    save('trace.csv',traces)
    keys=['n_asked','n_used','first','mean_loss','final_loss','accuracy','seconds']
    print('method',*keys)
    for m in dict.fromkeys(r['method'] for r in rows):
        group=[r for r in rows if r['method']==m]
        print(m,*(round(float(np.mean([r[k] for r in group])),5) for k in keys))
    for m in ['online','confirm','gradient_confirm','centroid_confirm']:
        print(m,Counter(r['used'] if r['used']=='ce' else 'KD' for r in traces if r['method']==m))
if __name__=='__main__':
    main()
