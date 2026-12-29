"""Tiny BERT controlled two-stage teacher-selection study. No benchmark test or dev.
Execution: python pilot.py /path/to/data.pt. All exhaustive evaluations are audit-only.
"""
import argparse
from pathlib import Path
import csv, math
import numpy as np
import torch
from torch.nn import functional as F
from query import make_query, virtual_loss, score

HERE=Path(__file__).resolve().parent
SHAPES=((512,128),(128,512))
SEEDS=[7,19,42,73,101]
RANK=4
LR=.025
STEPS=16
torch.set_num_threads(1)


def init(seed):
    gen=torch.Generator().manual_seed(seed)
    return tuple(p.requires_grad_() for m,n in SHAPES for p in
                 (torch.zeros(m,RANK),torch.randn(RANK,n,generator=gen)/math.sqrt(n)))


def adapter(p):
    return [(p[i].detach(),p[i+1].detach(),1.) for i in range(0,len(p),2)]


def forwarders(weights,head):
    layer='bert.encoder.layer.1.'
    def norm(h,name):
        return F.layer_norm(h,(128,),weights[name+'.weight'],weights[name+'.bias'],1.e-12)
    def linear(h,name):
        return F.linear(h,weights[name+'.weight'],weights[name+'.bias'])
    def logits(p,x,dense=False):
        def shift(k,z):
            if dense:
                return F.linear(z,p[k])
            return F.linear(F.linear(z,p[2*k+1]),p[2*k])
        h=F.gelu(linear(x,layer+'intermediate.dense')+shift(0,x))
        out=norm(x+linear(h,layer+'output.dense')+shift(1,h),layer+'output.LayerNorm')
        z=norm(F.gelu(linear(out,'cls.predictions.transform.dense')),
               'cls.predictions.transform.LayerNorm')
        return F.linear(z,*head)
    return logits,lambda d,x:logits(d,x,True)


def split(data,seed):
    h,y,*head=data
    rng=np.random.default_rng(seed)
    # Balanced, mutually disjoint source / new-fit (32+32) / new-audit.
    ids=np.stack([rng.permutation(np.flatnonzero(y.numpy()==i))[:544] for i in [0,1]])
    def subset(l,r):
        a=torch.tensor(rng.permutation(ids[:,l:r].reshape(-1)))
        return h[a],y[a]
    return head,subset(0,256),subset(256,272),subset(272,288),subset(288,544)


def join(a,b):
    return tuple(torch.cat([u,v]) for u,v in zip(a,b))


def train_source(fn,fit,seed):
    p=init(seed)
    opt=torch.optim.Adam(p,lr=.003)
    x,y=fit
    rng=torch.Generator().manual_seed(seed+100)
    for _ in range(6):
        for subset in torch.randperm(len(x),generator=rng).split(32):
            opt.zero_grad()
            F.cross_entropy(fn(p,x[subset]),y[subset]).backward()
            opt.step()
    return tuple(q.detach() for q in p)


def select(fn,teacher,params,a,b,donors):
    query=make_query(fn,teacher,params,SHAPES,a,b,LR)
    scores={name:score(query,adapter(p)) for name,p in donors.items()}
    selected=max({**scores,'ce':0.},key=lambda k:scores.get(k,0.))
    return selected,scores


def extra_baselines(fn,teacher,a,b,donors,centroids):
    x,y=join(a,b)
    zero=tuple(x.new_zeros(shape,requires_grad=True) for shape in SHAPES)
    g=torch.autograd.grad(-F.cross_entropy(teacher(zero,x),y),zero)
    plain={s:score(g,adapter(p)) for s,p in donors.items()}
    sim={s:float(F.cosine_similarity(centroids[s],x.mean(0),dim=0)) for s in donors}
    return plain,sim


def compare_finite_differences(w,head,p,a,b,donors):
    # Check the signed derivative by evaluating the actual virtual loss at +/- eps.
    f,t=forwarders({k:v.double() for k,v in w.items()},[v.double() for v in head])
    p=tuple(q.detach().double().requires_grad_() for q in p)
    a,b=(tuple([part[0].double(),part[1]]) for part in [a,b])
    q=make_query(f,t,p,SHAPES,a,b,LR)
    errors=[]
    for d in donors.values():
        mats=[(u.double(),v.double(),scale) for u,v,scale in adapter(d)]
        s=score(q,mats)
        eps=1e-4
        def real(alpha):
            delta=[alpha*scale*(u@v) for u,v,scale in mats]
            return float(virtual_loss(f,t,p,delta,a,b,LR,differentiable=False).detach())
        fd=(real(-eps)-real(eps))/(2*eps)
        assert np.isclose(s,fd,rtol=1.e-5,atol=1.e-9),(s,fd)
        errors.append(abs(s-fd))
    return max(errors)


def targets(fn,par,fit):
    with torch.no_grad():
        return fn(par,fit[0]).softmax(-1)


def class_shuffle(probs,y,seed):
    rng=torch.Generator().manual_seed(seed+137)
    perm=probs.clone()
    for c in [0,1]:
        ids=torch.where(y==c)[0]
        perm[ids]=probs[ids[torch.randperm(len(ids),generator=rng)]]
    return perm


def adapt(fn,params,a,b,probs):
    p=tuple(t.detach().clone().requires_grad_() for t in params)
    full=join(a,b)
    for i in range(STEPS):
        x,y=a if i==0 else full
        z=fn(p,x)
        loss=F.cross_entropy(z,y)
        if probs is not None:
            loss=loss+F.cross_entropy(z,probs[:len(y)])
        grads=torch.autograd.grad(loss,p)
        p=tuple((v-LR*g).detach().requires_grad_() for v,g in zip(p,grads))
        if i==0:
            first=tuple(w.detach() for w in p)
    return first,tuple(w.detach() for w in p)


@torch.no_grad()
def metrics(fn,p,b,audit):
    x,y=audit
    z=fn(p[1],x)
    return dict(probe_loss=float(F.cross_entropy(fn(p[0],b[0]),b[1])),
                first_loss=float(F.cross_entropy(fn(p[0],x),y)),
                final_loss=float(F.cross_entropy(z,y)),
                accuracy=100.*float(z.argmax(1).eq(y).float().mean()))


def record(seed,target,policy,src,metric):
    return dict(seed=seed,target=target,method=policy,donor=src,**metric)


def episode(w,split_data,bank,centroids,target,seed,check):
    head,_,a,b,audit=split_data
    fn,teacher=forwarders(w,head)
    params=init(seed+40)
    donors={s:p for s,p in bank.items() if s!=target}
    chosen,scores=select(fn,teacher,params,a,b,donors)
    full=join(a,b)
    # The budgeted path ends here: query all weights, execute only the winner.
    selected_probs=targets(fn,donors[chosen],full) if chosen!='ce' else None
    selected_params=adapt(fn,params,a,b,selected_probs)
    selected_metrics=metrics(fn,selected_params,b,audit)
    rows=[record(seed,target,'query',chosen,selected_metrics)]
    # Everything below is evaluation code. The selector cannot see these results.
    err=compare_finite_differences(w,head,params,a,b,donors) if check else 0.
    plain,sim=extra_baselines(fn,teacher,a,b,donors,centroids)
    outcomes={}
    teacher_prob={}
    for src,p in [('ce',None),('base',params)]+list(donors.items()):
        teacher_prob[src]=targets(fn,p,full) if p is not None else None
        outcomes[src]=metrics(fn,adapt(fn,params,a,b,teacher_prob[src]),b,audit)
    assert selected_metrics==outcomes[chosen]
    assert abs(outcomes['base']['probe_loss']-outcomes['ce']['probe_loss'])<2.e-6
    for method,src in [('ce','ce'),('base','base'),('centroid',max(sim,key=sim.get)),
                       ('direct_gradient',max(plain,key=plain.get)),
                       ('oracle_final',min(donors,key=lambda k:outcomes[k]['final_loss']))]:
        rows.append(record(seed,target,method,src,outcomes[src]))
    rand={k:float(np.mean([outcomes[src][k] for src in donors])) for k in selected_metrics}
    rows.append(record(seed,target,'uniform_expected','all',rand))
    shuffled=class_shuffle(selected_probs,full[1],seed) if chosen!='ce' else None
    rows.append(record(seed,target,'shuffle_selected',chosen,
                       metrics(fn,adapt(fn,params,a,b,shuffled),b,audit)))
    detail=[]
    for src in donors:
        extra={k:outcomes['base'][k]-outcomes[src][k] for k in ('probe_loss','first_loss','final_loss')}
        gold=teacher_prob[src].argmax(1).eq(full[1]).float().mean().item()
        detail.append(dict(seed=seed,target=target,source=src,score=scores[src],
                      direct=plain[src],centroid=sim[src],teacher_acc=gold,
                      gain_probe=extra['probe_loss'],gain_first=extra['first_loss'],
                      gain_final=extra['final_loss'],accuracy=outcomes[src]['accuracy']))
    return rows,detail,err


def save(name,rows):
    with (HERE/name).open('w',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('cache')
    parser.add_argument('--quick',action='store_true')
    args=parser.parse_args()
    w,table=torch.load(args.cache,map_location='cpu',weights_only=True)
    rows,detail=[],[]
    errors=[]
    for seed in (SEEDS[:1] if args.quick else SEEDS):
        data={name:split(block,seed) for name,block in table.items()}
        bank={name:train_source(forwarders(w,t[0])[0],t[1],seed) for name,t in data.items()}
        centers={name:t[1][0].mean(0) for name,t in data.items()}
        for target,t in data.items():
            r,d,e=episode(w,t,bank,centers,target,seed,check=(seed==SEEDS[0]))
            rows.extend(r)
            detail.extend(d)
            errors.append(e)
            if args.quick:
                print(target,r[0]['donor'],[(m['method'],round(m['final_loss'],4),round(m['accuracy'],1)) for m in r],flush=True)
        print('seed',seed,'finished',flush=True)
    print('max abs error',max(errors))
    if not args.quick:
        save('outcomes.csv',rows)
        save('rankings.csv',detail)


if __name__=='__main__':
    main()
