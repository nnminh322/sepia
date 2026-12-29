"""Diagnostic for *example-specific* distillation relative to an equally
class-calibrated teacher. Two shared pullbacks, no per-donor forward in scoring.
Runs on the follow-up seeds. The teacher bank is evaluated separately for audit.
"""
from pilot import (torch,F,SHAPES,LR,save,init,forwarders,split,train_source,adapter,
                   score,targets,join,adapt,metrics,np,argparse)
from online import MORE_SEEDS
from scipy.stats import spearmanr


def within_class(probs,y):
    same=(y[:,None]==y[None,:]).to(probs)
    return (same/same.sum(1,keepdim=True))@probs


def effect(fn,teacher,p,delta,a,b,graph=True):
    x,y=a
    xb,yb=b
    z=fn(p,x)
    t=teacher(delta,x).softmax(-1)
    def after(soft):
        g=torch.autograd.grad(F.cross_entropy(z,y)+F.cross_entropy(z,soft),
                              p,create_graph=graph,retain_graph=True)
        updated=tuple(v-LR*d for v,d in zip(p,g))
        return F.cross_entropy(fn(updated,xb),yb)
    return after(within_class(t,y))-after(t)


def query(fn,teacher,p,a,b):
    delta=tuple(p[0].new_zeros(s,requires_grad=True) for s in SHAPES)
    value=effect(fn,teacher,p,delta,a,b)
    return torch.autograd.grad(value,delta)


def verify(w,head,p,a,b,donors):
    f,t=forwarders({k:v.double() for k,v in w.items()},[v.double() for v in head])
    p=tuple(q.detach().double().requires_grad_() for q in p)
    a,b=(tuple([part[0].double(),part[1]]) for part in [a,b])
    h=query(f,t,p,a,b)
    errs=[]
    for src,d in donors.items():
        matrices=[(u.double(),v.double(),s) for u,v,s in adapter(d)]
        def real(alpha):
            return float(effect(f,t,p,[alpha*s*(u@v) for u,v,s in matrices],a,b,False).detach())
        eps=1e-4
        fd=(real(eps)-real(-eps))/(2*eps)
        expected=score(h,matrices)
        assert np.isclose(fd,expected,rtol=1.e-5,atol=1.e-9)
        errs.append(abs(fd-expected))
    return max(errs)


def episode(w,t,target,bank,seed):
    head,_,a,b,audit=t
    fn,teacher=forwarders(w,head)
    p=init(seed+40)
    donors={k:v for k,v in bank.items() if k!=target}
    h=query(fn,teacher,p,a,b)
    scores={s:score(h,adapter(d)) for s,d in donors.items()}
    chosen=max(scores,key=scores.get)  # force a winner in this ranking diagnostic
    fit=join(a,b)
    # Full audit below is separate from selection and does not change the choice.
    error=verify(w,head,p,a,b,donors) if seed==MORE_SEEDS[0] else 0.
    ce=metrics(fn,adapt(fn,p,a,b,None),b,audit)
    results={}
    for src,d in [('base',p)]+list(donors.items()):
        soft=targets(fn,d,fit)
        # Keep fit half and probe half separate, never put probe labels in a step on fit.
        control=torch.cat([within_class(probs,data[1]) for probs,data in
                           zip(soft.split(len(a[1])),[a,b])])
        real=metrics(fn,adapt(fn,p,a,b,soft),b,audit)
        average=metrics(fn,adapt(fn,p,a,b,control),b,audit)
        results[src]=(real,average)
    rows=[]
    for src in donors:
        real,avg=results[src]
        base,avg0=results['base']
        def diff(key):
            return (avg[key]-real[key])-(avg0[key]-base[key])
        rows.append(dict(seed=seed,target=target,source=src,chosen=int(chosen==src),
                    score=scores[src],probe=diff('probe_loss'),first=diff('first_loss'),
                    final=diff('final_loss'),kd_loss=real['final_loss'],mean_loss=avg['final_loss'],
                    ce_loss=ce['final_loss'],kd_acc=real['accuracy'],mean_acc=avg['accuracy'],
                    ce_acc=ce['accuracy'],base_gap=avg0['final_loss']-base['final_loss']))
    return rows,error


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('cache')
    args=parser.parse_args()
    w,table=torch.load(args.cache,map_location='cpu',weights_only=True)
    rows,errors=[],[]
    for seed in MORE_SEEDS:
        data={name:split(block,seed) for name,block in table.items()}
        bank={name:train_source(forwarders(w,t[0])[0],t[1],seed) for name,t in data.items()}
        for target,block in data.items():
            r,e=episode(w,block,target,bank,seed)
            rows+=r
            errors.append(e)
    save('conditional.csv',rows)
    print('Max derivative error',max(errors))
    for metric in ('probe','first','final'):
        corr=[]
        for i in range(0,len(rows),7):
            g=rows[i:i+7]
            corr.append(spearmanr([r['score'] for r in g],[r[metric] for r in g]).statistic)
        print(metric,round(float(np.mean(corr)),4))
    selected=[r for r in rows if r['chosen']]
    print('Winners:',len(selected))
    for k in ['kd_loss','mean_loss','ce_loss','kd_acc','mean_acc','ce_acc','base_gap','final']:
        print(k,round(float(np.mean([r[k] for r in selected])),6))


if __name__=='__main__':
    main()
