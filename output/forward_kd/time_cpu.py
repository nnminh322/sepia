"""CPU microbenchmark on cached inputs of the trainable suffix only.
Beyond seven, weights are replicas for timing. No statistical claim.
"""
import argparse
from statistics import median
from time import perf_counter_ns
from pilot import (torch, F, np, init, forwarders, split, train_source,
                   targets, select, save, LR)


def run(cache):
    w,table=torch.load(cache,map_location='cpu',weights_only=True)
    data={s:split(t,7) for s,t in table.items()}
    head,_,a,b,_=data['sst2']
    f,teacher=forwarders(w,head)
    donors=[train_source(forwarders(w,t[0])[0],t[1],7) for s,t in data.items() if s!='sst2']
    p=init(47)
    results=[]
    for n in [7,32,128]:
        bank={str(i):tuple(v.clone() for v in donors[i%len(donors)]) for i in range(n)}
        def query_then_one():
            winner,_=select(f,teacher,p,a,b,bank)
            if winner=='ce':
                raise AssertionError('Timing needs one actual teacher call')
            return targets(f,bank[winner],a)

        @torch.no_grad()
        def forward_all():
            return [targets(f,d,a) for d in bank.values()]

        def lookahead_all():
            pred=f(p,a[0])
            labels=F.cross_entropy(pred,a[1])
            values=[]
            for d in bank.values():
                t=targets(f,d,a)
                g=torch.autograd.grad(labels+F.cross_entropy(pred,t),p,retain_graph=True)
                with torch.no_grad():
                    fast=tuple(x-LR*dx for x,dx in zip(p,g))
                    values.append(float(F.cross_entropy(f(fast,b[0]),b[1])))
            return values

        for method,fn in [('query_then_one',query_then_one),('forward_all',forward_all),('lookahead_all',lookahead_all)]:
            for _ in range(3):
                fn()
            measurements=[]
            for _ in range(15):
                start=perf_counter_ns()
                fn()
                measurements.append((perf_counter_ns()-start)/1e6)
            print(n,method,round(median(measurements),3))
            results.append(dict(teachers=n,method=method,median_ms=median(measurements)))
    save('timing.csv',results)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cache')
    run(parser.parse_args().cache)
