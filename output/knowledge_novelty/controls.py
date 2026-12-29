"""Are two directions of five-star scores learned from the source better than
the same number of directions given by the known order of the labels?
Repeat with either zero prior or the same old predictor as the ridge centre.
When the prior falls outside an output span, its projection is automatic.
"""
from probe import (np, SEEDS, SIZES, RANK, basis, fit_history, read_task,
                   split, sample, centered, save)
import csv
from probe import HERE, solve


def control(source,target,seed):
    old, placebo = fit_history(source,seed)
    z=np.arange(5,dtype=float)-2
    ordinal=np.linalg.qr(np.column_stack([z,z*z-2]))[0]
    bases={'learned':basis(old)[1], 'shuffled':basis(placebo)[1], 'ordinal':ordinal}
    x,y,_=read_task(target)
    train,val,test=split(y,seed)
    rows=[]
    prior=old[0].dot(old[1].T)
    for n in SIZES:
        s=sample(train,y,n,seed)
        # A shared solve under two priors. Restricting only the output side
        # is equivalent to projecting each unconstrained ridge solution.
        xs,xe=x[s],x[np.r_[val,test]]
        yfit=centered(y[s])
        gram=xs.dot(xs.T).toarray()
        right=np.column_stack([yfit,yfit-xs.dot(prior)])
        weights=xs.T.dot(solve(gram+np.eye(n),right,assume_a='pos'))
        predictions={'zero':xe.dot(weights[:,:len(z)]),
                     'old':xe.dot(prior+weights[:,len(z):])}
        for centre,all_scores in predictions.items():
            for name,q in bases.items():
                assert np.allclose(q.T.dot(q),np.eye(RANK))
                scores=all_scores.dot(q).dot(q.T)
                overlap=float(np.linalg.norm(ordinal.T.dot(q),'fro')**2/RANK)
                for split_name,subset,off in [('val',val,0),('test',test,len(val))]:
                    pr=scores[off:off+len(subset)]
                    rows.append(dict(source=source,target=target,seed=seed,n=n,split=split_name,
                                     prior=centre,output_basis=name,ordinal_overlap=overlap,
                                     accuracy=100.*float(np.mean(pr.argmax(1)==y[subset])),
                                     mse=float(np.mean(np.sum((pr-centered(y[subset]))**2,axis=1)))))
    return rows


def main():
    rows=[]
    for src,dst in [('amazon','yelp'),('yelp','amazon')]:
        for seed in SEEDS:
            rows.extend(control(src,dst,seed))
    for centre,file in [('zero','transfer.csv'),('old','anchored.csv')]:
        with (HERE/file).open() as f:
            ref={(s['source'],int(s['seed']),int(s['n']),s['split']):float(s['mse'])
                 for s in csv.DictReader(f) if s['method']=='free_input' and s.get('bank','learned')=='learned'}
        for r in rows:
            if r['output_basis']=='learned' and r['prior']==centre:
                assert abs(r['mse']-ref[r['source'],r['seed'],r['n'],r['split']])<1.e-9
    save('controls.csv',rows)
    for dst in ['yelp','amazon']:
        for n in SIZES:
            s=[r for r in rows if r['target']==dst and r['n']==n and r['split']=='test']
            print(s[0]['source'],'->',dst,n, 'zero then old: learned/shuffled/ordinal',
                  *(round(float(np.mean([r['accuracy'] for r in s if r['output_basis']==m and r['prior']==centre])),2)
                    for centre in ['zero','old'] for m in ['learned','shuffled','ordinal']),
                  'overlap',round(float(np.mean([r['ordinal_overlap'] for r in s if r['output_basis']=='learned'])),3))

if __name__=='__main__':
    main()
