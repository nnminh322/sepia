"""Same four subspace restrictions. Every real fit now shares the old predictor
as the centre of a ridge penalty. Rank is capped on the final map, not just
the correction. Matched negative control trains the old map on shuffled labels.
"""
from probe import (np, HERE, SEEDS, SIZES, RANK, basis, fit_history, read_task,
                   split, sample, centered, solve, eigh, save)
from scipy.sparse import csr_matrix

FAMILY = ['old','recombine','free_input','free_output','free_both']


def solve_anchor(x, y, prior, rank=RANK):
    # Ridge strength 1. Minimize ||XW-Y||^2 + ||W-prior||^2 subject to rank(W)<=rank.
    residual = y - x.dot(prior)
    if x.shape[0] < x.shape[1]:
        gram = x.dot(x.T)
        gram = gram.toarray() if hasattr(gram,'toarray') else gram
        full = prior + x.T.dot(solve(gram+np.eye(x.shape[0]),residual,assume_a='pos'))
    else:
        gram = x.T.dot(x)
        gram = gram.toarray() if hasattr(gram,'toarray') else gram
        full = prior + solve(gram+np.eye(x.shape[1]),x.T.dot(residual),assume_a='pos')
    cross = y.T.dot(x.dot(full)) + prior.T.dot(full)
    values,v=eigh((cross+cross.T)*.5)
    v=v[:, -rank:]
    fit=full.dot(v).dot(v.T)
    observed=np.sum((x.dot(fit)-y)**2)+np.sum((fit-prior)**2)
    optimum=np.sum(y**2)+np.sum(prior**2)-np.sum(values[-rank:])
    assert np.isclose(observed, optimum, rtol=1.e-9, atol=1.e-9)
    return fit


def check():
    # Independent direct solution by truncated SVD of the QR-whitened target.
    rng=np.random.default_rng(321)
    for d,n in [(16,32),(32,16)]:
        x=rng.normal(size=(n,d))
        y=rng.normal(size=(n,5))
        w=rng.normal(size=(d,5))
        pred=solve_anchor(x,y,w)
        q,tri=np.linalg.qr(np.vstack([x,np.eye(d)]))
        target=q.T.dot(np.vstack([y,w]))
        u,s,vt=np.linalg.svd(target,full_matrices=False)
        exact=np.linalg.solve(tri,(u[:,:2]*s[:2]).dot(vt[:2]))
        assert np.allclose(exact,pred)
        assert np.allclose(pred,solve_anchor(csr_matrix(x),y,w))


def predict(old,x,y,x_eval):
    inp,out=basis(old)
    prior=old[0].dot(old[1].T)
    scores={'old':x_eval.dot(prior)}
    for name,left,right in [('recombine',inp,out),('free_input',None,out),
                            ('free_output',inp,None),('free_both',None,None)]:
        features=x if left is None else x.dot(left)
        targets=y if right is None else y.dot(right)
        start=prior if left is None else left.T.dot(prior)
        if right is not None:
            start=start.dot(right)
        fit=solve_anchor(features,targets,start)
        if left is not None:
            fit=left.dot(fit)
        if right is not None:
            fit=fit.dot(right.T)
        assert np.sum((x.dot(fit)-y)**2)+np.sum((fit-prior)**2)<=np.sum((x.dot(prior)-y)**2)+1.e-7
        scores[name]=x_eval.dot(fit)
    return scores


def run(source,target,seed):
    old,control=fit_history(source,seed)
    x,y,_=read_task(target)
    tr,v,t=split(y,seed)
    rows=[]
    for n in SIZES:
        idx=sample(tr,y,n,seed)
        for bank,model in [('learned',old),('shuffled',control)]:
            scores=predict(model,x[idx],centered(y[idx]),x[np.r_[v,t]])
            for name,subset,off in [('val',v,0),('test',t,len(v))]:
                for k in FAMILY:
                    p=scores[k][off:off+len(subset)]
                    correct=p.argmax(axis=1)==y[subset]
                    rows.append(dict(source=source,target=target,seed=seed,n=n,bank=bank,
                                     split=name,method=k,accuracy=100.*float(np.mean(correct)),
                                     mse=float(np.mean(np.sum((p-centered(y[subset]))**2,axis=1)))))
    return rows


def main():
    check()
    results=[]
    for src,dst in [('amazon','yelp'),('yelp','amazon')]:
        for seed in SEEDS:
            results.extend(run(src,dst,seed))
    save('anchored.csv',results)
    print('source -> target, n, bank, test accuracy:',*FAMILY)
    for bank in ['learned','shuffled']:
        for dst in ['yelp','amazon']:
            for n in SIZES:
                s=[r for r in results if r['target']==dst and r['n']==n and r['split']=='test' and r['bank']==bank]
                print(s[0]['source'],'->',dst,n,bank,
                      *(round(float(np.mean([r['accuracy'] for r in s if r['method']==m])),2)
                        for m in FAMILY))
if __name__=='__main__':
    main()
