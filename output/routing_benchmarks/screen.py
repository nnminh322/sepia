"""BANKING77 as seven 11-intent tasks, no exemplar replay. Fixed per-block heads."""
from bank import H,load,encode,labels,np,csv
from scipy.linalg import solve
from sklearn.covariance import oas
def save(name,rows):
    with (H/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def maha(m,S,n,x):
    c=S/n;d=c.shape[0];mu=c.trace()/d;a=(c*c).mean()
    den=(n+1)*(a-mu*mu/d)
    rho=min(1,(a+mu*mu)/den) if den>0 else 1
    c*=1-rho
    c.flat[::d+1]+=rho*mu
    w=solve(c,m.T,assume_a='pos')
    return x@w-.5*(w.T*m).sum(1),c
def main():
    rows=load()
    z=encode(rows)
    y=np.array([r[2] for r in rows])
    tr=np.array([r[0]=='train' for r in rows]);test=~tr
    assert tr.sum()==10003 and test.sum()==3080
    assert (np.bincount(y[test])==40).all()
    # All fixed 11-way heads use the same full embedding irrespective of router.
    head=[]
    for g in range(7):
        j=tr&(y//11==g)
        x=z[0,j];u=y[j]%11
        m=np.stack([x[u==k].mean(0) for k in range(11)])
        r=x-m[u];sc,_=maha(m,r.T@r,len(x),z[0,test])
        head.append(11*g+sc.argmax(1))
    heads=np.stack(head,1)
    out=[];audit=[]
    for feature,data in zip(['full','first32'],z):
        S=np.zeros((1024,1024));means=[];n=0
        for g in range(7):
            sel=tr&(y//11==g)
            x=data[sel];u=y[sel]%11
            mg=np.stack([x[u==k].mean(0) for k in range(11)])
            r=x-mg[u]
            means.extend(mg);S+=r.T@r;n+=len(x)
            mu=np.stack(means)
            ix=y[test]//11<=g
            gold=y[test][ix]
            target=gold//11
            h=heads[ix,:g+1]
            ii=np.arange(len(gold))
            forced=h[ii,target]
            q=data[test][ix]
            z1,c=maha(mu,S,n,q)
            if g==6:
                cov=oas(data[tr]-mu[y[tr]],assume_centered=True)[0]
                np.testing.assert_allclose(c,cov,atol=1e-10)
            for method,score in [('maha',z1),('cos',q@(mu/np.linalg.norm(mu,axis=1,keepdims=True)).T)]:
                pred=score.argmax(1)
                route=pred//11
                end=h[ii,route]
                assert np.array_equal(end==gold,(route==target)&(forced==gold))
                old=target==0
                def pct(q):return 100*float(q.mean())
                out.append(dict(view=feature,rule=method,step=g+1,n=len(ii),group=pct(route==target),head_forced=pct(forced==gold),head_routed=pct(end==gold),lost=pct((forced==gold)&(end!=gold)),flat_class=pct(pred==gold),first_group=pct(route[old]==0),first_class=pct(end[old]==gold[old])))
                if g==6:
                    for i in ii:
                        audit.append(dict(view=feature,rule=method,index=rows[np.flatnonzero(test)[i]][1],target=labels[gold[i]],gold_group=target[i]+1,pred_group=route[i]+1,forced=labels[forced[i]],routed=labels[end[i]]))
    save('bank_steps.csv',out);save('bank_predictions.csv',audit)
    for d in out:
        if d['step'] in (1,7):print(d)
if __name__=='__main__':main()
