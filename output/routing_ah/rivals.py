"""Diagnostics only. Candidate interventions and dev-to-test stability of relative view utility."""
from common import *
def proximity(s):
    z=np.load(Z/f'{s.ds}{s.r}_scores.npz')
    m=z['train_means'];m=m/np.linalg.norm(m,axis=1,keepdims=True)
    sim=(m@m.T).reshape(s.k,s.t,s.b).max(2)
    sc=z['B'].reshape(-1,s.t,s.b).max(2)
    a=[]
    for c in range((s.t-2)*s.b):
        j=c//s.b
        mask=(s.v==c)&s.ok&(sc[:,:j+1].argmax(1)==j)
        loss=sc[mask,j+1:]>sc[mask,j,None]
        near=sim[c,j+1:].argmax()
        a.append(dict(**s.meta(),old_class=c,step=j+1,n=int(mask.sum()),near_step=j+2+int(near),n_rivals=loss.shape[1],near=int(loss[:,near].sum()),uniform=float(loss.sum()/loss.shape[1])))
    save(f'near_{s.ds}{s.r}.csv',a)
    return dict(**s.meta(),n=sum(i['n'] for i in a),near=100*sum(i['near'] for i in a)/sum(i['n'] for i in a),random=100*sum(i['uniform'] for i in a)/sum(i['n'] for i in a))
def intervention(s,dev,test,ix,name,seed):
    # dev/test shape n x 2 views x T groups, fixed scores for all interventions
    rows=[];n=rev=uniform=selected=static=shuffle=wins=other=0
    for c in range(s.b,(s.t-2)*s.b):
        j=c//s.b
        def wins_matrix(sc,y):
            h=sc[y==c]
            # Same query must route correctly with both views before adding a group.
            h=h[(h[:,:,:j+1].argmax(2)==j).all(1)]
            return (h[:,:,j,None]>=h[:,:,j+1:]).astype('int8')
        d=wins_matrix(dev,s.y[ix]);t=wins_matrix(test,s.v)
        # Each row is one old query, columns vary the identity of the added task.
        dv=(d[:,1]-d[:,0]).sum(0);delta=t[:,1]-t[:,0]
        choose=dv>0
        n+=len(t)
        rev+=int(((delta.max(1)>0)&(delta.min(1)<0)).sum())
        uniform+=t[:,0].sum()/len(choose)
        other+=t[:,1].sum()/len(choose)
        wins+=(delta>0).sum()/len(choose)
        static+=(delta.sum()/len(choose))*(dv.sum()>0)
        selected+=delta[:,choose].sum()/len(choose)
        shuffle+=delta.sum()/len(choose)*choose.mean()
        for k in range(len(choose)):
            rows.append(dict(**s.meta(),view=name,seed=seed,anchor=c,rival=j+1+k,dev_n=len(d),test_n=len(t),dev_delta=int(dv[k]),test_delta=int(delta[:,k].sum()),B_only=int((delta[:,k]<0).sum()),view_only=int((delta[:,k]>0).sum())))
    save(f'changes_{s.ds}{s.r}_{name}_{seed}.csv',rows)
    return dict(**s.meta(),view=name,seed=seed,n=n,crossover_count=rev,crossover=100*rev/n,B=100*uniform/n,other=100*other/n,per_anchor=100*(uniform+static)/n,per_rival=100*(uniform+selected)/n,permuted=100*(uniform+shuffle)/n,gain=100*(selected-static)/n,vs_permuted=100*(selected-shuffle)/n,hindsight_gain=100*wins/n)
def run(ds):
    data=dict(np.load(Z/f'{ds}.npz'));z=data.pop('z');records=[];near=[]
    if ds!='few':
        from attention import Pool
        pool=Pool(ds,data)
    for r in range(5):
        s=Stream(ds,data,r);s.heads(z[0].astype(float));near.append(proximity(s))
        if ds=='few':train=s.train;valid=s.val
        else:
            # Use no test split to select views. Hold out 20% within each later class.
            valid=np.zeros_like(s.train)
            for c in range(s.b,s.k):
                p=np.flatnonzero(s.train&(s.y==c))
                valid[np.random.default_rng(123+c).permutation(p)[:len(p)//5]]=True
            train=s.train&~valid
        ix=np.flatnonzero(valid)
        def scores(x):
            a=Stats()
            for p in s.parts:
                u=p[train[p]];a.update(x[u],s.y[u]%s.b,s.b)
            def query(idx):return a.score(x[idx]).reshape(-1,s.t,s.b).max(2)
            return query(ix),query(s.i)
        d0,t0=scores(z[0])
        def check(x,name,seed=-1):
            d1,t1=scores(x)
            records.append(intervention(s,np.stack((d0,d1),1),np.stack((t0,t1),1),ix,name,seed))
        check(z[1],'D')
        if ds=='few':
            check(z[2],'Ent')
            check(np.load(Z/'pair.npy',mmap_mode='r'),'Pair')
        else:
            w=np.load(OUT/f'weights_{ds}{r}.npz')['queries'][0,0]
            h=pool.apply(np.arange(len(s.y)),w)
            for i,sd in enumerate(SEEDS):check(h[:,i],'E',sd)
            del h
        print(ds,r,near[-1],records[-1])
    save(f'intervention_{ds}.csv',records);save(f'proximity_{ds}.csv',near)
if __name__=='__main__':
    for ds in sys.argv[1:]:run(ds)
