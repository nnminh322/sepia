from results import *
from scipy.linalg.lapack import dpotrf,dpotri
from sklearn.linear_model import Ridge,LogisticRegression
from threadpoolctl import threadpool_limits
threadpool_limits(limits=1)
O=Path(__file__).resolve().parent
CACHE=W.parent/'access_v3'
CACHE.mkdir(exist_ok=True)
pool=np.array([i for i,r in enumerate(data) if r['split']=='support'])
group=np.array([r['group'] for r in data])
assert len(te)==1152 and len(pool)==2208 and not np.intersect1d(te,pool).size
def write(k,rows):save(str(O/k),rows)
def fetch(k):return read(str(O/k))
def features_v3(b):
    with np.load(W/f'sgd_{b}_short.npz') as z:
        return {k:normalize(z[k].astype(float)) for k in z}
def layout(sd,order):
    _,_,idx,ev=sets('sgd',data,sd)
    assert np.array_equal(te,ev)
    ids=np.random.default_rng(order).permutation(24)
    train=idx.reshape(24,46)[ids].ravel()
    extra=np.setdiff1d(pool,idx).reshape(24,46)[ids].ravel()
    target=np.repeat(ids,46)
    for z in (train,extra):assert np.array_equal(y[z],target)
    assert not set(train)&set(extra)
    return ids,train,extra
def ridge_steps(x,train,extra,alpha):
    # Store inverse of the regularized Gram for the current prefix only.
    G=x[train]@x[train].T
    E=x[extra]@x[train].T
    H=x[te]@x[train].T
    G.flat[::len(G)+1]+=alpha
    Y=np.repeat(np.eye(24),46,axis=0)
    for k in range(1,25):
        n=46*k
        L,info=dpotrf(G[:n,:n],lower=True,clean=False)
        assert info==0
        M,info=dpotri(L,lower=True,overwrite_c=True)
        assert info==0
        M=np.tril(M)+np.tril(M,-1).T
        b=M[:n,:n]@Y[:n,:k]
        loo=Y[:n,:k]-b/M.diagonal()[:n,None]
        # Extra sensitivity check that deletes all rows of one support dialogue at once.
        grouped=loo.copy()
        groups=collections.defaultdict(list)
        for j,row in enumerate(train[:n]):groups[group[row]].append(j)
        for ix in groups.values():
            if len(ix)>1:grouped[ix]=Y[ix,:k]-np.linalg.solve(M[np.ix_(ix,ix)],b[ix])
        yield loo,H[:,:n]@b,E[:n,:n]@b,grouped
def gate(x,t):
    truth=np.arange(len(t[0]))//46
    a,c=[s.argmax(1)==truth for s in t]
    use=a^c
    return x[use],c[use].astype(float)
def apply_gate(fit,test,ac):
    x,t=fit
    if len(x)==0:w=.5
    else:w=Ridge(alpha=1.).fit(x,t).predict(test).clip(0.,1.)[:,None]
    return ac[0]*(1-w)+ac[1]*w
def offset(diff,right,enter):
    # Entering class wins when bias > diff. Only correctly routed old rows
    # can be harmed. The optimal interval includes endpoints handled by zero test.
    idx=np.argsort(diff)
    change=enter.astype(int)-right.astype(int)
    cum=np.cumsum(change[idx])
    d=diff[idx]
    valid=np.r_[d[1:]>d[:-1],True]
    cand=np.r_[0,cum[valid]]
    best=cand.max()
    if change[diff<0].sum()==best:return int(best),0.
    knots=d[valid]
    mid=np.r_[np.nextafter(knots[0],-np.inf),(knots[:-1]+knots[1:])/2,np.nextafter(knots[-1],np.inf)]
    v=mid[cand==best]
    return int(best),float(v[np.argmin(abs(v))])
def entrant(train,previous,bias_only=False):
    n=len(previous)
    top=previous.argmax(1)
    gold=np.arange(n)//46
    right=top==gold;enter=gold==previous.shape[1]
    best=None
    for w in ([.5] if bias_only else np.arange(11)/10):
        s=(1.-w)*train[0][:,-1]+w*train[1][:,-1]
        gain,bias=offset(previous.max(1)-s,right,enter)
        key=(gain,-abs(bias),-abs(w-.5))
        if best is None or key>best[0]:best=key,(w,bias)
    return best[1]
def mix(z,w,b):return z[0]*(1-w)+z[1]*w+b
def predict(scores,ids):
    k=scores.shape[1]
    return np.where(np.isin(gold,ids[:k]),ids[scores.argmax(1)],-1).astype('int8')
