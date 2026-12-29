import numpy as np,csv,glob,os
exec(open('geo.py').read().split("lin={}")[0])
def cum(h,y):
    Xc=h-h.mean(0);U,s,_=np.linalg.svd(Xc,full_matrices=False)
    Y=np.eye(y.max()+1)[y];Y=Y-Y.mean(0);w=((U.T@Y)**2).sum(1);w=w[:len(y)-1]/w.sum();C=np.cumsum(w)
    return C[0],C[4],C[19],C.mean()
def krr(h,y,n,T=40):
    K_=y.max()+1;acc=[]
    for _ in range(T):
        while True:
            p=rng.permutation(len(y));tr,te=p[:n],p[n:]
            if len(np.unique(y[tr]))==K_:break
        mu=h[tr].mean(0);A=h[tr]-mu;B=h[te]-mu;K=A@A.T;Ks=B@A.T;Y=np.eye(K_)[y[tr]]-1/K_
        ev,V=np.linalg.eigh(K);best=None
        for lam in np.array([1e-4,1e-3,1e-2,1e-1,1])*ev.mean():
            G=(V/(ev+lam))@V.T;al=G@Y;loo=al/np.diag(G)[:,None]   # LOO residuals
            pred=Y-loo;e=(pred.argmax(1)!=y[tr]).mean()+1e-6*(loo**2).mean()
            if best is None or e<best[0]:best=(e,al)
        acc.append(((Ks@best[1]).argmax(1)==y[te]).mean())
    return 100*np.mean(acc)
print('task src C1 C5 C20 AUC n8 n16 n32 n64 n128')
for f in sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{R}/features/*.npz')):
    task,src=f.split('__')
    if task=='mnli':continue
    h,y,idx,labs=load(task,src);N=len(y);K_=len(labs)
    r=[krr(h,y,n) if (n>=2*K_ and N-n>=24) else np.nan for n in (8,16,32,64,128)]
    print(task,src,*[f'{v:.3f}' for v in cum(h,y)],*[f'{v:.1f}' for v in r],flush=True)
