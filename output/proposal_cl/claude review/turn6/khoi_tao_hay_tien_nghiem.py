"""Hoi quy tuyen tinh d=64. Nghiem dich = nghiem nguon + lech nho. So khoi tao, so hang keo ve nguon (prior), hoc tu 0.
Loi = ||w-w*||^2/||w*||^2, trung binh 40 lan. Do he so prior bang sigma^2/tau^2 dung ly thuyet Bayes."""
import numpy as np
d,sg=64,1.0;rng=np.random.default_rng(1);steps=[10,100,1000,10000]
print('nguon','n','cach',*[f'buoc={s}' for s in steps],sep='\t')
for ten,rho in(('gan',.3),('xa',1.4)):
    for n in(32,128,512,2048):
        R={k:np.zeros(4) for k in('tu 0','khoi tao nguon','keo ve nguon')}
        for _ in range(40):
            w0=rng.normal(size=d)/8;dl=rng.normal(size=d)/8*rho;w=w0+dl;X=rng.normal(size=(n,d));y=X@w+sg*rng.normal(size=n)
            H=X.T@X/n;g=X.T@y/n;l,U=np.linalg.eigh(H);l=np.maximum(l,0)
            def gd(a,anchor,lam):
                L=l+lam;b=U.T@(g+lam*anchor);opt=np.where(L>1e-9,b/np.maximum(L,1e-9),U.T@a);e=.9/L.max()
                return [((U@(opt+(1-e*L)**s*(U.T@a-opt))-w)**2).sum()/(w**2).sum() for s in steps]
            lam=sg**2/(n*(rho/8)**2)
            for k,v in zip(R,(gd(0*w,0*w,0),gd(w0,0*w,0),gd(w0,w0,lam))):R[k]+=np.array(v)/40
        for k,v in R.items():print(ten,n,k,*[f'{q:.3f}' for q in v],sep='\t')
