"""Hai vi du nho: (1) metric noi tai giong het nhung dau ra tuyen tinh khac han; (2) metric noi tai khac nhung cung dau ra tuyen tinh.
Dau vao: dai [0,1]x[0,4pi]; nhan = nua dau/nua sau cua truc dai... """
import numpy as np
rng=np.random.default_rng(0);u=rng.uniform(0,1,4000);s=rng.uniform(0,20,4000)
# cuon dai theo duong tron ban kinh r: dang cu (isometric) nen G = I o ca hai mang
r=20/(4*np.pi);phang=np.c_[u,s];cuon=np.c_[u,r*np.cos(s/r),r*np.sin(s/r)];keo=np.c_[u*6,s]
y=(s%10<5)*1.;y2=(s<10)*1.
def acc(X,y):
    X=np.c_[X,np.ones(len(X))];w=np.linalg.lstsq(X[:128],2*y[:128]-1,rcond=None)[0];return 100*np.mean((X[1000:]@w>0)==(y[1000:]>0))
def msa(f,g,h=1e-4):
    d=[]
    for a,b in zip(u[:200],s[:200]):
        J=lambda F:np.c_[(F(a+h,b)-F(a-h,b))/(2*h),(F(a,b+h)-F(a,b-h))/(2*h)]
        A,B=J(f),J(g);l=np.linalg.eigvals(np.linalg.solve(B.T@B,A.T@A)).real;d.append(np.sqrt(l.min()/l.max()))
    return np.mean(d)
F=lambda a,b:np.array([a,b]);C=lambda a,b:np.array([a,r*np.cos(b/r),r*np.sin(b/r)]);K=lambda a,b:np.array([6*a,b])
print('MSA(phang,cuon)=%.3f'%msa(F,C),'nhan xen ke, dau ra tuyen tinh: phang %.1f, cuon %.1f'%(acc(phang,y),acc(cuon,y)))
print('MSA(phang,keo)=%.3f'%msa(F,K),'nhan nua dau/nua sau: phang %.1f, keo %.1f'%(acc(phang,y2),acc(keo,y2)))
