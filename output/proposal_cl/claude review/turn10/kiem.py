import numpy as np,re
src=open('tien_cuu.py').read();i=src.index('def fit');j=src.index('def spec');Rg=np.array([1e-2]);ns=dict(np=np,Rg=Rg);exec(src[i:j],ns)
rng=np.random.default_rng(1);F=rng.normal(size=(40,60));F/=np.sqrt(60);y=rng.integers(0,3,40);tr=np.arange(30);m,a,_=ns['fit'](F,tr,y,3)
e=[]
for i in tr:
    t=np.setdiff1d(tr,[i]);_,_,p=ns['fit'](F,t,y,3);e.append(((np.eye(3)[y[i]]-p(F[i:i+1])[0])**2).sum())
print('LOO closed',m,'brute',np.mean(e))
