"""Quantitative test of the spectral learning-curve theory (Canatar/Simon form) on saved decoder states.
Finite population = all rows of a task. Theory uses population spectrum and all labels: this tests the theory, it is NOT a deployable predictor.
Measured: kernel ridge at fixed ridge on n random rows, MSE and error on the remaining rows."""
import sys,json,glob,os,numpy as np
G=sys.argv[1];d=json.load(open(G+'/o4_direct/design.json'))['tasks'];rk=lambda v:np.argsort(np.argsort(v)).astype(float);sp=lambda a,b:np.corrcoef(rk(np.array(a)),rk(np.array(b)))[0,1]
def lab(t):
    r=d[t]['rows'];L=sorted({q['gold'] for q in r});y=np.array([L.index(q['gold']) for q in r]);return y,len(L)
def theory(l,w2,n,dl):
    lo,hi=1e-12,10*(l.sum()+dl)
    for _ in range(200):
        k=np.sqrt(lo*hi);f=(l/(l+k)).sum()+dl/k
        if f>n:lo=k
        else:hi=k
    q=l/(l+k);g=(q**2).sum()/n;return ((1-q)**2*w2).sum()/(1-g)
rng=np.random.default_rng(0);res={}
RID=1e-2
for f in sorted(glob.glob(G+'/o4_readout/features/*.npz')):
    t,s=os.path.basename(f)[:-4].split('__')
    if t=='mnli':continue
    y,k=lab(t);h=np.load(f)['h'].astype(float);N=len(y);X=h-h.mean(0);X/=np.sqrt((X**2).sum(1).mean());K=X@X.T;Y=np.eye(k)[y];Y=Y-Y.mean(0)
    l,U=np.linalg.eigh(K/N);i=l>1e-12;l=l[i];U=U[:,i];w2=((U.T@Y)**2).sum(1)/N;tot=(Y**2).sum()/N
    for n in(8,16,32,64,128):
        if N-n<50:continue
        dl=RID*n;th=theory(l,w2,n,dl)/tot;m=[];a=[]
        for _ in range(60):
            p=rng.permutation(N);tr,te=p[:n],p[n:];al=np.linalg.solve(K[np.ix_(tr,tr)]+dl*np.eye(n),Y[tr]);P=K[np.ix_(te,tr)]@al;m.append(((P-Y[te])**2).sum(1).mean()/tot);a.append(100*((P+np.eye(k)[y].mean(0)).argmax(1)==y[te]).mean())
        res[t,s,n]=(th,np.mean(m),np.mean(a))
v=np.array(list(res.values()));print('MSE chuan hoa: du bao vs do, r=%.3f, sai lech tuyet doi TB=%.3f, N=%d'%(np.corrcoef(v[:,0],v[:,1])[0,1],abs(v[:,0]-v[:,1]).mean(),len(v)))
pr=sorted({(t,s) for t,s,_ in res if s!='base'})
for n in(8,16,32,64,128):
    q=[(res[t,'base',n],res[t,s,n],t,s) for t,s in pr if (t,s,n) in res]
    a=[x[0][0]-x[1][0] for x in q];b=[x[0][1]-x[1][1] for x in q];c=[x[1][2]-x[0][2] for x in q]
    print(f'n={n} ({len(q)} cap) loi ich MSE: du bao vs do r={np.corrcoef(a,b)[0,1]:.3f}; dung dau {np.mean(np.sign(a)==np.sign(b)):.2f}; du bao vs loi ich do dung (hang) {sp(a,c):+.2f}; dung dau voi do dung {np.mean(np.sign(a)==np.sign(c)):.2f}')
print('Doi dau theo n (MSE do) va du bao co bat duoc khong')
fl=0;hit=0;fa=0
for t,s in pr:
    ns=[n for n in(8,16,32,64,128) if (t,s,n) in res];m=[res[t,'base',n][1]-res[t,s,n][1] for n in ns];h=[res[t,'base',n][0]-res[t,s,n][0] for n in ns]
    A=m[0]>0>m[-1];B=h[0]>0>h[-1];fl+=A;hit+=A and B;fa+=B and not A
    if A or B:print(' ',t,s,'do',np.round(m,3),'du bao',np.round(h,3))
print('so cap doi dau duong->am',fl,'bat duoc',hit,'bao nham',fa)
