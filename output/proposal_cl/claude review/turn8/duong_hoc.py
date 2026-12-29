"""Phep chieu tu expert cu con giup bao nhieu khi nhan task dich tang toi 1500? Yelp (nguon IMDb), Amazon (nguon Yelp). Cham tren 700 cau."""
import sys,json,numpy as np
G,EN,TH=sys.argv[1:4];d=json.load(open(G+'/o4_direct/design.json'));E=np.load(EN);Rg=np.logspace(-4,2,13);rng=np.random.default_rng(0)
def ridge(X,Y):
    mx,my=X.mean(0),Y.mean(0);A=X-mx;s=np.sqrt((A**2).sum(1).mean());A=A/s;l,U=np.linalg.eigh(A@A.T);l=np.maximum(l,0);b=(9e9,);V=U.T@(Y-my)
    for r in Rg:
        h=(U**2)@(l/(l+r))+1/len(X);v=((((Y-my)-U@((l/(l+r))[:,None]*V))/(1-h)[:,None])**2).mean()
        if v<b[0]:b=(v,r)
    W=A.T@(U@(V/(l+b[1])[:,None]));return b[0],lambda Z:(Z-mx)/s@W+my
nm=lambda X,tr:(X-X[tr].mean(0))/np.sqrt(((X[tr]-X[tr].mean(0))**2).sum(1).mean())
print('task','n','E','E+chieu LoRA','E+dau nguon (khong LoRA)','E+chieu ghep sai','E+chieu decoder T5','(amazon: E+dau nguon 1500 nhan)','lan','LoRA-E [KTC95 theo cau test]','LoRA-dau nguon [KTC95]',sep='\t')
for t,s in(('yelp','imdb'),('amazon','yelp')):
    z=np.load(f'{TH}/them_{t}.npz');X=z['X'].astype(float);tr=np.flatnonzero(z['tr']);te=np.flatnonzero(~z['tr']);L=sorted(set(z['y']));y=np.array([L.index(v) for v in z['y']]);Y=np.eye(5)[y]
    r=d['tasks'][s]['rows'];Ls=sorted({q['gold'] for q in r});ys=np.eye(len(Ls))[[Ls.index(q['gold']) for q in r]];P={'src':ridge(E[s].astype(float),ys)[1](X)}
    if t=='amazon':
        w=np.load(f'{TH}/them_yelp.npz');q=w['tr'];lw=sorted(set(w['y']));P['src1500']=ridge(w['X'][q].astype(float),np.eye(5)[[lw.index(v) for v in w['y'][q]]])[1](X)
    h=[np.load(f'{G}/o4_readout/features/{t}__{s}{c}.npz')['h'].astype(float) for c in('','_s43')]
    C=[];Q=[]
    h+=[h[0][rng.permutation(len(h[0]))],np.load(f'{G}/o4_readout/features/{t}__base.npz')['h'].astype(float)]
    for i,S in enumerate(h):
        S=S[:128];m=S.mean(0);V=np.linalg.svd(S-m,full_matrices=False)[2][:4];(C if i<2 else Q).append(ridge(E[t][:128].astype(float),(S-m)@V.T)[1](X))
    for n,R in((32,10),(128,8),(512,3),(1500,1)):
        a=[]
        for _ in range(R):
            l=rng.choice(tr,n,replace=False);hit=lambda f,Z:100.*(f(Z[te]).argmax(1)==y[te])
            def go(p):
                F=[nm(X,l)]+([np.c_[nm(X,l),b*nm(p,l)] for b in(1,4)] if p is not None else []);b=min((ridge(f[l],Y[l])+(f,) for f in F),key=lambda q:q[0]);return hit(b[1],b[2])
            a.append([go(None),np.mean([go(c) for c in C],0),go(P['src']),go(Q[0]),go(Q[1])]+([go(P['src1500'])] if 'src1500' in P else []))
        M=np.mean(a,0);ci=lambda x:'%+.1f [%+.1f, %+.1f]'%(x.mean(),*np.percentile(x[rng.integers(0,len(x),(4000,len(x)))].mean(1),[2.5,97.5]))
        print(t,n,*[f'{v:.1f}' for v in M.mean(1)],*(['-'] if len(M)<6 else []),R,ci(M[1]-M[0]),ci(M[1]-M[2]),sep='\t',flush=True)
