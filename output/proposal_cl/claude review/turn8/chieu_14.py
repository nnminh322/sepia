"""Phep chieu hoc tu expert cu tren 14 task. E: encoder T5 goc. Khong dung LoRA luc suy luan o moi hang 'chieu'.
Nua tap hoc (64 cau) khong nhan de hoc E->4 PC, nua kia (64 nhan) hoc dau ra; doi vai, 4 lan chia. Ridge, chon bang LOO.
Doi chung khong can LoRA: dau tuyen tinh hoc tren NHAN CUA TASK NGUON tu E (320 cau nguon), roi lay diem cua no lam dac trung."""
import sys,json,numpy as np
from collections import defaultdict
G,EN=sys.argv[1:3];d=json.load(open(G+'/o4_direct/design.json'));src=json.load(open(G+'/o4_readout/design.json'))['sources'];E=np.load(EN);O=d['order'];SENT={'imdb','yelp','amazon','sst2'}
ED=len(sys.argv)>3 # them tham so 'ED': nen gom encoder va decoder T5 goc
Rg=np.logspace(-4,2,13);rng=np.random.default_rng(0)
def ridge(X,Y):
    mx,my=X.mean(0),Y.mean(0);A=X-mx;s=np.sqrt((A**2).sum(1).mean());A=A/s;l,U=np.linalg.eigh(A@A.T);l=np.maximum(l,0);b=(9e9,)
    for r in Rg:
        H=(U*(l/(l+r)))@U.T+1/len(X);v=((((Y-my)-(U*(l/(l+r)))@(U.T@(Y-my)))/(1-H.diagonal()[:,None]))**2).mean()
        if v<b[0]:b=(v,r)
    W=A.T@(U@((U.T@(Y-my))/(l+b[1])[:,None]));return b[0],lambda Z:(Z-mx)/s@W+my
def pcs(X,k=4):
    m=X.mean(0);V=np.linalg.svd(X-m,full_matrices=False)[2][:k];return lambda Z:(Z-m)@V.T
nm=lambda X,tr:(X-X[tr].mean(0))/np.sqrt(((X[tr]-X[tr].mean(0))**2).sum(1).mean())
def lab(t):r=d['tasks'][t]['rows'];L=sorted({q['gold'] for q in r});return np.array([L.index(q['gold']) for q in r]),len(L)
A=defaultdict(lambda:defaultdict(list));R2={}
for t in O[1:]:
    y,k=lab(t);Y=np.eye(k)[y];te=np.arange(128,len(y));L=lambda n:np.load(f'{G}/o4_readout/features/{t}__{n}.npz')['h'].astype(float)
    base=L('base');sc=lambda Z:(Z-Z[:128].mean(0))/np.sqrt(((Z[:128]-Z[:128].mean(0))**2).sum(1).mean());X=E[t].astype(float);X=np.c_[sc(X),sc(base)] if ED else X;s0=src[t]['old7'];ys,ks=lab(s0);prob=ridge(E[s0].astype(float),np.eye(ks)[ys])[1](E[t].astype(float))
    for c in('old7','old43'):
        S=L(src[t][c])
        for rep in range(4):
            p=rng.permutation(128)
            for u,l in((p[:64],p[64:]),(p[64:],p[:64])):
                pc=pcs(S[u]);m=ridge(X[u],pc(S[u]))[1];C=m(X);Cb=ridge(X[u],pcs(base[u])(base[u]))[1](X);Cs=ridge(X[u],pc(S[rng.permutation(u)]))[1](X)
                T=pc(S)[te];R2.setdefault(t,[]).append(1-((T-C[te])**2).sum(0)/((T-T.mean(0))**2).sum(0))
                def go(name,F):
                    b=min((ridge(f[l],Y[l])+(f,) for f in F),key=lambda q:q[0]);A[t][name].append(100*(b[1](b[2][te]).argmax(1)==y[te]).mean())
                mix=lambda P:[nm(X,l)]+[np.c_[nm(X,l),b*nm(P,l)] for b in(.5,1,2,4)]
                go('E',[X]);go('chieu tu LoRA',[C]);go('E+chieu LoRA',mix(C));go('E+chieu ghep sai',mix(Cs));go('E+chieu T5 decoder',mix(Cb));go('E+dau nguon (khong LoRA)',mix(prob));go('E+chay LoRA that',mix(pc(S)))
K=list(A['yelp']);print('task',*K,'R2 PC1-4',sep='\t')
for t in O[1:]:print(t,*[f'{np.mean(A[t][k]):.1f}' for k in K],np.round(np.mean(R2[t],0),2),sep='\t')
for n,g in(('14 task',O[1:]),('10 ngoai cam xuc',[t for t in O[1:] if t not in SENT]),('4 cam xuc',[t for t in O if t in SENT])):
    M=np.array([[np.mean(A[t][k]) for k in K] for t in g]);print('\n'+n)
    for j,k in enumerate(K):
        q=M[:,j]-M[:,0];b=[q[rng.integers(0,len(q),len(q))].mean() for _ in range(4000)];print(f'{k:28s}{M[:,j].mean():.2f}  so voi E {q.mean():+.2f} [{np.percentile(b,2.5):+.2f}, {np.percentile(b,97.5):+.2f}]')
