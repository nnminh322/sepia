"""Prospective: every predictor sees only support labels (rows 0-127); gain measured on held-out rows 128+.
Unlabelled preprocessing is fitted on the 128 train inputs. argv: output root, reps"""
import sys,json,numpy as np,pickle
G=sys.argv[1];REP=int(sys.argv[2]);d=json.load(open(G+'/o4_direct/design.json'))['tasks'];import glob,os
SENT={'imdb','yelp','amazon','sst2'};FAM=[{'mnli','cb','rte'},SENT,{'boolq','multirc'}]
rel=lambda a,b:any(a in f and b in f for f in FAM)
Rg=np.logspace(-4,2,13);POW=(1.,.5,.25,0.)
def lab(t):
    r=d[t]['rows'];L=sorted({q['gold'] for q in r});return np.array([L.index(q['gold']) for q in r]),len(L)
def pca(h):
    m=h[:128].mean(0);U,s,V=np.linalg.svd(h[:128]-m,full_matrices=False);k=(s>s[0]*1e-6).sum();k=min(k,127);return (h-m)@V[:k].T,s[:k]
def variants(h):
    Z,s=pca(h);o={}
    for p in POW:
        w=(s**2+1e-3*(s**2).mean())**((p-1)/2);F=Z*w;o[f'p{p}']=F/np.sqrt((F[:128]**2).sum(1).mean())
    for k in(1,3):
        F=Z.copy();F[:,:k]=0;o[f'rm{k}']=F/np.sqrt((F[:128]**2).sum(1).mean())
    return o
def fit(F,tr,y,k):
    X=F[tr];mu=X.mean(0);A=X-mu;Y=np.eye(k)[y[tr]];my=Y.mean(0);R=Y-my;n=len(tr);l,U=np.linalg.eigh(A@A.T);l=np.clip(l,0,None);b=None
    for r in Rg:
        q=r/(l+r);M=(U*q)@U.T-1/n;hh=np.diag(M);e=(M@R)/np.maximum(hh,1e-12)[:,None];v=(e**2).sum(1).mean()
        if b is None or v<b[0]:b=(v,r,((Y-e).argmax(1)!=y[tr]).mean())
    W=A.T@(U@((U.T@R)/(l+b[1])[:,None]));return b[0],b[2],lambda Q:(Q-mu)@W+my
def spec(F,tr,y,k,kk=5):
    X=F[tr];A=X-X.mean(0);Y=np.eye(k)[y[tr]];Y=Y-Y.mean(0);n=len(tr);U,s,_=np.linalg.svd(A,full_matrices=False);c=((U.T@Y)**2).sum(1)[:n-1];c=c/c.sum();K=A@A.T
    return c[:kk].sum(),(K*(Y@Y.T)).sum()/np.linalg.norm(K)/np.linalg.norm(Y@Y.T)
def draw(y,n,k,rng):
    # stratified-ish: at least one per class when possible, then random
    p=rng.permutation(128);first=[np.where(y[p]==c)[0][0] for c in range(k) if (y[:128]==c).any()];first=p[first]
    rest=[i for i in p if i not in set(first)];return np.r_[first,rest][:n].astype(int)
files=sorted(os.path.basename(f)[:-4] for f in glob.glob(G+'/o4_readout/features/*.npz'));out=[]
for t in sorted({f.split('__')[0] for f in files}-{'mnli'}):
    y,k=lab(t);te=np.arange(128,len(y));L=lambda s:np.load(f'{G}/o4_readout/features/{t}__{s}.npz')['h'].astype(float)
    B=variants(L('base'));srcs=[f.split('__')[1] for f in files if f.startswith(t+'__') and not f.endswith('base')];S={s:variants(L(s)) for s in srcs}
    J={s:{p:np.c_[B[p],S[s][p]]/np.sqrt(2) for p in('p1.0','p0.5')} for s in srcs}
    for n in(16,32,64,128):
        if n<2*k:continue
        for rep in range(REP if n<128 else 1):
            rng=np.random.default_rng([rep,n]);tr=draw(y,n,k,rng);r=dict(t=t,n=n,rep=rep)
            ev=lambda F:(lambda q:(q[0],q[1],100*(q[2](F[te]).argmax(1)==y[te]).mean()))(fit(F,tr,y,k))
            for v in B:r['B',v]=ev(B[v])
            r['Bs']=spec(B['p1.0'],tr,y,k)
            for s in srcs:
                for v in S[s]:r[s,v]=ev(S[s][v])
                for v in J[s]:r[s,'J'+v]=ev(J[s][v])
                r[s,'s']=spec(S[s]['p1.0'],tr,y,k)
            out.append(r)
    print(t,flush=True)
pickle.dump(out,open('tc.pkl','wb'))
