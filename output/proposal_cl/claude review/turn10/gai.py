"""Spike test: how many label-free source coordinates carry the inherited gain? T5 decoder state + top-k source PCs (PCs from 128 unlabelled inputs)."""
import sys;sys.argv=[sys.argv[0],sys.argv[1],'0']
s=open('tien_cuu.py').read();exec(s[:s.index("files=sorted")])
import glob,os
from collections import defaultdict
SRC=json.load(open(G+'/o4_readout/design.json'))['sources'];A=defaultdict(lambda:defaultdict(list));Kk=(1,2,4,8,127)
nz=lambda F:F/np.sqrt((F[:128]**2).sum(1).mean())
for t in SRC:
    if t=='mnli':continue
    y,k=lab(t);te=np.arange(128,len(y));L=lambda s:np.load(f'{G}/o4_readout/features/{t}__{s}.npz')['h'].astype(float)
    B=nz(pca(L('base'))[0]);S=pca(L(SRC[t]['old7']))[0]
    for n in(16,32,64,128):
        if n<2*k:continue
        for rep in range(20 if n<128 else 1):
            rng=np.random.default_rng([rep,n]);tr=draw(y,n,k,rng)
            def ev(Fs):
                b=min((fit(F,tr,y,k)+(F,) for F in Fs),key=lambda q:q[0]);return 100*(b[2](b[3][te]).argmax(1)==y[te]).mean()
            A[n,'T5'][t].append(ev([B]));A[n,'nguon day du'][t].append(ev([nz(S)]))
            for q in Kk:
                P=nz(S[:,:q]);A[n,f'T5+{q}PC'][t].append(ev([B]+[np.c_[B,c*P] for c in(.5,1,2,4)]))
                if q in(1,4):A[n,f'chi {q}PC'][t].append(ev([P]))
            pm=np.r_[rng.permutation(128),128+rng.permutation(len(te))];P=nz(S[:,:4])[pm];A[n,'T5+4PC xao'][t].append(ev([B]+[np.c_[B,c*P] for c in(.5,1,2,4)]))
for n in(16,32,64,128):
    print(f'n={n}')
    for (m,nm),a in A.items():
        if m==n:
            M={t:np.mean(v) for t,v in a.items()};D={t:M[t]-np.mean(A[n,'T5'][t]) for t in M};se=[D[t] for t in D if t in SENT];o=[D[t] for t in D if t not in SENT];print(f'  {nm:14s} TB {np.mean(list(M.values())):.1f} | so T5: tat ca {np.mean(list(D.values())):+.1f} cam xuc {np.mean(se):+.1f} con lai {np.mean(o):+.1f}')
