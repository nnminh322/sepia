"""(1) Harm profile per pair: full source vs T5+4 source PCs. (2) Two sources at once. (3) When is a new LoRA needed."""
import sys,os;HERE=os.path.dirname(os.path.abspath(__file__));ROOT=sys.argv[1] if len(sys.argv)>1 else os.path.join(HERE,"..","..","..");sys.argv=[sys.argv[0],ROOT,"0"]
s=open(os.path.join(HERE,"..","turn10","tien_cuu.py")).read();exec(s[:s.index("files=sorted")])
import glob,os,csv,itertools
from collections import defaultdict
files=sorted(os.path.basename(f)[:-4] for f in glob.glob(G+'/o4_readout/features/*.npz'))
nz=lambda F:F/np.sqrt((F[:128]**2).sum(1).mean());P=defaultdict(lambda:defaultdict(list));M=defaultdict(lambda:defaultdict(list));C=(.5,1,2,4)
for t in sorted({f.split('__')[0] for f in files}-{'mnli'}):
    y,k=lab(t);te=np.arange(128,len(y));L=lambda s:np.load(f'{G}/o4_readout/features/{t}__{s}.npz')['h'].astype(float)
    B=nz(pca(L('base'))[0]);srcs=[f.split('__')[1] for f in files if f.startswith(t+'__') and not f.endswith('base')];S={s:pca(L(s))[0] for s in srcs};main=[s for s in srcs if not s.endswith('_s43')]
    for n in(32,64):
        for rep in range(20):
            rng=np.random.default_rng([rep,n]);tr=draw(y,n,k,rng)
            def ev(Fs):
                b=min((fit(F,tr,y,k)+(F,) for F in Fs),key=lambda q:q[0]);return 100*(b[2](b[3][te]).argmax(1)==y[te]).mean()
            b0=ev([B])
            for s in srcs:
                Q=nz(S[s][:,:4]);P[n,'nguon day du'][t,s].append(ev([nz(S[s])])-b0);P[n,'chon T5 hoac nguon'][t,s].append(ev([B,nz(S[s])])-b0);P[n,'T5+4 truc'][t,s].append(ev([B]+[np.c_[B,c*Q] for c in C])-b0)
            if len(main)==2:
                Q=[nz(S[s][:,:4]) for s in main];one=[[np.c_[B,c*q] for c in C] for q in Q]
                M[n,'T5'][t].append(b0);M[n,'T5+4 truc, chon 1 nguon'][t].append(ev([B]+one[0]+one[1]));M[n,'T5+4 truc moi nguon'][t].append(ev([B]+one[0]+one[1]+[np.c_[B,a*Q[0],b*Q[1]] for a in C for b in C]))
                for i,s in enumerate(main):M[n,f'T5+4 truc nguon {i}'][t].append(ev([B]+one[i]))
for (n,nm),a in P.items():
    v=np.array([np.mean(x) for x in a.values()]);print(f'n={n} {nm:20s} cap={len(v)} TB {v.mean():+.2f} xau nhat {v.min():+.2f} so cap < -1: {(v<-1).sum()} tong thiet hai {v[v<0].sum():+.1f} tong loi {v[v>0].sum():+.1f}')
print()
for (n,nm),a in M.items():print(f'n={n} {nm:26s} {len(a)} dich TB {np.mean([np.mean(x) for x in a.values()]):.2f}')
print({t:[round(np.mean(M[32,k][t]),1) for k in ('T5','T5+4 truc nguon 0','T5+4 truc nguon 1','T5+4 truc, chon 1 nguon','T5+4 truc moi nguon')] for t in M[32,'T5']})
# (3)
R=list(csv.DictReader(open(G+'/o4_readout/by_task.csv')));SRC=json.load(open(G+'/o4_readout/design.json'))['sources']
rk=lambda v:np.argsort(np.argsort(v)).astype(float);sp=lambda a,b:np.corrcoef(rk(np.array(a)),rk(np.array(b)))[0,1]
print([ (r['task'],r['source'],round(float(r['L4']),1),round(float(r['linear']),1),round(float(r['base_head']),1)) for r in R])
