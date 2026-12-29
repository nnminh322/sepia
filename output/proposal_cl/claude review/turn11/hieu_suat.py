"""(1) Label efficiency: source at few labels vs T5 at many. (2) Conservation test: cost of k irrelevant axes vs cost of losing k labels."""
import sys,os;HERE=os.path.dirname(os.path.abspath(__file__));ROOT=sys.argv[1] if len(sys.argv)>1 else os.path.join(HERE,"..","..","..");sys.argv=[sys.argv[0],ROOT,"0"]
s=open(os.path.join(HERE,"..","turn10","tien_cuu.py")).read();exec(s[:s.index("files=sorted")])
import glob,os
from collections import defaultdict
files=sorted(os.path.basename(f)[:-4] for f in glob.glob(G+'/o4_readout/features/*.npz'))
nz=lambda F:F/np.sqrt((F[:128]**2).sum(1).mean());FAM={'sent':['imdb','yelp','amazon','sst2']}
SRC=json.load(open(G+'/o4_readout/design.json'))
E1=defaultdict(lambda:defaultdict(list));E2=defaultdict(list)
T=sorted({f.split('__')[0] for f in files}-{'mnli'})
for t in T:
    y,k=lab(t);te=np.arange(128,len(y));L=lambda s:np.load(f'{G}/o4_readout/features/{t}__{s}.npz')['h'].astype(float)
    B=nz(pca(L('base'))[0]);srcs=[f.split('__')[1] for f in files if f.startswith(t+'__') and not f.endswith('base')]
    S={s:pca(L(s))[0] for s in srcs}
    acc=lambda F,tr:100*(fit(F,tr,y,k)[2](F[te]).argmax(1)==y[te]).mean()
    for n in(8,16,32,64,128):
        for rep in range(20 if n<128 else 1):
            rng=np.random.default_rng([rep,n]);tr=draw(y,n,k,rng) if n<128 else np.arange(128)
            E1[t,'T5'][n].append(acc(B,tr))
            for s in srcs:E1[t,s][n].append(acc(nz(S[s]),tr))
            if n in(16,32,64):
                b0=acc(B,tr)
                for kk in(4,8):
                    tr2=tr[rng.permutation(n)[:n-kk]];E2[n,kk,'bot k nhan'].append(acc(B,tr2)-b0)
                    R=rng.standard_normal((B.shape[0],kk));E2[n,kk,'k truc nhieu'].append(acc(np.c_[B,nz(R)],tr)-b0)
                    for s in srcs:
                        Q=nz(S[s][:,:kk]);g=acc(np.c_[B,Q],tr)-b0;E2[n,kk,'k truc nguon (moi cap)'].append(g)
m=lambda a:np.mean(a)
print('target source | T5@8 16 32 64 128 | src@8 16 32 64 128')
for (t,s),d in E1.items():
    if s=='T5':continue
    print(f'{t:8s} {s:10s} | '+' '.join(f'{m(E1[t,"T5"][n]):5.1f}' for n in(8,16,32,64,128))+' | '+' '.join(f'{m(d[n]):5.1f}' for n in(8,16,32,64,128)))
print()
for key in sorted(E2):
    a=np.array(E2[key]);print(key,f'TB {a.mean():+.2f}  p10 {np.percentile(a,10):+.2f}  min {a.min():+.2f}  N={len(a)}')
