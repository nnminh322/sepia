"""Hinh hoc cua expert cu co ich cho task moi den dau? Kernel ridge tren bieu dien da dong bang, 14 task O4.
D,E: decoder/encoder T5 goc. S: decoder khi bat expert cu. Moi lua chon chi dung loi leave-one-out tren tap hoc.
Tham so: thu muc chua o4_readout/ va o4_direct/, tep enc.npz."""
import sys,json,numpy as np
from collections import defaultdict
G,EN=sys.argv[1:3];d=json.load(open(G+'/o4_direct/design.json'));src=json.load(open(G+'/o4_readout/design.json'))['sources'];E=np.load(EN)
SENT={'imdb','yelp','amazon','sst2'};Rg=np.logspace(-3,2,11);BE=[.25,.5,1,2,4]
def gram(x,tr,te):
    m=x[tr].mean(0);a=x[tr]-m;b=x[te]-m;s=(a**2).sum(1).mean();return a@a.T/s,b@a.T/s
def fit(K,Kt,Y):
    m=Y.mean(0);l,u=np.linalg.eigh(K);l=np.maximum(l,0);best=(9e9,)
    for r in Rg:
        H=(u*(l/(l+r)))@u.T+1/len(Y);e=((Y-H@Y)/(1-H.diagonal()[:,None]));v=(e**2).sum(1).mean()
        if v<best[0]:best=(v,Kt@(u@((u.T@(Y-m))/(l+r)[:,None]))+m)
    return best
def cen(K):return K-K.mean(0)-K.mean(1)[:,None]+K.mean()
def cka(a,b):a,b=cen(a),cen(b);return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
def knn(K,k=10):
    D=np.diag(K)[:,None]+np.diag(K)-2*K;np.fill_diagonal(D,9e9);return np.argsort(D,1)[:,:k]
def nc1(x,y):
    w=sum(((x[y==c]-x[y==c].mean(0))**2).sum() for c in set(y));return w/((x-x.mean(0))**2).sum()
acc=defaultdict(list);P=[];rng=np.random.default_rng(0)
for t in d['order'][1:]:
    r=d['tasks'][t]['rows'];lab=sorted({q['gold'] for q in r});y=np.array([lab.index(q['gold']) for q in r]);Yall=np.eye(len(lab))[y];te=np.arange(128,len(y))
    L=lambda n:np.load(f'{G}/o4_readout/features/{t}__{n}.npz')['h'].astype(float)
    D=L('base');En=E[t].astype(float);S={k:L(src[t][k]) for k in('old7','old43')}
    if src[t]['greedy7']!=src[t]['old7']:S['greedy7']=L(src[t]['greedy7'])
    for n in(16,32,64,128):
        for rep in range(1 if n==128 else 6):
            tr=np.arange(128) if n==128 else rng.permutation(128)[:n]
            Y=Yall[tr];hit=lambda f:100*(f[1].argmax(1)==y[te]).mean()
            kD,kE=gram(D,tr,te),gram(En,tr,te);kB=((kD[0]+kE[0])/2,(kD[1]+kE[1])/2)
            fb=min((fit(*k,Y) for k in(kD,kE,kB)),key=lambda q:q[0]);b=hit(fb);acc[t,n,'goc'].append(b)
            for c,x in S.items():
                kS=gram(x,tr,te);fs=fit(*kS,Y)
                mix=min([fb,fs]+[fit((kB[0]+q*kS[0])/(1+q),(kB[1]+q*kS[1])/(1+q),Y) for q in BE],key=lambda q:q[0])
                pick=min([fb,fs],key=lambda q:q[0])
                if c!='greedy7':
                    acc[t,n,'nguon'].append(hit(fs));acc[t,n,'chon1'].append(hit(pick));acc[t,n,'ghep'].append(hit(mix))
                if n==128:
                    yy=Y@Y.T;nS,nD=knn(kS[0]),knn(kD[0])
                    P.append(dict(t=t,c=c,loi=hit(mix)-b,loi_nguon=hit(fs)-b,
                      CKA_nguon_goc=cka(kS[0],kD[0]),lang_gieng_trung=np.mean([len(set(a)&set(b_))/10 for a,b_ in zip(nS,nD)]),
                      hop_nhan_nguon=cka(kS[0],yy),hop_nhan_tang=cka(kS[0],yy)-max(cka(kD[0],yy),cka(kE[0],yy)),
                      lang_gieng_cung_nhan_tang=(y[nS]==y[:128,None]).mean()-max((y[k]==y[:128,None]).mean() for k in(nD,knn(kE[0]))),
                      co_lop_nguon=-nc1(x[:128],y[:128]),LOO_giam=(fb[0]-fs[0])/fb[0]))
T=d['order'][1:]
for name,g in(('14 task',T),('10 task ngoai cam xuc',[t for t in T if t not in SENT])):
    print(name);print('n','goc','nguon','chon1','ghep','ghep-goc [khoang 95% theo task]',sep='\t')
    for n in(16,32,64,128):
        M={k:np.array([np.mean(acc[t,n,k]) for t in g]) for k in('goc','nguon','chon1','ghep')};q=M['ghep']-M['goc'];bs=[q[rng.integers(0,len(q),len(q))].mean() for _ in range(5000)]
        print(n,*[f'{M[k].mean():.2f}' for k in M],f'{q.mean():+.2f} [{np.percentile(bs,2.5):+.2f}, {np.percentile(bs,97.5):+.2f}]',sep='\t')
print('\nTung task, n=128 (ghep-goc; n=16)');[print(t,f"{np.mean(acc[t,128,'goc']):.1f}",f"{np.mean(acc[t,128,'nguon']):.1f}",f"{np.mean(acc[t,128,'ghep']):.1f}",f"{np.mean(acc[t,16,'ghep'])-np.mean(acc[t,16,'goc']):+.1f}",sep='\t') for t in T]
rk=lambda v:np.argsort(np.argsort(v)).astype(float)
def sp(a,b):return np.corrcoef(rk(a),rk(b))[0,1]
print(f'\nDu bao loi ich tu tap hoc, {len(P)} cap: Spearman voi (nguon - goc), khoang boot theo task; ngoai cam xuc')
for k in list(P[0])[4:]:
    a=np.array([p[k] for p in P]);z=np.array([p['loi_nguon'] for p in P]);tt=np.array([p['t'] for p in P]);bs=[]
    for _ in range(1000):
        i=np.concatenate([np.flatnonzero(tt==u) for u in rng.choice(T,len(T))]);bs.append(sp(a[i],z[i]))
    m=np.array([u not in SENT for u in tt]);print(f'{k:28s}{sp(a,z):+.2f} [{np.nanpercentile(bs,2.5):+.2f}, {np.nanpercentile(bs,97.5):+.2f}]  {sp(a[m],z[m]):+.2f}')
print('CKA nguon-goc theo cap:',{(p['t'],p['c']):round(p['CKA_nguon_goc'],2) for p in P})
