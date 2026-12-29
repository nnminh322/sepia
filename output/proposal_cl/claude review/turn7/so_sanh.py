"""Do do nao nhan ra cung task, va do do nao du bao expert cu dung duoc cho task moi? Tham so: thu muc m_*.npz, matrix.csv, thu muc trong so, ten_module.json"""
import sys,csv,json,numpy as np
D,M,W,TM=sys.argv[1:5];O=['mnli','cb','wic','copa','qqp','boolq','rte','imdb','yelp','amazon','sst2','dbpedia','agnews','multirc','yahoo']
Z={s:np.load(f'{D}/m_{s}.npz') for s in('27','47')};g0=np.load(f'{D}/m_goc.npz');tk=Z['27']['task'];corner=np.repeat(tk,4)
FAM=[{'mnli','cb','rte'},{'imdb','yelp','amazon','sst2'},{'boolq','multirc'}];rel=lambda a,b:any(a in f and b in f for f in FAM)
def msa(G,Q,m=slice(None)):
    l=np.linalg.eigvals(np.linalg.solve(Q[m],G[m])).real;return 1-(1-np.sqrt(np.clip(l.min(1)/l.max(1),0,1))).mean()
def cka(x,y):
    x=x-x.mean(0);y=y-y.mean(0);return ((x@x.T)*(y@y.T)).sum()/np.linalg.norm(x@x.T)/np.linalg.norm(y@y.T)
n=len(O);S={k:np.zeros((n,n)) for k in('MSA trung binh token','MSA tung token','CKA bieu dien','CKA phan thay doi','cosine trong so')}
H0=g0['None|H'];nm=[i for i,x in enumerate(json.load(open(TM))) if x.startswith('encoder')]
w={(s,t):(lambda z:(z['B'][nm].astype(float),z['A'][nm].astype(float)))(np.load(f'{W}/{s}-{t}.npz')) for s in Z for t in O}
def ip(p,q):return ((p[0].swapaxes(1,2)@q[0])*(p[1]@q[1].swapaxes(1,2))).sum((1,2))
for i,a in enumerate(O):
    for j,b in enumerate(O):
        x,y=Z['27'],Z['47'];hx,hy=x[a+'|H'],y[b+'|H']
        S['MSA trung binh token'][i,j]=msa(x[a+'|g1'],y[b+'|g1']);S['MSA tung token'][i,j]=msa(x[a+'|g2'],y[b+'|g2'])
        S['CKA bieu dien'][i,j]=cka(hx,hy);S['CKA phan thay doi'][i,j]=cka(hx-H0,hy-H0)
        p,q=w['27',a],w['47',b];S['cosine trong so'][i,j]=(ip(p,q)/np.sqrt(ip(p,p)*ip(q,q))).mean()
F={(r['target'],r['source']):(float(r['forced']),-float(r['cal_nll']),float(r['cal_forced'])) for r in csv.DictReader(open(M))}
rk=lambda v:np.argsort(np.argsort(v)).astype(float)
def sp(a,b):a,b=rk(np.array(a)),rk(np.array(b));return np.corrcoef(a,b)[0,1]
rng=np.random.default_rng(0)
print('do do','cung task','cung ho','khac ho','nhan dung task (30 lan)','AUC cung ho/khac ho','tuong quan trong tung dich [95%]','muc dung cua nguon duoc chon',sep='\t')
E1=[(i,j) for i in range(n) for j in range(n) if i!=j]
def bao(T):
    r=[];c=[]
    for j,t in enumerate(O):
        if j<3:continue
        y=[F[t,O[i]][0] for i in range(j)];x=T[:j,j];r.append(sp(x,y));c.append(y[int(np.argmax(x))])
    b=[np.mean(rng.choice(r,len(r))) for _ in range(4000)];return f'{np.mean(r):+.2f} [{np.percentile(b,2.5):+.2f}, {np.percentile(b,97.5):+.2f}]',np.mean(c)
for k,s in S.items():
    d=np.diag(s);R=[s[i,j] for i,j in E1 if rel(O[i],O[j])];U=[s[i,j] for i,j in E1 if not rel(O[i],O[j])]
    top=(s.argmax(1)==np.arange(n)).sum()+(s.argmax(0)==np.arange(n)).sum();auc=np.mean([(x>y)+.5*(x==y) for x in R for y in U]);t,c=bao((s+s.T)/2)
    print(k,f'{d.mean():.3f}',f'{np.mean(R):.3f}',f'{np.mean(U):.3f}',top,f'{auc:.2f}',t,f'{c:.2f}',sep='\t')
nl=np.full((n,n),-9.);cf=nl.copy()
for (t,s),v in F.items():
    if s in O and t in O:nl[O.index(s),O.index(t)]=v[1];cf[O.index(s),O.index(t)]=v[2]
for k,s in(('loi do tren 32 cau (nll)',nl),('do dung tren 32 cau',cf)):t,c=bao(s);print(k,*['']*5,t,f'{c:.2f}',sep='\t')
print('chon ngau nhien',np.mean([np.mean([F[t,O[i]][0] for i in range(j)]) for j,t in enumerate(O) if j>=3]).round(2),'tot nhat co the',np.mean([max(F[t,O[i]][0] for i in range(j)) for j,t in enumerate(O) if j>=3]).round(2))
g=g0;print('MSA voi T5 goc:',{t:round(float(msa(Z['27'][t+'|g1'],g['None|g1'])),2) for t in O})
