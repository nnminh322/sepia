import numpy as np,csv,glob,os,sys,json
from math import erfc,sqrt
HERE=os.path.dirname(os.path.abspath(__file__));R=os.path.join(HERE,'..','..','..','o4_readout')
FAM=[{'mnli','cb','rte'},{'imdb','yelp','amazon','sst2'},{'boolq','multirc'}]
rel=lambda a,b:any(a in f and b in f for f in FAM)
H=lambda s:0.5*erfc(s/sqrt(2))
rng=np.random.default_rng(0)
def gold(task,src):
    g={}
    for r in csv.DictReader(open(f'{R}/detail/{task}__{src}.csv')):
        g[int(r['index'])]=r['gold']
    return g
def load(task,src):
    z=np.load(f'{R}/features/{task}__{src}.npz');h=z['h'][128:].astype('f8');idx=z['idx'][128:]
    g=gold(task,src);labs=sorted(set(g.values()));y=np.array([labs.index(g[int(i)]) for i in idx])
    return h,y,idx,labs
def geom(h,y,m=5):
    cls=[c for c in np.unique(y) if (y==c).sum()>=6]
    st={}
    for c in cls:
        X=h[y==c];mu=X.mean(0);Xc=X-mu;n=len(X)
        s=np.linalg.svd(Xc,compute_uv=False)**2/(n-1)
        st[c]=(mu,Xc/np.sqrt(n-1),s.sum(),s.sum()**2/(s**2).sum())
    sig=[];bias=[];D=[];ova=[];ovb=[];snr=[]
    for a in cls:
        for b in cls:
            if a==b:continue
            mua,Xa,Ra,Da=st[a];mub,Xb,Rb,Db=st[b]
            d=(mua-mub)/np.sqrt(Ra)
            s=d@d;bi=Rb/Ra-1;oa=((Xa@d)**2).sum()/Ra;ob=((Xb@d)**2).sum()/Ra
            sig.append(s);bias.append(bi);D.append(Da);ova.append(oa);ovb.append(ob)
            snr.append(0.5*(s+bi/m)/np.sqrt(1/(Da*m)+ob/m+oa))
    err=np.mean([H(v) for v in snr])
    return dict(signal=np.exp(np.mean(np.log(sig))),D=np.exp(np.mean(np.log(D))),ov=np.exp(np.mean(np.log(ova))),R2=np.mean([st[c][2] for c in cls]),pred_err2=err,snr=np.median(snr))
def proto(h,y,m,T=400):
    cls=[c for c in np.unique(y) if (y==c).sum()>=m+2]
    keep=np.isin(y,cls);h=h[keep];y=y[keep];acc=[]
    ix={c:np.where(y==c)[0] for c in cls}
    for _ in range(T):
        tr=np.concatenate([rng.choice(ix[c],m,replace=False) for c in cls])
        P=np.stack([h[tr[i*m:(i+1)*m]].mean(0) for i in range(len(cls))])
        te=np.setdiff1d(np.arange(len(y)),tr)
        d=((h[te]**2).sum(1)[:,None]-2*h[te]@P.T+(P**2).sum(1)[None])
        acc.append((np.array(cls)[d.argmin(1)]==y[te]).mean())
    return 100*np.mean(acc),len(cls)
def eta(X,y):
    Xc=X-X.mean(0);tot=(Xc**2).sum()
    def e(yy):
        return sum((yy==c).sum()*((Xc[yy==c].mean(0))**2).sum() for c in np.unique(yy))/tot
    null=np.mean([e(rng.permutation(y)) for _ in range(100)])
    return e(y),null
def pr(X):
    s=np.linalg.svd(X-X.mean(0),compute_uv=False)**2;return s.sum()**2/(s**2).sum()
lin={}
for r in csv.DictReader(open(f'{R}/fits.csv')):
    if r['variant']=='linear':lin.setdefault((r['task'],r['source']),[]).append(float(r['test_em']))
lin={k:np.mean(v) for k,v in lin.items()}
files=sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{R}/features/*.npz'))
out=[]
base={}
for f in files:
    task,src=f.split('__')
    if src!='base':continue
    h,y,idx,labs=load(task,'base');base[task]=(h,y,idx)
    g=geom(h,y);p1,k=proto(h,y,1);p5,_=proto(h,y,5);e,n0=eta(h,y)
    out.append(dict(task=task,src='base',rel='',K=len(labs),n=len(y),p1=p1,p5=p5,lin=lin.get((task,'base'),np.nan),eta=e,eta_null=n0,prh=pr(h),**g))
for f in files:
    task,src=f.split('__')
    if src=='base' or task not in base:continue
    h,y,idx,labs=load(task,src);hb,yb,ib=base[task];assert (idx==ib).all() and (y==yb).all()
    g=geom(h,y);p1,k=proto(h,y,1);p5,_=proto(h,y,5);e,n0=eta(h,y)
    d=h-hb;ed,nd=eta(d,y)
    out.append(dict(task=task,src=src,rel=int(rel(task,src.split('_')[0])),K=len(labs),n=len(y),p1=p1,p5=p5,lin=lin.get((task,src),np.nan),eta=e,eta_null=n0,prh=pr(h),**g,
        d_rel=np.sqrt(((d-d.mean(0))**2).sum()/((hb-hb.mean(0))**2).sum()),d_eta=ed,d_eta_null=nd,d_pr=pr(d),d_mean=np.sqrt((d.mean(0)**2).sum()/((d**2).sum()/len(d)))))
keys=['task','src','rel','K','n','p1','p5','lin','pred_err2','snr','signal','D','ov','R2','eta','eta_null','prh','d_rel','d_eta','d_eta_null','d_pr','d_mean']
w=csv.DictWriter(open(os.path.join(HERE,'ket_qua_hinh_hoc_lop.csv'),'w'),keys);w.writeheader()
for r in out:w.writerow({k:(f'{r[k]:.4g}' if isinstance(r.get(k),float) else r.get(k,'')) for k in keys})
print(open(os.path.join(HERE,'ket_qua_hinh_hoc_lop.csv')).read())
