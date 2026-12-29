import numpy as np,csv,glob,os
exec(open('geo.py').read().split("lin={}")[0])
def pcs(h):
    Xc=h-h.mean(0);U,s,Vt=np.linalg.svd(Xc,full_matrices=False);return Xc,U*s,s**2
def k50(h,y):
    Xc,Z,ev=pcs(h)
    b=np.zeros(Z.shape[1])
    for c in np.unique(y):b+=(y==c).sum()*Z[y==c].mean(0)**2
    nb=np.zeros_like(b)
    for _ in range(50):
        yy=rng.permutation(y)
        for c in np.unique(yy):nb+=(yy==c).sum()*Z[yy==c].mean(0)**2/50
    ex=np.clip(b-nb,0,None)   # between-class energy above permutation null, per PC
    cb=np.cumsum(ex)/max(ex.sum(),1e-12);cv=np.cumsum(ev)/ev.sum()
    return int(np.searchsorted(cb,0.5)+1),int(np.searchsorted(cv,0.5)+1),float(ex[:1].sum()/max(ex.sum(),1e-12)),float(ev[0]/ev.sum()),float(ex.sum()/ev.sum())
def rm(h,k=1):
    Xc=h-h.mean(0);U,s,Vt=np.linalg.svd(Xc,full_matrices=False);return Xc-(Xc@Vt[:k].T)@Vt[:k]
def zs(h):
    Xc=h-h.mean(0);return Xc/(Xc.std(0)+1e-8)
rows=[]
for f in sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{R}/features/*.npz')):
    task,src=f.split('__')
    if task=='mnli':continue
    h,y,idx,labs=load(task,src)
    a=k50(h,y)
    rows.append((task,src,*a,proto(h,y,5,200)[0],proto(rm(h,1),y,5,200)[0],proto(rm(h,3),y,5,200)[0],proto(zs(h),y,5,200)[0]))
print('task src k50_class k50_var class_in_pc1 var_in_pc1 excess_eta p5 p5_rm1 p5_rm3 p5_z')
for r in rows:print(r[0],r[1],r[2],r[3],*[f'{v:.3f}' for v in r[4:7]],*[f'{v:.1f}' for v in r[7:]])
