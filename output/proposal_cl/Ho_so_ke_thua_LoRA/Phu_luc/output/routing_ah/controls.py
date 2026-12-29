"""Post-hoc checks on FewRel. Query markers, preserve label roles and fit a joint classifier."""
from fixed import *
def run(mode):
    start=time.time()
    d=dict(np.load(Z/'few.npz'));base=d.pop('z')[0].astype(float)
    if mode=='marker':x=np.load(Z/'marker.npz')['marker']
    else:x=np.load(Z/'pair.npy',mmap_mode='r')
    if mode=='diff':x=x[:,:1024]-x[:,1024:]
    for r in range(5):
        s=Stream('few',d,r);s.heads(base);log=Log(s)
        a=Stats()
        for j,p in enumerate(s.parts):
            a.update(x[p],s.y[p]%s.b,s.b)
            if mode!='jpair':log.add('Mark' if mode=='marker' else 'Diff',j,a.score(x[s.i]))
        if mode=='jpair':
            sc=joint(x[s.train],s.y[s.train],x[s.i],a.cov())
            log.add('JPair',s.t-1,sc)
            save(f'jpair_few{r}.csv',log.rows)
            np.savez_compressed(OUT/f'jpair_few{r}.npz',idx=s.i,truth=s.v,forced=s.head,order=s.order,**log.preds)
        else:log.write(mode)
        print(mode,r,round(time.time()-start,1),log.rows[-1])
if __name__=='__main__':
    for mode in sys.argv[1:]:run(mode)
