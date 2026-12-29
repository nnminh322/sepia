"""Frozen first decoder state and frozen sequence scores, same head as o4_readout with variable support."""
from engine import *
import warnings
sys.path.insert(0,str(O/'o4_readout'))
import train_heads as th
grid=read(O/'o4_readout/design.json')['grid']
def fit(x,off,y,s):
    cv=np.empty((len(grid),len(y)))
    cv[0]=th.nll(off,y)
    folds=np.full(len(y),-1)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='The least populated class .*',category=UserWarning)
        for f,(i,v) in enumerate(th.StratifiedKFold(3,shuffle=True,random_state=s).split(x,y)):
            folds[v]=f
            a,trans=th.project(x[i])
            for j,pen in enumerate(grid[1:],1):
                w,err=th.solve(a,trans,off[i],y[i],pen)
                cv[j,v]=th.nll(th.logits(x[v],off[v],w),y[v])
    assert (folds>=0).all() and np.isfinite(cv).all()
    mean=cv.mean(1);sel=int(mean.argmin())
    if sel:w,_=th.solve(*th.project(x),off,y,grid[sel])
    else:w=np.zeros((x.shape[1]+1,off.shape[1]))
    return w,mean,sel,folds
def validate():
    # Cross-check the variable-N implementation against the published local 128-shot routine.
    with np.load(O/'o4_readout/features/amazon__yelp.npz') as a:
        x,o=th.features(a,'residual')
        y=np.array([list(a['labels']).index(r['gold']) for r in datasets['amazon'][:128]])
        w,mu,sel,f=fit(x[:128],o[:128],y,7)
        ref=th.train(x[:128],o[:128],y,th.folds_for(y,7),grid)
        assert sel==ref[2]
        for a,b in zip([w,mu],[ref[0],ref[1]]):np.testing.assert_allclose(a,b,atol=1e-7)
        print('O4 head cross-check ok',sel)
def build(kind='related'):
    rec=[];tag='' if kind=='related' else kind+'-'
    for t in SRC:
        for s in SEEDS:
            test=P/'pred'/f'direct-{t}-{s}-{kind}.npz'
            if not test.exists():
                if '--partial' in sys.argv:continue
                raise FileNotFoundError(test)
            h=np.load(Z/f'{tag}testh-{t}-{s}.npy').astype(float)
            with np.load(test) as a:
                o=a['scores'].astype(float)
                fields=dict(y=a['y'],idx=a['idx'])
            for draw in DRAWS:
                with np.load(Z/f'{tag}features-{t}-{s}-{draw}.npz') as a:
                    assert list(a['idx'])==[q['index'] for q in trainset[t][draw]]
                    for n in N:
                        out=fields.copy()
                        for var in ['head','linear','scores']:
                            y=a['y'][:n];x=a['scores' if var=='scores' else 'h'][:n].astype(float)
                            offset=a['scores'][:n].astype(float)*int(var!='linear')
                            w,mu,sel,f=fit(x,offset,y,s)
                            z=th.logits(o if var=='scores' else h,o*int(var!='linear'),w)
                            out[var]=z.argmax(1);out[var+'_z']=z;out['folds']=f
                            rec.append(dict(t=t,s=s,draw=draw,n=n,kind=kind,variant=var,choice=sel,penalty=grid[sel],nll=mu[sel],losses=json.dumps(mu.tolist())))
                        atomic_npz(P/'pred'/f'{tag}head-{t}-{draw}-{s}-{n}.npz',**out)
            print('HEAD',t,s,kind,flush=True)
    if rec:save(P/f'{tag}fits.csv',rec)
if __name__=='__main__':
    validate()
    if '--validate' not in sys.argv:build('base' if '--base' in sys.argv else 'related')
