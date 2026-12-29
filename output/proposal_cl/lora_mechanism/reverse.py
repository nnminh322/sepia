"""Reverse initialization pilot, transpose/swap storage to keep the original optimizer's LR roles."""
from pilot import *
class Reverse(T5):
    def init(self,s):
        orig,zero=T5.init(self,s)
        mat=student('mnli' if self.arm=='otherB' else 'yelp',s)[1]
        x=np.array(mat).transpose(0,2,1).copy()
        x*=np.linalg.norm(np.array(orig),axis=(1,2),keepdims=True)/np.linalg.norm(x,axis=(1,2),keepdims=True)
        if self.arm=='randomB':
            rng=np.random.default_rng(9821+s)
            v=np.stack([z[:,rng.permutation(1024)]*rng.choice([-1.,1.],1024) for z in x]).astype('f')
            np.testing.assert_allclose(v@v.transpose(0,2,1),x@x.transpose(0,2,1),atol=2e-5)
            x=v
        return mx.array(x),zero
    def factors(self,p):
        if p is None:return {}
        return super().factors((p[1].swapaxes(1,2),p[0].swapaxes(1,2)))
if __name__=='__main__':
    ex.HERE=P
    m=Reverse();tok=Tokenizer.from_file(str(WORK/'t5/tokenizer.json'))
    start=time.time()
    for arm in ['B','randomB','otherB']:
        m.arm=arm
        for s in seeds:
            rec=ex.train(m,datasets['sst2'],None,s,arm,dict(weights=[0.]*128),digest(Path(__file__)))
            assert [r['idx'] for r in rec['steps']]==[r['idx'] for r in log('sst2',s)['steps']]
            u=mx.load(str(P/'weights'/f'{s}-{arm}.npz'))
            out=score(m,(u['A'],u['B']),'sst2',tok)
            save(P/'predictions'/f'{s}-{arm}.csv',out)
            print('END',arm,s,round(time.time()-start,1),sum(r['em'] for r in out),flush=True)
            mx.clear_cache()
