"""Additional FewRel baseline. Preserve subject/object order rather than averaging them."""
from fixed import *
from encode import rows,Tokenizer,WORK
def build(d):
    tok=Tokenizer.from_file(str(WORK/'t5/tokenizer.json'));tok.no_truncation()
    h=np.memmap(Z/'few.bin',dtype='float16',mode='r').reshape(-1,1024)
    m=[tok.token_to_id(f'<extra_id_{k}>') for k in range(4)]
    z=np.empty((len(d['y']),2048),'f')
    marker=np.empty((len(z),1024),'f');positions=np.empty((len(z),4),int)
    for i,(text,_,_) in enumerate(rows('few')[0]):
        ids=tok.encode(text,add_special_tokens=False).ids+[1]
        assert len(ids)==d['length'][i]
        a,b,c,e=[ids.index(k) for k in m]
        p=d['pos'][i]
        positions[i]=[a,b,c,e]
        marker[i]=h[p+positions[i]].mean(0,dtype='f')
        z[i]=np.r_[h[p+a+1:p+b].mean(0,dtype='f'),h[p+c+1:p+e].mean(0,dtype='f')]
    np.testing.assert_allclose(z.reshape(-1,2,1024).mean(1),d['z'][2],atol=1e-6)
    np.savez(Z/'marker.npz',marker=marker,positions=positions)
    np.save(Z/'pair.npy',z)
    return z
if __name__=='__main__':
    start=time.time()
    d=dict(np.load(Z/'few.npz'));x=build(d)
    print('ordered features',time.time()-start)
    base=d.pop('z')[0].astype(float)
    for r in range(5):
        s=Stream('few',d,r);s.heads(base);log=Log(s)
        a=Stats()
        for j,p in enumerate(s.parts):
            a.update(x[p],s.y[p]%s.b,s.b)
            sc=a.score(x[s.i])
            log.add('Pair',j,sc)
        np.save(Z/f'pair_scores{r}.npy',sc)
        log.write('pair')
        print(r,round(time.time()-start,1),log.rows[-1])
