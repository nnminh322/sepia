from encode import *
def main():
    model=T5()
    for d in ['wnut','mams']:
        raw=(W/f'{d}.json').read_bytes()
        rows=json.loads(raw)
        items=list(dict.fromkeys(tuple(r['ids'][:r['head']]+[1]) for r in rows))
        index={q:j for j,q in enumerate(items)}
        out=np.empty((len(items),1024),np.float32)
        for start in range(0,len(items),64):
            g=items[start:start+64];a=np.zeros((len(g),max(map(len,g))),np.int32)
            for j,q in enumerate(g):a[j,:len(q)]=q
            ids=mx.array(a)
            h,_=model.encode(ids,{})
            mask=(ids!=0).astype(mx.float32)[:,:,None]
            out[start:start+len(g)]=np.array((h.astype(mx.float32)*mask).sum(1)/mask.sum(1))
        print(d,len(items),flush=True)
        v=out[[index[tuple(r['ids'][:r['head']]+[1])] for r in rows]]
        np.savez(W/f'{d}_prompt.npz',tag=sha(raw),x=v)
if __name__=='__main__':main()
