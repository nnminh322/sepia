from score import *
def analyze(d):
    rows,x=data(d)
    labels,y,tr,te=indices(rows,'seen')
    shots={v:np.array([i for i in te if rows[i]['view']==v]) for v in ('new','repeat')}
    coef={k:np.array([rows[i]['head']/rows[i]['length'] for i in ids])[:,None] for k,ids in shots.items()}
    for i,j in zip(*shots.values()):
        assert all(rows[i][field]==rows[j][field] for field in ['query','task','body_hash','head','frame','gold'])
    z=group(x['all24'][tr],y[tr])
    out=[]
    for ver,ix in shots.items():
        for w in shots:
            h=x['head24'][ix];b=x['body24'][ix]
            v=coef[w]*h+(1-coef[w])*b
            if ver==w:np.testing.assert_allclose(x['all24'][ix],v,atol=2e-5,rtol=1e-5)
            p=maha(z,v).argmax(1)
            ok=p==y[ix]
            out.append(dict(dataset=d,states=ver,ratio=w,alpha_mean=coef[w].mean(),n=len(ix),correct=sum(ok),
                               acc=100*ok.mean(),pair=100*np.mean(ok[::2]&ok[1::2])))
    save(d+'_mix',out)
    with np.load(W/f'{d}_prompt.npz') as f:
        assert f['tag']==sha((W/f'{d}.json').read_bytes())
        qp=f['x'].astype(float)
    results=[];detail=[];pred=[]
    for fit in ('seen','train_single'):
        _,_,tr,te=indices(rows,fit)
        s=maha(group(qp[tr],y[tr]),qp[te])
        a,b,c=pack(d,rows,labels,y,tr,te,fit,[('prompt24','maha',s)])
        results+=a;detail+=b;pred+=c
    save(d+'_prompt_results',results);save(d+'_prompt_pred',pred)
    lookup={(r['fit'],str(r['row'])):r['prompt24_maha'] for r in pred}
    counts=[];frames=[];rng=np.random.default_rng(912)
    saved=read(d+'_pred')
    for fit,v in [('seen',q) for q in ['seen','new','reverse','repeat','alias','single','single_alias']]+[('train_single','single'),('train_single','new'),('train_single','single_alias')]:
        items=[r for r in saved if r['view']==v and r['fit']==fit]
        for r in items:r['prompt24_maha']=lookup[fit,r['row']]
        frame=np.array([rows[int(q['row'])]['frame'] for q in items])
        assert np.all(frame[::2]==frame[1::2])
        acc={k:np.array([r[k]==r['gold'] for r in items],float) for k in ['instruction_tfidf','all0_maha','all24_maha','head24_maha','prompt24_maha']}
        for j in range(4):
            idx=frame==j
            frames.append(dict(dataset=d,fit=fit,view=v,frame=j,n=sum(idx),**{k:100*u[idx].mean() for k,u in acc.items()}))
        for key in ['all24_maha','prompt24_maha']:
            delta=100*(acc['head24_maha']-acc[key]).reshape(-1,2).mean(1)
            boot=np.zeros(10000)
            for j in range(4):
                a=delta[frame[::2]==j]
                boot+=rng.choice(a,(len(boot),len(a))).sum(1)/len(delta)
            low,high=np.percentile(boot,[2.5,97.5])
            counts.append(dict(dataset=d,fit=fit,view=v,contrast='head24_maha-minus-'+key,n_pairs=len(delta),difference=delta.mean(),low=low,high=high))
    save(d+'_frames',frames);save(d+'_intervals',counts)
if __name__=='__main__':
    for n in sys.argv[1:] or ['wnut','mams']:analyze(n)
