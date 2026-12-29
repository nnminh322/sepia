from scoring import *
def extra():
    out=[];counts=[];pp=[]
    for d in datasets:
        rows=load(d);l,y,tr,te=sets(d,rows,7)
        for j,t in enumerate(l):
            a=[rows[i] for i in te if y[i]==j]
            counts.append(dict(dataset=d,label=t,index=j,n=len(a),t5cut=sum(q['cut'] for q in a),minicut=sum(q['bcut'] for q in a),
                unknown_t5=100*sum(q['unk'] for q in a)/sum(q['nt'] for q in a),unknown_mini=100*sum(q['unk_b'] for q in a)/sum(q['nb'] for q in a)))
        if d not in ('sgd','quail'):continue
        for b in ['mini','t5']:
            x=load_features(d,b)
            last='24' if b=='t5' else '6'
            share=np.array([r['qt']/r['nt'] if b=='t5' else r['qb']/r['nb'] for r in rows])
            u=x['query'+last];f=x['full'+last]
            other=(f-share[:,None]*u)/(1-share[:,None])
            for seed in seeds:
                l,y,tr,te=sets(d,rows,seed)
                m,r=summary(f[tr].reshape(len(l),-1,f.shape[1]))
                cov,_=oas(r,assume_centered=True)
                w=solve(cov,m.T,assume_a='pos')
                bias=.5*(m*w.T).sum(1)
                predictions={}
                for odds in [0.5,1.,2.,4.]:
                    a=share[te,None]*odds/(1-share[te,None]+share[te,None]*odds)
                    z=a*u[te]+(1-a)*other[te]
                    if odds==1:np.testing.assert_allclose(z,f[te],atol=1e-6)
                    p=(z@w-bias).argmax(1);predictions['weight_'+str(odds)]=p
                    out.append(dict(dataset=d,encoder=b,seed=seed,odds=odds,avg_share=a.mean(),acc=100*np.mean(p==y[te])))
                pp.extend(dict(dataset=d,encoder=b,seed=seed,row=i,gold=y[i],**{k:p[j] for k,p in predictions.items()}) for j,i in enumerate(te))
    save('sensitivity',out);save('sensitivity_pred',pp);save('labels',counts)
if __name__=='__main__':extra()
