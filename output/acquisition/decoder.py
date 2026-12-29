"""Exploratory fixed-decoder comparison of IMDb and Yelp, conditional on the existing train set."""
from study import *
def main():
    fork={(r['task'],int(r['seed'])):r for r in records(P/'fork.csv')}
    own={int(r['seed']):r for r in records(P/'own.csv')}
    main={(r['task'],int(r['seed'])):r for r in records(P/'results.csv') if r['head']=='softmax'}
    rng=np.random.default_rng(47878)
    weights=rng.multinomial(3,[1/3]*3,size=10000)/3
    out=[]
    for t in ['yelp','amazon','sst2']:
        rows=v.D['tasks'][t]['rows']
        h=load(R/'heads'/f'{t}__base.npz')
        y=np.array([list(h['labels']).index(a['gold']) for a in rows])
        z=np.zeros((len(y),len(h['labels'])))
        pairs=[]
        for si,s in enumerate(seeds):
            paths=['acquisition','acquisition_own_yelp'] if t=='yelp' else ['acquisition_imdb','acquisition']
            ref=[main[t,s]['S_D'],own[s]['own_d']] if t=='yelp' else [fork[t,s]['I_D'],fork[t,s]['S_D']]
            preds=[]
            for src,cache,score in zip(['imdb','yelp'],paths,ref):
                x=load(C/cache/f'{t}_{s}.npz')
                assert x['sha']==v.check_student(src,s) and x['source']==src
                assert np.array_equal(x['idx'],[a['index'] for a in rows])
                feat=x['d'].astype(float)
                w,cv,j,_=train(feat[:128],z[:128],y[:128],h['folds'][si],plan['grid'])
                p=logits(feat[128:],z[128:],w).argmax(1)==y[128:]
                assert np.isclose(100*np.mean(p),float(score))
                preds.append(p)
            pairs.append(preds)
        a=np.array(pairs,dtype=float)*100
        d=a[:,1]-a[:,0];n=d.shape[1]
        draws=rng.multinomial(n,[1/n]*n,size=10000)/n
        lo,hi=np.percentile(((draws@d.T)*weights).sum(1),[2.5,97.5])
        out.append(dict(task=t,imdb=a[:,0].mean(),yelp=a[:,1].mean(),delta=d.mean(),lo=lo,hi=hi,**{f'delta_{s}':x for s,x in zip(seeds,d.mean(1))}))
    write('decoder',out)
if __name__=='__main__':main()
