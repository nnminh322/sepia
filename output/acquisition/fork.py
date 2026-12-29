"""Post-hoc ablation of availability of Yelp given an earlier IMDb donor."""
from study import *
def main():
    ref={(r['task'],int(r['seed'])):r for r in records(P/'results.csv') if r['head']=='softmax'}
    out=[]
    for t in ['amazon','sst2']:
        assert v.ORDER.index('imdb')<v.ORDER.index('yelp')<v.ORDER.index(t)
        for si,s in enumerate(seeds):
            x=load(C/'acquisition_imdb'/f'{t}_{s}.npz')
            assert x['sha']==v.check_student('imdb',s) and x['source']=='imdb'
            h=load(R/'heads'/f'{t}__base.npz')
            rows=v.D['tasks'][t]['rows']
            assert np.array_equal(x['idx'],[a['index'] for a in rows])
            y=np.array([list(h['labels']).index(a['gold']) for a in rows])
            z=np.zeros((len(y),len(h['labels'])))
            r=ref[t,s]
            assert r['source_id']=='yelp'
            outrow=dict(task=t,seed=s)
            scores={k:(float(r[k+'_loss']),float(r[k])) for k in ['D','E','S_D','S_E']}
            for k in ['d','e']:
                feat=x[k].astype(float)
                w,cv,j,_=train(feat[:128],z[:128],y[:128],h['folds'][si],plan['grid'])
                acc=100*np.mean(logits(feat[128:],z[128:],w).argmax(1)==y[128:])
                scores['I_'+k.upper()]=(cv[j],acc)
            for k,(loss,acc) in scores.items():
                outrow[k+'_loss']=loss
                outrow[k]=acc
            for key,options in zip(['B','BI','BY','BIY'],['','I','S','IS']):
                names=['D','E']+[i+'_'+d for i in options for d in ('D','E')]
                pick=min(names,key=lambda k:scores[k][0])
                outrow[key+'_choice']=pick
                outrow[key]=scores[pick][1]
            assert outrow['B']==float(r['base']) and outrow['BY']==float(r['both'])
            outrow['marginal_yelp']=outrow['BIY']-outrow['BI']
            out.append(outrow)
        print(t,{k:round(np.mean([a[k] for a in out[-3:]]),3) for k in ['B','BI','BY','BIY','marginal_yelp']})
    write('fork',out)
if __name__=='__main__':main()
