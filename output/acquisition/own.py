"""Evaluate re-readout on the observable Yelp source with the same head class.
Only test EM evaluates the full model out of sample. A fold's labels have
already been used inside the source LoRA, even when withheld from the head.
"""
from study import *
def main():
    ref={(r['task'],int(r['seed'])):r for r in records(P/'results.csv') if r['head']=='softmax'}
    prior={(r['task'],int(r['seed'])):r for r in records(A/'matched.csv')}
    t='yelp'
    h=load(R/'heads'/f'{t}__base.npz')
    rows=v.D['tasks'][t]['rows']
    y=np.array([list(h['labels']).index(a['gold']) for a in rows])
    z=np.zeros((len(y),len(h['labels'])))
    out=[]
    for si,s in enumerate(seeds):
        x=load(C/'acquisition_own_yelp'/f'{t}_{s}.npz')
        assert x['sha']==v.check_student(t,s) and x['source']==t
        assert np.array_equal(x['idx'],[a['index'] for a in rows])
        r=ref[t,s]
        assert r['source_id']=='imdb'
        q=dict(seed=s,base=float(r['base']),use_imdb=float(r['both']),own_forced=float(prior[t,s]['lora']))
        scores={}
        for k in ['d','e']:
            feat=x[k].astype(float)
            w,cv,j,_=train(feat[:128],z[:128],y[:128],h['folds'][si],plan['grid'])
            q['own_'+k]=100*np.mean(logits(feat[128:],z[128:],w).argmax(1)==y[128:])
            scores[k]=cv[j]
        q['own_head']=q['own_'+min(scores,key=scores.get)]
        q['own_head_oracle']=max(q['own_d'],q['own_e'])
        out.append(q)
    write('own',out)
    print({k:round(np.mean([r[k] for r in out]),3) for k in out[0] if k!='seed'})
if __name__=='__main__': main()
