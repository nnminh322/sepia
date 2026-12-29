from study import *
def main():
    rows=records(P/'results.csv')
    assert len(rows)==3*14*4
    correctness=load(P/'correct.npz')
    direct={r['task']:r for r in records(A/'control_tasks.csv')}
    macro=[];detail=[];budget=[];rng=np.random.default_rng(65012)
    N=10000;seed_weights=rng.multinomial(3,[1/3]*3,size=N)/3.
    for head,n in [('softmax',128),('ridge',32),('ridge',64),('ridge',128)]:
        test=[]
        for t in tasks:
            group=[r for r in rows if r['task']==t and r['head']==head and int(r['n'])==n]
            assert [int(r['seed']) for r in group]==seeds
            item=dict(head=head,n=n,task=t,src=group[0]['source_id'])
            for k in ['D','E','S_D','S_E','base','src','both','base_oracle','both_oracle','L7','L43','old7','old43']:
                item['source_only' if k=='src' else k]=np.mean([float(r[k]) for r in group]) if group[0][k] else ''
            item['delta']=item['both']-item['base']
            item['source_chosen']=sum(r['both_pick'].startswith('S_') for r in group)
            if head=='softmax':
                assert np.isclose(item['base'],float(direct[t]['base_cv']))
                item['fresh']=float(direct[t]['fresh'])
            else:item['fresh']=''
            detail.append(item)
            z=np.stack([correctness[f'{s}_{t}_{head}{n}'] for s in seeds]).astype(float)
            assert np.allclose(100*z.mean(axis=(0,2)),[item[k] for k in ('base','source_only','both')])
            num=z.shape[2]
            draws=rng.multinomial(num,[1/num]*num,size=N)/num
            test.append(100*np.sum(seed_weights*(draws@(z[:,2]-z[:,0]).T),axis=1))
        for scope,exclude in [('all',set()),('without_amazon',{'amazon'}),('without_sentiment',{'amazon','imdb','sst2','yelp'})]:
            subset=[i for i,t in enumerate(tasks) if t not in exclude]
            d=[detail[-14+i] for i in subset]
            q=dict(head=head,n=n,scope=scope)
            for k in list(d[0])[4:]:
                q[k]=np.mean([x[k] for x in d]) if d[0][k]!='' else ''
            q['source_chosen']=sum(x['source_chosen'] for x in d)
            q['wins']=sum(x['delta']>1e-8 for x in d)
            q['losses']=sum(x['delta']<-1e-8 for x in d)
            q['lo'],q['hi']=np.percentile(np.mean(np.array(test)[subset],axis=0),[2.5,97.5])
            macro.append(q)
            print(head,n,scope,'base/source/combined/gain/lo/hi/oracle_b/oracle_h',np.round([q[k] for k in ('base','source_only','both','delta','lo','hi','base_oracle','both_oracle')],2))
    write('by_task',detail);write('macro',macro)
if __name__=='__main__':main()
