"""Produce separate post-hoc checks without changing the primary table."""
from verify import *
from summarize import score,paired,vec,pct

def main():
    x=audit()
    h=H/'sensitivity'
    z=read(h/'design.json')
    tag=digest(h/'design.json')
    assert z['design']==TAG and z['protocol']==digest(H/'sensitivity.md')
    assert list(z['sources'])==ORDER[1:]
    a=[]; am=[]; count=0; extra=0; pairs=0
    for t,item in z['sources'].items():
        cal,pred,key=x[t]
        assert item['task']==key and item['hashes']!=D['old'][key] and set(item['hashes'])==set(D['old'][key])
        q=check_pred(t,key+'_s43','sensitivity',sha(json.dumps(item['hashes'],sort_keys=True)),tag)
        count+=len(q)
        old=vec(pred[key],'em'); rep=vec(q,'em')
        new=np.stack([vec(pred[s],'em') for s in STUDENTS])
        a.append(dict(target=t,chosen=key,n_test=len(q),source7=pct(old),source43=pct(rep),student=pct(new),
                     delta7=pct(old)-pct(new),delta43=pct(rep)-pct(new),wins_vs_students43=paired(rep,new)['beats_seeds'],
                     invalid43=score(q)['invalid'],forced43=score(q)['forced']))
        forced_key=min(cal,key=lambda s:(-sum(int(r['forced_em']) for r in cal[s]),sum(float(r['nll']) for r in cal[s]),ORDER.index(s)))
        assert item['forced_task']==forced_key
        if forced_key==key:fq=q
        else:
            fh=item['forced_hashes']
            assert fh!=D['old'][forced_key] and set(fh)==set(D['old'][forced_key])
            fq=check_pred(t,forced_key+'_s43','sensitivity',sha(json.dumps(fh,sort_keys=True)),tag)
            count+=len(fq); extra+=D['tasks'][t]['n_test'];pairs+=1
        fnew=np.stack([vec(pred[s],'forced_em') for s in STUDENTS])
        a[-1].update(forced_choice=forced_key,forced_choice7=score(pred[forced_key])['forced'],
                     forced_choice43=score(fq)['forced'],forced_student=pct(fnew),
                     free_choice7=score(pred[forced_key])['em'],free_choice43=score(fq)['em'])
        if t=='amazon':
            assert key=='yelp'
            for name,r in z['students'].items():
                assert digest(H.parent/f'amazon_teacher/weights/{name}.npz')==r['sha256']
                rows=check_pred(t,name,'sensitivity',r['sha256'],tag); count+=len(rows)
                y=vec(rows,'em')
                am.append(dict(draw=r['draw'],seed=r['seed'],student=pct(y),yelp7=pct(old),yelp43=pct(rep),
                               delta7=pct(old-y),delta43=pct(rep-y),n=len(y)))
    assert len(a)==14 and len(am)==15 and count==5231+extra
    assert len(list(h.glob('*.csv')))==29+pairs
    save('source_seeds.csv',a);save('amazon_draws.csv',am)
    print('Verified',count,'secondary predictions')
    print('Positive gains with O4 seed43',[(r['target'],round(r['delta43'],2)) for r in a if r['delta43']>0])
    vals=[r['student'] for r in am]
    print('Amazon students',np.mean(vals),min(vals),max(vals),'Yelp',am[0]['yelp7'],am[0]['yelp43'])
if __name__=='__main__':main()
