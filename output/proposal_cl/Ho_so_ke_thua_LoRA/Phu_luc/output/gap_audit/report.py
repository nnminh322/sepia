from design import *
from collections import Counter
from src.sigroute.evaluation.metrics_text import normalize_answer as norm

def main():
    rows=combined()
    answer=read('answers.csv')
    keys=['task','maha','multi','label','rank0','sig','header','embed']
    em={(r['task'],r['index'],r['prompt'],r['expert']):int(r['em']) for r in answer}
    assert len(em)==len(answer)
    assert len(rows)==len({(r['task'],r['index'],r['prompt']) for r in rows})==N*(15+6*3)
    assert all(int(r['em'])==int(r['prediction']==r['gold']) for r in answer)
    vocab={t:{norm(r['output']) for r in split(t,'train')['Instances']} for t in ORDER}
    stats=[]
    for tasks in (ORDER,list(OTHER),*[list(p[:2]) for p in PAIRS]):
        scope='all' if tasks==ORDER else ('pairs' if len(tasks)==6 else '+'.join(tasks))
        for kind in ('original','A','B','shared'):
            if scope=='all' and kind!='original':continue
            sub=[r for r in rows if r['prompt']==kind and r['task'] in tasks]
            assert len(sub)==N*len(tasks)
            for m in keys:
                num=Counter()
                for r in sub:
                    t,j,s=r['task'],r['index'],r[m]
                    num['route_miss']+=s!=t
                    num['same_set_miss']+=s!=t and vocab[t]==vocab[s]
                    num['other_set_miss']+=vocab[t]!=vocab[s]
                    num['disjoint_miss']+=vocab[t].isdisjoint(vocab[s])
                    for tag,k in [('fixed','original'),('both',kind)]:
                        ref=em[t,j,k,t]
                        pred=em[t,j,k,s]
                        num[tag+'_oracle']+=ref
                        num[tag+'_em']+=pred
                        num[tag+'_lost']+=ref>pred
                        num[tag+'_fixed']+=ref<pred
                        for g,flag in [('same',vocab[t]==vocab[s]),('other',vocab[t]!=vocab[s])]:
                            num[tag+'_'+g+'_lost']+=flag and ref>pred
                            num[tag+'_'+g+'_fixed']+=flag and ref<pred
                for tag in ('fixed','both'):
                    assert num[tag+'_oracle']-num[tag+'_em']==num[tag+'_lost']-num[tag+'_fixed']
                    assert num[tag+'_lost']+num[tag+'_fixed']<=num['route_miss']
                record=dict(scope=scope,prompt=kind,router=m,n=len(sub),**num)
                stats.append(record)
                if scope in ('all','pairs'):print(scope,kind,m,len(sub),num['route_miss'],num['same_set_miss'],num['fixed_em'],num['both_em'])
    save('results.csv',stats)
    # Agreement diagnostics only. Archived outputs use routing on the first 14 experts.
    path=RUN/'14-multirc'/'predict_predictions.jsonl'
    by_task={t:[] for t in ORDER}
    with path.open() as f:
        for line in f:
            s=json.loads(line)
            by_task[s['Dataset']].append((norm(s['label']),norm(s['prediction'])))
    check=[]
    for t in ORDER[:-1]:
        cases=[r for r in answer if r['prompt']=='original' and r['expert']==r['task']==t]
        assert all(by_task[t][int(r['index'])][0]==r['gold'] for r in cases)
        n_match=sum(by_task[t][int(r['index'])][1]==r['prediction'] for r in cases)
        check.append(dict(task=t,n=len(cases),match=n_match))
    save('old_check.csv',check)
    print('agreement',sum(r['match'] for r in check),sum(r['n'] for r in check))
if __name__=='__main__':main()
