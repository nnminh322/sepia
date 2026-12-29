"""Reanalyse saved data. No new encoder or expert runs."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import math, os, csv, json
H=Path(__file__).resolve().parent
A=H.parent/'access_v1'
W=Path(os.environ.get('AGWORK',Path.home()/'Library/Caches/sepia-ag128'))
def load(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))
def save(file,rows):
    with (H/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def check():
    a,b=(((1,0),(-1,0)),((0,1),(0,-1)))
    def pool(rows):
        w=[math.exp(x) for x,y in rows]
        return tuple(sum(t*r[i] for t,r in zip(w,rows))/sum(w) for i in range(2))
    assert pool(a)==pool(a[::-1])
    print('Attention',pool(a),pool(b))
    data=json.loads((W/'access_v1/sgd_rows.json').read_bytes())
    idx=load(A/'sgd_index.csv')
    assert len(data)==len(idx)
    assert all(all(a[k]==b[k] for k in ('id','label','split','text_hash')) for a,b in zip(data,idx))
    tasks=sorted(set(r['label'] for r in data))
    groups=defaultdict(list)
    for i,r in enumerate(data):
        if r['split']=='eval':groups[r['q']].append(i)
    matched={k:v for k,v in groups.items() if len(set(data[i]['label'] for i in v))>1}
    ix={i for v in matched.values() for i in v}
    test={i for v in groups.values() for i in v}
    print('eval',len(test),'unique',len(groups),'ambiguous',len(matched),'rows',len(ix))
    cap=0
    details=[]
    for j,(k,v) in enumerate(matched.items()):
        c=Counter(data[i]['label'] for i in v)
        cap+=max(c.values())
        assert len({tuple(data[i]['t'][:data[i]['qt']]) for i in v})==1
        for i in v:
            details.append(dict(group=j,row=i,id=data[i]['id'],intent=data[i]['label']))
    print('query-only lookup cap on identical text groups',cap)
    save('collisions.csv',details)
    out=[]
    for model,layer in [('t5',24),('mini',6)]:
        preds=load(A/f'sgd_{model}_pred.csv')
        assert len(preds)==len(test)*5
        assert all(tasks[int(r['gold'])]==data[int(r['row'])]['label'] for r in preds)
        for subset,indices in [('all',test),('collisions',ix),('rest',test-ix)]:
            d=[r for r in preds if int(r['row']) in indices]
            assert len({(r['row'],r['seed']) for r in d})==len(d)==5*len(indices)
            correct={m:[r[f'maha_{m}{layer}']==r['gold'] for r in d] for m in ['only','full','query']}
            u,q=correct['only'],correct['query']
            out.append(dict(model=model,subset=subset,n=len(indices),**{m:100*mean(a) for m,a in correct.items()},
                            rescued=100*mean(y and not x for x,y in zip(u,q)),lost=100*mean(x and not y for x,y in zip(u,q))))
    save('sgd.csv',out)
    cols=[]
    for dataset in ('mams','wnut'):
        def rows(key):
            return {r['row']:r for r in load(H.parent/'id_ext'/f'{dataset}_{key}.csv') if r['fit']=='seen' and r['view']=='new'}
        allrows,prompt=rows('pred'),rows('prompt_pred')
        assert allrows.keys()==prompt.keys()
        assert all((r['idx'],r['gold'])==(prompt[i]['idx'],prompt[i]['gold']) for i,r in allrows.items())
        cols.append(dict(dataset=dataset,n=len(allrows),**{key:100*mean(r[key]==r['gold'] for r in source.values()) for key,source in [('all24_maha',allrows),('prompt24_maha',prompt),('head24_maha',allrows)]}))
    save('paired_inputs.csv',cols)
if __name__=='__main__':check()
