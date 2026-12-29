import csv
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean
H=Path(__file__).resolve().parent
REQ=dict(imdb='two',sst2='two',amazon='five',yelp='five',mnli='nli3',cb='nli3',rte='nli2')
S={'good','bad'}
V={'positive','negative','very negative','very positive','neutral'}
N={'entailment','contradiction'}
valid=dict(two=S,five=V,nli3=N|{'neutral'},nli2=N)
def convert(y):
    return dict(positive='good',negative='bad',**{'very positive':'good','very negative':'bad'}).get(y,y)
with (H/'outputs.csv').open() as f:rows=list(csv.DictReader(f))
assert len(rows)==750
print('unfinished',Counter((r['done_instruction'],r['done_body']) for r in rows))
group=defaultdict(list)
for r in rows:
    i,t=r['instruction'],r['body']
    assert not r['gold'] or r['gold'] in valid[REQ[i]]
    group[i,t].append(r)
    group['type_'+REQ[i],'type_'+REQ[t]].append(r)
    if i==t:
        assert r['pred_body']==r['pred_instruction']
        group['native','native'].append(r)
    elif REQ[i]==REQ[t]:group['same','same'].append(r)
    else:group['cross','cross'].append(r)
out=[]
for (i,t),g in group.items():
    z=[r for r in g if r['gold']]
    d=dict(instruction=i,body=t,n=len(g),trunc=sum(int(r['truncated']) for r in g),scored=len(z),unique_bodies=len(set((r['body'],r['index']) for r in z)))
    for mode in ['instruction','body']:
        k='pred_'+mode
        d['valid_'+mode]=sum(r[k] in valid[REQ[r['instruction']]] for r in g)
        d['em_'+mode]=sum(r[k]==r['gold'] for r in z)
        d['polarity_'+mode]=sum(convert(r[k])==r['gold'] for r in z) if i=='type_two' and t=='type_five' else ''
    d['fixed']=sum(r['pred_body']!=r['gold']==r['pred_instruction'] for r in z)
    d['lost']=sum(r['pred_instruction']!=r['gold']==r['pred_body'] for r in z)
    out.append(d)
with (H/'pairs.csv').open('w',newline='') as f:
    wr=csv.DictWriter(f,list(out[0]));wr.writeheader();wr.writerows(out)
