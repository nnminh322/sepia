"""Decompose retention on fixed previous inputs at step 7. Verify batch equivalence."""
from screen import *
from collections import Counter
rows=load()
x=encode(rows)[0]
y=np.array([r[2] for r in rows])
tr=np.array([r[0]=='train' for r in rows])
q=x[~tr];test=y[~tr]
with (H/'bank_predictions.csv').open() as f:
    full=[r for r in csv.DictReader(f) if r['view']=='full' and r['rule']=='maha']
assert [r['target'] for r in full]==[labels[i] for i in test]
forced=np.array([r['forced']==r['target'] for r in full])
final=np.array([r['routed']==r['target'] for r in full])
def batch(k):
    ix=tr&(y<11*k)
    m=np.stack([x[tr&(y==j)].mean(0) for j in range(11*k)])
    cov=oas(x[ix]-m[y[ix]],assume_centered=True)[0]
    w=solve(cov,m.T,assume_a='pos')
    return q@w-.5*(m*w.T).sum(1)
score=batch(7)
assert np.array_equal(score.argmax(1)//11,[int(r['pred_group'])-1 for r in full])
out=[]
for t in range(1,8):
    ix=test//11==t-1
    own=test[ix]//11
    p0=batch(t)[ix].argmax(1)//11
    p1=score[ix,:11*t].argmax(1)//11
    p2=score[ix].argmax(1)//11
    a,b,c=[forced[ix]&(p==own) for p in (p0,p1,p2)]
    assert np.array_equal(c,final[ix]) and np.all(c<=b)
    out.append(dict(task=t,n=len(a),correct_at_arrival=sum(a),final_metric_original_candidates=sum(b),correct_final=sum(c),lost=sum(a&~c),rescued=sum(~a&c),metric_net=sum(a.astype(int)-b),extra_competition=sum(b&~c)))
save('retention.csv',out)
for k in out[0]:
    print(k,sum(d[k] for d in out[:-1]))
print('confusions',Counter((r['target'],r['routed']) for r in full if r['target']==r['forced']!=r['routed']).most_common(5))
