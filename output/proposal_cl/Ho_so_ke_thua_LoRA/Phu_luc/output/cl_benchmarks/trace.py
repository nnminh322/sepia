"""Read original TRACE split, no label or input changes. Final task-ID diagnostic only."""
import csv,json,hashlib,os,ast
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
out=Path(__file__).resolve().parent
d=Path(os.getenv('TRACE_DATA',Path.home()/'Desktop/sepia/TRACE-Benchmark/LLM-CL-Benchmark_5000'))
m=ast.parse((out.parents[1]/'src/sigroute/evaluation/metrics_trace.py').read_text())
order=next(ast.literal_eval(a.value)['order1'] for a in m.body if isinstance(a,ast.Assign) and isinstance(a.value,ast.Dict) and 'order1' in [k.value for k in a.value.keys] and len(a.value.keys)==2)
print(order,flush=True)
assert len(order)==8
train=[];test=[];tr=[];te=[];front={};rows=[]
for i,t in enumerate(order):
    record={'task':t}
    parts={}
    for k in ('train','eval','test'):
        b=(d/t/(k+'.json')).read_bytes()
        parts[k]=[a['prompt'] for a in json.loads(b)]
        record[k+'_sha256']=hashlib.sha256(b).hexdigest()
        record[k]=len(parts[k])
    x,y=parts['train'],parts['test']
    assert len(x)==5000
    train.extend(x);tr.extend([i]*len(x));test.extend(y);te.extend([i]*len(y))
    for k in ('train','eval'):
        known=set(parts[k]);record['test_prompt_in_'+k]=sum(p in known for p in y)
    first={p.partition('\n')[0] for p in x}
    record['train_distinct_first_lines']=len(first)
    if len(first)==1:front.setdefault(next(iter(first)),[]).append(t)
    rows.append(record)
vec=TfidfVectorizer()
x=vec.fit_transform(train)
y=vec.transform(test)
classifier=LinearSVC(random_state=0,dual=True)
pred=classifier.fit(x,tr).predict(y)
conf=[]
for i,t in enumerate(order):
    counts=np.bincount(pred[np.array(te)==i],minlength=len(order))
    conf.append(dict(task=t,**dict(zip(order,counts))))
    rows[i]['correct']=counts[i];rows[i]['accuracy']=100*counts[i]/rows[i]['test']
    print(t,counts,flush=True)
print('shared templates', [k for k in front.values() if len(k)>1])
print('macro',np.mean([r['accuracy'] for r in rows]),'micro',np.mean(pred==te),'n',len(te),'iterations',classifier.n_iter_)
for name,a in [('trace',rows),('trace_confusion',conf)]:
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
