"""Task-ID only. Store token-count statistics, not examples. No fitting on eval/test."""
from pathlib import Path
import ast,json,os,csv
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.naive_bayes import MultinomialNB
out=Path(__file__).resolve().parent
d=Path(os.getenv('TRACE_DATA',Path.home()/'Desktop/sepia/TRACE-Benchmark/LLM-CL-Benchmark_5000'))
m=ast.parse((out.parents[1]/'src/sigroute/evaluation/metrics_trace.py').read_text())
orders=next(ast.literal_eval(a.value) for a in m.body if isinstance(a,ast.Assign) and isinstance(a.value,ast.Dict) and 'order1' in [k.value for k in a.value.keys] and len(a.value.keys)==2)
vec=HashingVectorizer(norm=None,alternate_sign=False)
def read(t,split):
    return vec.transform(a['prompt'] for a in json.loads((d/t/(split+'.json')).read_bytes()))
rows=[]
for name,order in orders.items():
    clf=MultinomialNB()
    tests={}
    for i,t in enumerate(order):
        x=read(t,'train')
        clf.partial_fit(x,np.full(x.shape[0],i),classes=np.arange(8))
        del x
        tests[t]=read(t,'test')
        block=[]
        for j,u in enumerate(order[:i+1]):
            p=clf.predict(tests[u])
            assert max(p)<=i
            score=100*np.mean(p==j)
            block.append(score)
            rows.append(dict(order=name,step=i+1,task=u,n=len(p),errors=int((p!=j).sum()),id_accuracy=score))
        print(name,i+1,round(np.mean(block),4),[a['errors'] for a in rows[-len(block):]])
with (out/'trace_online.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
