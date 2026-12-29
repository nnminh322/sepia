"""Cross-seed geometry on all 45 independent rank-8 LoRAs. Purely descriptive."""
from pilot import *
from itertools import combinations
names=json.loads((D/'weights/modules.json').read_text())
tasks=d['order']
def unit(x):
    return np.linalg.qr(x.swapaxes(1,2),mode='reduced')[0].swapaxes(1,2)
def load(t,s):
    x,y=(np.array(v).astype('f') for v in student(t,s))
    y=y.swapaxes(1,2).copy()
    a=np.random.default_rng(s).uniform(-1/32,1/32,x.shape).astype('f')
    if 'init' in log(t,s):assert ex.sha_array(a)==log(t,s)['init']
    return x,y,a
def inner(a,b):return a@b.swapaxes(1,2)
def total(x):return x.sum((-1,-2))
def norm(x,y):return np.sqrt(total(inner(x,x)*inner(y,y)))
def main():
    data={}
    for t in tasks:
        for s in seeds:
            x,y,a=load(t,s); assert np.linalg.matrix_rank(x).min()==8 and np.linalg.matrix_rank(y).min()==8
            data[t,s]=(x,y,unit(x),unit(y),unit(x-a),norm(x,y))
    rows=[]
    for (t,s),(u,v) in combinations(data,2):
        x,y,p,q,r,n=data[t,s];X,Y,P1,Q,R,N=data[u,v]
        vals=dict(row=total(inner(p,P1)**2)/8,col=total(inner(q,Q)**2)/8,change=total(inner(r,R)**2)/8,cos=total(inner(x,X)*inner(y,Y))/(n*N))
        for name in ['enc','cross','self','all']:
            ix=np.array([name=='all' or group(k)==name for k in names])
            rows.append(dict(src=t,dst=u,seed1=s,seed2=v,block=name,**{k:float(val[ix].mean()) for k,val in vals.items()}))
    save(P/'geometry.csv',rows)
    def report(tag,f):
        a=[r for r in rows if r['block']=='all' and f(r)]
        print(tag,len(a),[round(np.mean([v[k] for v in a]),5) for k in ['row','col','change','cos']])
    report('same task diff seed',lambda r:r['src']==r['dst'])
    report('diff task same seed',lambda r:r['seed1']==r['seed2'])
    report('diff task diff seed',lambda r:r['seed1']!=r['seed2'] and r['src']!=r['dst'])
    for src,dst in [('yelp','sst2'),('mnli','sst2'),('imdb','sst2'),('yelp','amazon'),('mnli','rte')]:
        report(src+'-'+dst,lambda r:r['src']==src and r['dst']==dst and r['seed1']!=r['seed2'])
if __name__=='__main__':main()
