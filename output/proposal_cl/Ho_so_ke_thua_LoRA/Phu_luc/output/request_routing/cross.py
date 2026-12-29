from data import *
from transformers import AutoTokenizer

def read(n):return list(csv.DictReader((H/n).open()))
def main():
    tok=AutoTokenizer.from_pretrained(C/'t5',local_files_only=True)
    seq=lambda s:tok.encode(s,add_special_tokens=False,verbose=False)
    a=np.load(D/'views.npz');m=read('queries.csv')
    b=np.load(D/'field.npz');n=read('field_queries.csv')
    assert a['tag']==digest(H/'queries.csv') and b['tag']==digest(H/'field_queries.csv')
    d={}
    for split in ['train','aux']:
        v=[i for i,r in enumerate(m) if r['split']==split]
        x=a['diff24'][v]
        d[split]=(x[::2]-x[1::2]).mean(0)/2
    hs=b['hs']
    out=[]
    for i,r in enumerate(n):
        if r['split']!='test':continue
        txt=r['head'];ids=seq(txt)
        names=['question','candidate answer']
        acts=[];starts=[]
        for label in names:
            z=seq(label)
            occ=[u for u in range(len(ids)) if ids[u:u+len(z)]==z]
            assert len(occ)==txt.count(label)>0,(txt,label,occ)
            starts.append(occ)
            acts.append(np.mean([hs[i,u:u+len(z)].mean(0) for u in occ],axis=0))
        scores={k:float(w@(acts[0]-acts[1])) for k,w in d.items()}
        rule=re.search(r'(?:Check|Judge) the (question|candidate answer)',txt)
        assert rule
        out.append(dict(query=i,task=r['task'],frame=r['frame'],index=r['index'],candidate=r['proposed'],
                first=int(starts[0][0]>starts[1][0]),last=int(starts[0][-1]<starts[1][-1]),
                rule=names.index(rule.group(1)),**{k:int(v<0) for k,v in scores.items()},**{k+'_score':v for k,v in scores.items()}))
    save('cross.csv',out)
    for kind in ['first','last','rule','aux','train']:
        for k in ('0','1'):
            hit=np.array([int(q['task'])==q[kind] for q in out if q['frame']==k]).reshape(-1,2)
            print(kind,k,hit.mean(),hit.all(1).mean())
    pr={(r['task'],r['index'],r['prompt'],r['expert']):int(r['em']) for r in read('field_decode.csv')}
    opts=('boolq','multirc')
    def summary(pair):
        t=np.array([int(r['task']) for r in pair]);c=np.array([[pr[opts[int(r['task'])],r['index'],r['slot'],k] for k in opts] for r in pair])
        return (c[np.arange(len(t)),t]-c[np.arange(len(t)),0]).mean(),c.max(1).mean(),c.reshape(-1,2,2).max(2).all(1).mean()
    rng=np.random.default_rng(3826)
    report=[]
    for group in ['all','Yes','No']:
        data=[r for r in n if r['split']=='test' and (group=='all' or r['proposed']==group)]
        ix=list(dict.fromkeys(q['index'] for q in data))
        stats=np.array([summary([r for r in data if r['index']==i]) for i in ix])
        assert len(ix)==64
        s=stats[rng.integers(0,len(ix),size=(20000,len(ix)))].mean(1)*100
        for j,k in enumerate(['assigned_vs_boolq','either','both_possible']):
            m,hi=np.percentile(s[:,j],[2.5,97.5])
            report.append(dict(group=group,metric=k,score=100*stats[:,j].mean(),lo=m,hi=hi))
    save('field_bounds.csv',report)
if __name__=='__main__':main()
