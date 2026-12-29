"""Extra baseline using masked mean pooling on exactly the same T5 inputs."""
from collect import WORK,D,T5,mx,sha
from inference import chunks
from assess import ROOT,R,tasks,seeds,plan,write
from pathlib import Path
import sys, numpy as np, json, time
sys.path.insert(0,str(R))
from train_heads import train,logits
grid=[None,1.,.1,.01,.001,.0001,.00001]
def embed(model,rows):
    x=np.zeros((len(rows),1024),np.float32)
    for ix in chunks(rows,range(len(rows)),24):
        ids=np.zeros((len(ix),(max(len(rows[i]['ids']) for i in ix)+7)//8*8),np.int32)
        for j,i in enumerate(ix):ids[j,:len(rows[i]['ids'])]=rows[i]['ids']
        ids=mx.array(ids)
        h,_=model.encode(ids,{})
        mask=(ids!=0).astype(mx.float32)[:,:,None]
        x[ix]=np.array((h.astype(mx.float32)*mask).sum(1)/mask.sum(1))
    assert np.isfinite(x).all()
    return x
def main():
    assert sha(WORK/'o4-direct.json')==plan['cache']
    data=json.loads((WORK/'o4-direct.json').read_text())
    model=T5()
    start=time.time()
    output=[]
    for t in tasks:
        rows=data[t]
        assert [(r['index'],r['group'],r['gold']) for r in rows]==[(r['index'],r['group'],r['gold']) for r in plan['tasks'][t]['rows']]
        path=D/f'enc_{t}.npz'
        if not path.exists():
            x=np.concatenate([embed(model,part) for part in (rows[:128],rows[128:])],0)
            np.savez(path,src=sha(Path(__file__)),x=x,idx=[r['index'] for r in rows])
            mx.clear_cache()
        with np.load(path) as a,np.load(R/'heads'/f'{t}__base.npz') as h:
            assert a['src']==sha(Path(__file__)) and list(a['idx'])==[r['index'] for r in rows]
            x=a['x'].astype(float)
            labels=list(h['labels'])
            y=np.array([labels.index(q['gold']) for q in rows])
            z=np.zeros((len(y),len(labels)))
            assert list(h['seeds'])==seeds
            for i,s in enumerate(seeds):
                w,cv,j,err=train(x[:128],z[:128],y[:128],h['folds'][i],grid)
                pred=logits(x[128:],z[128:],w).argmax(1)
                np.savez(D/f'enc_{t}_{s}.npz',pred=pred,correct=(pred==y[128:]),w=w,cv=cv)
                output.append(dict(task=t,seed=s,linear_cv=cv[j],choice=j,grad=err,em=100*np.mean(pred==y[128:])))
        print(t,round(time.time()-start,2),flush=True)
    write('encoder',output)
if __name__=='__main__':main()
