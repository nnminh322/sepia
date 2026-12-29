"""Exploratory learning-speed control. Replay exactly steps 1–8, verify CE traces."""
from pilot import *
from train import loss_parts,update
def train_steps(m,s,arm):
    p=student('mnli',s) if arm=='other' else init(m,s,arm)
    state=[(mx.zeros_like(v),mx.zeros_like(v)) for v in p]
    rows=datasets['sst2']; trace=log('sst2',s) if arm=='ind' else json.loads((P/'logs'/f'{s}-{arm}.json').read_text())
    steps=[]
    for epoch in range(2):
        for ix in chunks(rows,range(128),8,s*100+epoch):
            i=len(steps)+1;x,y=ex.data(rows,ix)
            rr=np.array([rows[k]['raw'] for k in ix],np.float32)
            w=mx.array(np.clip(1+.5*(rr/rr.mean()-1),.5,3))
            eps=.05*float(np.mean([rows[k]['boundary'] for k in ix]))
            def loss(q):return loss_parts(m.forward(x,y,q,train=True),y,w,eps)[0]
            mx.random.seed(s*10000+i)
            ce,g=mx.value_and_grad(loss)(p)
            p,state,norm=update(p,g,state,i)
            mx.eval(ce,p,state);steps.append(float(ce.item()))
            assert ix==trace['steps'][i-1]['idx']
            if arm!='other':assert abs(ce.item()-trace['steps'][i-1]['ce'])<1e-5,(i,ce.item(),trace['steps'][i-1]['ce'])
            if i in [8,32]:
                yield i,p,steps.copy()
                if arm!='other':return
if __name__=='__main__':
    m=T5();tok=Tokenizer.from_file(str(WORK/'t5/tokenizer.json'))
    start=time.time();summ=[]
    for arm in ['enc','cross','self']:
        for s in seeds:
            for step,p,trace in train_steps(m,s,arm):
                path=P/'predictions'/f'early-{step}-{arm}-{s}.csv'
                out=score(m,p,'sst2',tok)
                save(path,out)
                summ.append(dict(arm=arm,seed=s,step=step,EM=100*np.mean([v['em'] for v in out]),forced=100*np.mean([v['forced_em'] for v in out]),invalid=100*np.mean([v['invalid'] for v in out]),nll=np.mean([v['nll'] for v in out]),mean_CE1_8=np.mean(trace[:8])))
                save(P/'early_blocks.csv',summ);print('END',s,arm,step,summ[-1],round(time.time()-start,1))
                mx.clear_cache()
