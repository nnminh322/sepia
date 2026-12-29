from features import *
from contract import FORM,VOC,build
def probe():
    from encode import batches,check_model,DEVICE
    from transformers import T5EncoderModel,AutoTokenizer
    import torch
    torch.set_num_threads(5);check_model()
    tok=AutoTokenizer.from_pretrained(TMP/'t5',local_files_only=True)
    seq=lambda s:tok.encode(s,add_special_tokens=False,verbose=False)
    cap=int(read(H/'index.csv')[0]['cap'])
    tr=[]
    for t in ('yelp','amazon'):
        items=d.split(t,'train')['Instances']
        train=[r for r in read(H/'index.csv') if r['task']==t and r['split']=='train' and r['view']=='full'][:16]
        for m in train:
            n=int(m['index'])
            for k,v in VOC.items():
                tr.append(dict(task=t,index=n,head=FORM['A'].format(v),body=items[n]['input']+'\nOutput: ',intent=k))
    te=[r for r in build() if r['template']=='B']
    assert len(tr)==64 and len(te)==192
    assert not {r['body'] for r in tr}&{r['body'] for r in te}
    ids=[seq(r['head'])+seq(r['body'])[:cap]+[1] for r in tr+te]
    model=T5EncoderModel.from_pretrained(TMP/'t5',local_files_only=True).eval().to(DEVICE)
    ft={s:np.empty((len(ids),1024),float) for s in ('lookup','t5')}
    with torch.inference_mode():
        for ix,xx,mask in batches(ids,range(len(ids))):
            h=model(input_ids=xx,attention_mask=mask).last_hidden_state
            for k,x in [('lookup',model.get_input_embeddings()(xx)),('t5',h)]:
                ft[k][ix]=((x*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)).cpu().numpy()
    out=[]
    for k,X in ft.items():
        for fit in ('yelp','amazon','both'):
            centers=np.stack([X[[i for i,r in enumerate(tr) if r['intent']==v and fit in ('both',r['task'])]].mean(0) for v in ('two','five')])
            pred=((X[len(tr):,None]-centers[None])**2).sum(2).argmin(1)
            for j,r in enumerate(te):
                answer=('two','five')[pred[j]]
                out.append(dict(encoder=k,fit=fit,task=r['task'],index=r['index'],intent=r['intent'],
                      guess=answer,correct=int(answer==r['intent'])))
    save(H/'diagnostic_detail.csv',out)
    # Also rank among the two experts associated with the predicted answer space.
    from routes import TBDPENRouter
    info=read(H/'index.csv')
    with np.load(TMP/'acl/probe.npz') as f:
        assert f['tag'].item()==tag() and f['index'].item()==sha(H/'index.csv')
        X=f['t5'].astype(float)
    sig=TBDPENRouter(d=1024,K=5,til_degradation=False,router_mode='copula',copula_rank=8,partition_seed=7,device='cpu')
    for t in ORDER:
        sig.add_task(t,X[[int(a['code']) for a in info if a['split']=='train' and a['view']=='full' and a['task']==t]])
    scores=sig._copula_scores(ft['t5'][len(tr):])[1]
    vocab=[frozenset(r['output'] for r in d.split(t,'train')['Instances']) for t in ORDER]
    old={(v['task'],int(v['index']),v['intent']):v['expert'] for v in read(H/'contract_detail.csv')
         if v['template']=='B' and v['method']=='t5_sig'}
    selected=[]
    for item,line in zip(te,scores):
        assert ORDER[int(np.argmax(line))]==old[item['task'],item['index'],item['intent']]
        choices={}
        for k,v in VOC.items():
            allowed=[j for j,a in enumerate(vocab) if a==frozenset(v.split(', '))]
            choices[k]=ORDER[max(allowed,key=lambda j:line[j])]
        selected.append(dict(task=item['task'],index=item['index'],intent=item['intent'],**choices))
    save(H/'diagnostic_rank.csv',selected)
def summarize():
    q=read(H/'diagnostic_detail.csv')
    out=[]
    for method in ['lookup','t5']:
        for train in ['yelp','amazon','both']:
            for dest in ['yelp','amazon','both']:
                rows=[x for x in q if x['encoder']==method and x['fit']==train and dest in (x['task'],'both')]
                assert len(rows)==(192 if dest=='both' else 96)
                out.append(dict(encoder=method,fit=train,domain=dest,n=len(rows),correct=sum(int(x['correct']) for x in rows)))
    save(H/'diagnostic.csv',out)
    print([r for r in out if r['domain']=='both'])
    remap={'very positive':'good','positive':'good','very negative':'bad','negative':'bad'}
    raw=read(H/'contract_detail.csv')
    table=[]
    for name in sorted({r['method'] for r in raw}):
        rows=[r for r in raw if r['method']==name and r['intent']=='two']
        assert len(rows)==192
        table.append(dict(method=name,n=len(rows),valid=sum(int(r['valid']) for r in rows),
                          original=sum(int(r['em']) for r in rows),
                          recoverable=sum(remap.get(r['prediction'])==r['gold'] for r in rows),
                          neutral=sum(r['prediction']=='neutral' for r in rows)))
    save(H/'remap.csv',table)
if __name__=='__main__':
    if '--report' not in sys.argv:probe()
    summarize()
