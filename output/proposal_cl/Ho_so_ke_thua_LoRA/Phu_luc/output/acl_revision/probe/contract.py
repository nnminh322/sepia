"""An intervention on the requested answer space, with no domain ID supplied to the router."""
from features import *
from routes import mahal,subspace,TBDPENRouter
from collections import defaultdict,Counter

FORM={'A':'Classify the sentiment of this review. Choose exactly one of the following labels: {}.',
      'B':'How does the reviewer feel? Reply with just one option from this list: {}.'}
VOC={'two':'Good, Bad','five':d.FIVE}
def parse(head):
    assert head.endswith('.')
    return frozenset(x.strip() for x in head.rsplit(':',1)[1][:-1].split(','))
def build():
    spec=json.loads((OUT/'o4_direct/design.json').read_text())
    held={(r['task'],int(r['index'])) for r in d.read('samples.csv')}
    seen=set()
    clean=lambda z:' '.join(z.casefold().split())
    for t in ORDER:
        seen.update(clean(r['input']) for r in d.split(t,'train')['Instances'])
    for t in ('amazon','yelp'):
        test=d.split(t,'test')['Instances']
        blocked={int(r['index']) for r in spec['tasks'][t]['rows'][128:]}|{i for k,i in held if k==t}
        seen.update(clean(test[i]['input']) for i in blocked)
    rows=[]
    for seed,t in enumerate(('amazon','yelp'),251226):
        test=d.split(t,'test')['Instances']
        num=Counter()
        for j in np.random.default_rng(seed).permutation(len(test)):
            j=int(j);item=test[j];lab=item['output']
            if lab not in ('positive','negative','very positive','very negative') or num[lab]>=12:continue
            if clean(item['input']) in seen:continue
            seen.add(clean(item['input']))
            num[lab]+=1
            body=item['input']+'\nOutput: '
            for template,form in FORM.items():
                for intent,names in VOC.items():
                    head=form.format(names)
                    gold=lab if intent=='five' else ('Good' if lab.endswith('positive') else 'Bad')
                    assert gold in parse(head)
                    rows.append(dict(task=t,index=j,template=template,intent=intent,head=head,body=body,
                                     prompt=head+'\n'+body,kind=template+'_'+intent,gold=gold))
            if sum(num.values())==48:break
        assert list(num.values())==[12]*4
    assert len(rows)==384
    return rows

def embed(rows):
    from encode import batches,check_model,DEVICE
    import torch
    from transformers import AutoTokenizer,T5EncoderModel
    torch.set_num_threads(5);check_model()
    tok=AutoTokenizer.from_pretrained(TMP/'t5',local_files_only=True)
    seq=lambda z:tok.encode(z,add_special_tokens=False,verbose=False)
    cap=int(read(H/'index.csv')[0]['cap'])
    keys=[tuple(seq(r['head'])+seq(r['body'])[:cap]+[1]) for r in rows]
    body=[tuple(seq(r['body'])[:cap]+[1]) for r in rows]
    ids=list(dict.fromkeys(keys+body))
    assert max(map(len,ids))<=512 and len(ids)==480
    print('embedding',len(ids),'unique inputs',flush=True)
    model=T5EncoderModel.from_pretrained(TMP/'t5',local_files_only=True).eval().to(DEVICE)
    x=np.empty((len(ids),1024),np.float32);u=np.empty_like(x)
    with torch.inference_mode():
        for pts,xx,mask in batches(ids,range(len(ids))):
            y=model(input_ids=xx,attention_mask=mask).last_hidden_state
            for dest,z in [(u,model.get_input_embeddings()(xx)),(x,y)]:
                dest[pts]=((z*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)).cpu().numpy()
    assert np.isfinite(x).all() and np.isfinite(u).all()
    p={k:i for i,k in enumerate(ids)}
    return dict(t5=x[[p[k] for k in keys]],lookup=u[[p[k] for k in keys]],body=x[[p[k] for k in body]])

def route(rows,z):
    vocab=[frozenset(r['output'] for r in d.split(t,'train')['Instances']) for t in ORDER]
    allow=np.array([[parse(r['head'])==v for v in vocab] for r in rows])
    assert (allow.sum(1)==2).all()
    index=read(H/'index.csv')
    choices={'earliest':allow.argmax(1)}
    with np.load(TMP/'acl/probe.npz') as f:
        assert f['tag'].item()==tag() and f['index'].item()==sha(H/'index.csv')
        for mode in ('body','lookup','t5'):
            source='lookup' if mode=='lookup' else 't5'
            view='body' if mode=='body' else 'full'
            x=f[source].astype(float)
            parts=[x[[int(v['code']) for v in index if v['view']==view and v['split']=='train' and v['task']==t]] for t in ORDER]
            q=z[mode].astype(float)
            scores={mode+'_maha1':mahal(parts,q,1)}
            if mode=='t5':
                scores['t5_maha5']=mahal(parts,q,5)
                scores['t5_sub32']=subspace(parts,q)
                sig=TBDPENRouter(d=1024,K=5,til_degradation=False,router_mode='copula',copula_rank=8,partition_seed=7,device='cpu')
                for t,a in zip(ORDER,parts):sig.add_task(t,a)
                _,scores['t5_sig']=sig._copula_scores(q)
            for key,val in scores.items():
                assert np.isfinite(val).all()
                choices[key]=val.argmax(1)
                choices[key+'_filter']=np.where(allow,val,-np.inf).argmax(1)
    out=[]
    for i,r in enumerate(rows):
        for name,selection in choices.items():
            j=int(selection[i])
            out.append(dict(method=name,task=r['task'],index=r['index'],template=r['template'],intent=r['intent'],
                            prompt=r['kind'],digest=hashtext(r['prompt']),expert=ORDER[j],compatible=int(allow[i,j])))
    save(H/'contract_routes.csv',out)
    print('route count',len(out),flush=True)

def decode_all(rows):
    import decode
    requests=defaultdict(set)
    for r in read(H/'contract_routes.csv'):
        requests[r['expert']].add((r['task'],int(r['index']),r['prompt']))
    # Replace the input iterator locally in this process. Original inference code and files are unchanged.
    decode.instances=lambda:[(r['task'],r['index'],r['kind'],r['gold'],r['prompt']) for r in rows]
    decode.main(requests,dest=str(H/'contract_generations.csv'))

def summarize(rows):
    from src.sigroute.evaluation.metrics_text import normalize_answer as norm
    refs={(r['task'],str(r['index']),r['kind']):r for r in rows}
    pred={(r['task'],r['index'],r['prompt'],r['expert']):r for r in read(H/'contract_generations.csv')}
    results=[];tabs=defaultdict(dict)
    for r in read(H/'contract_routes.csv'):
        k=(r['task'],r['index'],r['prompt']);t,i,_=k
        s=refs[k];p=pred[k+(r['expert'],)]
        assert r['digest']==hashtext(s['prompt']) and p['gold']==norm(s['gold'])
        assert int(p['em'])==int(p['prediction']==p['gold'])
        valid=int(p['prediction'] in {norm(a) for a in parse(s['head'])})
        rec=dict(**r,gold=p['gold'],prediction=p['prediction'],valid=valid,em=int(p['em']))
        assert rec['em']<=valid
        results.append(rec)
        tabs[r['method']][t,i,r['template'],r['intent']]=rec
    save(H/'contract_detail.csv',results)
    summary=[];pairs=[]
    for m,table in tabs.items():
        assert len(table)==384
        for group in ['all','A','B','two','five','amazon','yelp']:
            s=[v for (t,i,a,y),v in table.items() if group in ('all',a,y,t)]
            summary.append(dict(method=m,group=group,n=len(s),**{k:sum(int(v[k]) for v in s) for k in ('compatible','valid','em')}))
        for kind in ('intent','paraphrase'):
            paired=[]
            for (t,i,a,y),r in table.items():
                if kind=='intent' and y=='two':p=table[t,i,a,'five']
                elif kind=='paraphrase' and a=='A':p=table[t,i,'B',y]
                else:continue
                paired.append([int(r['expert']!=p['expert']),int(r['compatible'])*int(p['compatible']),
                               int(r['valid'])*int(p['valid']),r['em']*p['em'],int(r['em']!=p['em'])])
            assert len(paired)==192
            pairs.append(dict(method=m,change=kind,n=192,**dict(zip(['switch','both_compatible','both_valid','both_em','em_flip'],np.sum(paired,axis=0)))))
    save(H/'contract_summary.csv',summary);save(H/'contract_pairs.csv',pairs)
    for r in summary:
        if r['group']=='all':print(r)
    print('CONTRACT DONE',len(pred),len(results))
if __name__=='__main__':
    rows=build()
    if '--report' not in sys.argv:
        z=embed(rows)
        route(rows,z)
        decode_all(rows)
    summarize(rows)
