from data import *
from encode import check_model,DEVICE,batches
from transformers import AutoTokenizer,T5EncoderModel
import torch

KEYS=['boolq','multirc']
TRAIN_Q=[
 ('Use the passage to answer the question. Ignore the candidate answer. Return True for yes and False for no.',
  'Use the passage to evaluate the candidate answer to the question. Return True for correct and False for incorrect.'),
 ('Is yes the answer to the question, regardless of the proposed response? Reply True or False.',
  'Is the proposed response to the question accurate? Reply True or False.')]
TEST_Q=[
 ('Check the question itself, not the candidate answer. Return True if the question has a yes answer, or False otherwise.',
  'Check the candidate answer, not the question itself. Return True if the candidate answer is correct, or False otherwise.'),
 ('Which should you judge, the question or the candidate answer? Judge the question, not the candidate answer.',
  'Which should you judge, the question or the candidate answer? Judge the candidate answer, not the question.')]
RULE=' For the question, True means yes. For the candidate answer, True means correct. Otherwise return False.'
def get(tok):
    seq=lambda s:tok.encode(s,add_special_tokens=False,verbose=False)
    spec=json.loads((H.parent/'o4_direct/design.json').read_text())['tasks']
    meta=[];z=[];samples=[]
    def add(sp,t,i,slot,head,x,gold,cand='',style=''):
        text=head+'\n'+x+'\nOutput: '
        code=seq(text)[:511]+[1]
        assert code[:len(seq(head))]==seq(head)
        assert sp.startswith('native') or len(code)<512
        meta.append(dict(split=sp,index=i,task=t,head=head,hlen=len(seq(head)),length=len(code),
                  gold=gold,proposed=cand,frame=style,slot=slot,hash=hashlib.sha256(x.encode()).hexdigest()))
        z.append(code)
        if sp in ('test','native_test'):samples.append((KEYS[t],i,slot,gold,text))
    for j,key in enumerate(KEYS):
        for sp,rows in [('train',spec[key]['rows'][:128]),('test',spec[key]['rows'][128:192])]:
            obj=d.split(key,sp)
            for row in rows:
                i=int(row['index']);r=obj['Instances'][i]
                add('native_'+sp,j,i,'native',obj['Definition'][0].strip(),r['input'],r['output'])
    norm=lambda s:' '.join(s.lower().split())
    seen={norm(d.split(t,'test')['Instances'][r['index']]['input']) for t in ('boolq',) for r in spec[t]['rows'][128:]}
    for sp in ['train','test']:
        pool=d.split('boolq',sp)['Instances']
        if sp=='test':seen.update(norm(q['input']) for q in d.split('boolq','train')['Instances'])
        counts=Counter()
        for i in np.random.default_rng(334 if sp=='train' else 335).permutation(len(pool)):
            i=int(i);b=pool[i];body=b['input'];truth=b['output']=='True'
            if counts[truth]>=32 or norm(body) in seen or len(seq(body))>150:continue
            seen.add(norm(body));counts[truth]+=1
            for yes in (False,True):
                candidate=['No','Yes'][yes];x=body+'\ncandidate answer: '+candidate
                for k in ([sum(counts.values())%2] if sp=='train' else [0,1]):
                    pair=(TEST_Q if sp=='test' else TRAIN_Q)[k]
                    for j in (0,1):
                        gold=str(truth if j==0 else truth==yes)
                        add(sp,j,i,f'v{k}_{candidate}',pair[j]+(RULE if sp=='test' and k==1 else ''),x,gold,candidate,k)
                    if sp=='test' and k==1:assert sorted(z[-1])==sorted(z[-2]),(z[-1][:52],z[-2][:52])
            if sum(counts.values())==64:break
        assert counts=={True:32,False:32}
    assert len(samples)==len({u[:3] for u in samples})==640
    return meta,z,samples
@torch.inference_mode()
def main():
    torch.set_num_threads(5);check_model()
    meta,z,samples=get(AutoTokenizer.from_pretrained(C/'t5',local_files_only=True))
    save('field_queries.csv',meta)
    if '--decode' in sys.argv:
        import decode
        decode.instances=lambda:samples
        decode.main({k:{r[:3] for r in samples} if k in KEYS else set() for k in d.ORDER},dest=str(H/'field_decode.csv'))
        return
    enc=T5EncoderModel.from_pretrained(C/'t5',local_files_only=True).eval().to(DEVICE)
    arr={k:np.zeros((len(z),1024),np.float32) for k in ('full','head')}
    hs=np.zeros((len(z),max(r['hlen'] for r in meta),1024),np.float32)
    for ix,ids,mask in batches(z,range(len(z)),limit=2400):
        hidden=enc(input_ids=ids,attention_mask=mask).last_hidden_state.cpu().numpy()
        for j,i in enumerate(ix):
            for k,l in [('full','length'),('head','hlen')]:arr[k][i]=hidden[j,:meta[i][l]].mean(0)
            n=meta[i]['hlen'];hs[i,:n]=hidden[j,:n]
    np.savez(D/'field.npz',**arr,hs=hs,tag=digest(H/'field_queries.csv'))
    print('done',len(meta),len(samples))
if __name__=='__main__':main()
