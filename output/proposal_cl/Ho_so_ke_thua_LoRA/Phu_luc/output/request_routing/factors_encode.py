from stress_encode import *
FRESH=[
 ('Taking sentence 1 as given, is it guaranteed that sentence 2 is {}?',
  'Taking sentence 1 as given, can we rule out that sentence 2 is {}?',('true','false')),
 ('Do the facts in the first sentence establish that the second is {}?',
  'Do the facts in the first sentence exclude the possibility that the second is {}?',('correct','incorrect')),
 ('Does the premise prove that the hypothesis is {}?',
  'Does the premise disprove that the hypothesis is {}?',('accurate','inaccurate')),
 ('Given the first statement, is the second bound to be {}?',
  'Given the first statement, is there no way the second could be {}?',('valid','invalid')),
]
@torch.inference_mode()
def main():
    torch.set_num_threads(5);check_model()
    tok=AutoTokenizer.from_pretrained(C/'t5',local_files_only=True)
    seq=lambda s:tok.encode(s,add_special_tokens=False,verbose=False)
    tr=d.split('mnli','train')['Instances']; te=d.split('mnli','test')['Instances']
    used={int(q['index']) for f in ('queries.csv','stress_queries.csv','coverage_queries.csv') for q in csv.DictReader((H/f).open())
          if q['split'] not in ('train','aux','direct')}
    used|={int(q['index']) for q in json.loads((H.parent/'o4_direct/design.json').read_text())['tasks']['mnli']['rows'][128:]}
    norm=lambda x:' '.join(x.lower().split())
    taken={norm(t['input']) for t in tr}|{norm(te[i]['input']) for i in used}
    counts=Counter();rows=[];tokens=[]
    for i in np.random.default_rng(251229).permutation(len(te)):
        i=int(i);x=te[i]['input'];g=te[i]['output']
        if norm(x) in taken or g not in (*TASK,'neutral') or counts[g]>=12 or len(seq(x))>100:continue
        taken.add(norm(x));counts[g]+=1
        for k,frame in enumerate(FRESH):
            for neg in (0,1):
                for j in (0,1):
                    head=frame[neg].format(frame[2][neg^j])+' Reply Yes or No.'
                    z=seq(head+'\n'+x+'\nOutput: ')+[1]
                    assert z[:len(seq(head))]==seq(head)
                    rows.append(dict(split=['must','impossible'][neg],index=i,frame=k,task=j,head=head,hlen=len(seq(head)),
                                     hash=hashlib.sha256(x.encode()).hexdigest(),length=len(z)))
                    tokens.append(z)
        if sum(counts.values())==36:break
    assert len(rows)==576
    save('factors_queries.csv',rows)
    model=T5EncoderModel.from_pretrained(C/'t5',local_files_only=True).eval().to(DEVICE)
    store={k:np.zeros((len(rows),1024),dtype=np.float32) for k in ['head','full']}
    for ix,ids,mask in batches(tokens,range(len(tokens)),limit=2560):
        z=model(input_ids=ids,attention_mask=mask).last_hidden_state.cpu().numpy()
        for j,i in enumerate(ix):
            for k,l in [('head','hlen'),('full','length')]:store[k][i]=z[j,:rows[i][l]].mean(0)
    np.savez(D/'factors.npz',tag=digest(H/'factors_queries.csv'),**store)
    print('done',len(rows))
if __name__=='__main__':main()
