from stress_encode import *
DIRECT=[
 ('Is the second claim a logical consequence of the first?', 'Is the second claim incompatible with the first?'),
 ('Assume sentence 1. Are we forced to accept sentence 2?', 'Assume sentence 1. Are we forced to reject sentence 2?'),
 ('Given the opening statement, would the next assertion have to be true?', 'Given the opening statement, would the next assertion have to be false?'),
 ('Does the first sentence prove the second?', 'Does the first sentence disprove the second?'),
]
TEST=[
 (None,None,('true','false')),
 ('Given the first statement, is it {modal} for the second statement to be {value}?',('necessary','impossible'),('correct','incorrect')),
 ('If the premise holds, is it {modal} that the hypothesis is {value}?',('inevitable','impossible'),('right','wrong')),
 ('If sentence 1 is true, is it {modal} that sentence 2 is {value}?',('certain','impossible'),('true','false')),
]
def prompt(k,neg,j):
    template,modals,words=TEST[k]
    if k==0:
        return ('Assuming sentence 1, is it impossible that sentence 2 is ' if neg
                else 'Assuming sentence 1, must sentence 2 be ')+words[neg^j]+'?'
    return template.format(modal=modals[neg],value=words[neg^j])
def prep():
    tok=AutoTokenizer.from_pretrained(C/'t5',local_files_only=True)
    ref=list(csv.DictReader((H/'stress_queries.csv').open()))
    tr=d.split('mnli','train')['Instances']
    te=d.split('mnli','test')['Instances']
    used={int(q['index']) for f in ('stress_queries.csv','queries.csv') for q in csv.DictReader((H/f).open())
          if q['split'] not in ('train','aux')}
    used|={int(q['index']) for q in json.loads((H.parent/'o4_direct/design.json').read_text())['tasks']['mnli']['rows'][128:]}
    norm=lambda x:' '.join(x.lower().split())
    taken={norm(t['input']) for t in tr}|{norm(te[i]['input']) for i in used}
    rows=[];tokens=[]
    def seq(s):return tok.encode(s,add_special_tokens=False,verbose=False)
    def add(split,i,k,j,question,x):
        h=question+' Reply Yes or No.'
        z=seq(h+'\n'+x+'\nOutput: ')+[1]
        assert z[:len(seq(h))]==seq(h)
        rows.append(dict(split=split,index=i,frame=k,task=j,head=h,hlen=len(seq(h)),
                         hash=hashlib.sha256(x.encode()).hexdigest(),length=len(z)))
        tokens.append(z)
    for r in ref[:256]:
        i,k,j=(int(r[s]) for s in ('index','frame','task'))
        k=(k+2)%4
        add('direct',i,k,j,DIRECT[k][j],tr[i]['input'])
    counts=Counter()
    for i in np.random.default_rng(251228).permutation(len(te)):
        i=int(i);x=te[i]['input'];g=te[i]['output']
        if norm(x) in taken or g not in (*TASK,'neutral') or counts[g]>=12 or len(seq(x))>100:continue
        taken.add(norm(x));counts[g]+=1
        for k in range(4):
            for neg in (0,1):
                for j in (0,1):add(['must','impossible'][neg],i,k,j,prompt(k,neg,j),x)
        if sum(counts.values())==36:break
    assert len(rows)==832
    save('coverage_queries.csv',rows)
    return rows,tokens
@torch.inference_mode()
def main():
    torch.set_num_threads(5);check_model()
    meta,tokens=prep()
    model=T5EncoderModel.from_pretrained(C/'t5',local_files_only=True).eval().to(DEVICE)
    width=max(map(len,tokens))
    h=np.lib.format.open_memmap(D/'cover_h.npy',mode='w+',dtype=np.float32,shape=(len(tokens),width,1024))
    for ix,ids,mask in batches(tokens,range(len(tokens)),limit=2560):
        z=model(input_ids=ids,attention_mask=mask).last_hidden_state.cpu().numpy()
        for j,i in enumerate(ix):h[i,:len(tokens[i])]=z[j,:len(tokens[i])]
    h.flush()
    np.savez(D/'cover_tag.npz',tag=digest(H/'coverage_queries.csv'),source=digest(H/'coverage.py'))
    print('done',len(meta),width)
if __name__=='__main__':main()
