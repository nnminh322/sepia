"""Score one real MNLI checkpoint for each seed, independently of the router."""
from data import *
sys.path.insert(0,str(H.parent/'o4_sequential'))
from inference import Predictor,T5,WORK
from tokenizers import Tokenizer

def main():
    te=d.split('mnli','test')
    tests={int(r['index']):r for r in csv.DictReader((H/'queries.csv').open()) if r['split']=='new'}
    tok=Tokenizer.from_file(str(WORK/'t5/tokenizer.json'))
    ids=[]
    for i,r in tests.items():
        item=te['Instances'][i]
        assert hashlib.sha256(item['input'].encode()).hexdigest()==r['hash'] and r['gold']==item['output']
        ids.append(tok.encode(d.make('mnli',item,te,'original')).ids)
    assert len(ids)==96
    model=T5()
    result=[]
    for seed in (7,27,47):
        file=H.parent/'o4_sequential/models'/f'{seed}.npz'
        tag=digest(file)
        system=Predictor(model,file)
        pred,_=system.evaluate('mnli',ids)
        correct=0
        for (i,r),p in zip(tests.items(),pred):
            guess=list(system.code['mnli'])[p]
            result.append(dict(seed=seed,index=i,gold=r['gold'],pred=guess,model=tag))
            correct+=int(guess==r['gold'])
        print(seed,correct,len(pred))
    save('mnli.csv',result)
if __name__=='__main__':main()
