"""Decode every newly required old-input/receiver pair and summarize sequential EM loss."""
from design import *
from collections import defaultdict,Counter
from src.sigroute.evaluation.metrics_text import normalize_answer as norm
METHODS=['maha','multi','sig']

def events(history):
    last={}
    needed=defaultdict(set)
    for r in history:
        key=r['task'],int(r['index']),r['prompt']
        if key in last:
            old=last[key]
            for m in METHODS:
                if r[m]!=old[m]:
                    if m=='sig':assert r[m]==r['added']
                    for k in (r['prompt'],'original'):
                        for expert in (r[m],old[m]):
                            needed[expert].add((r['task'],int(r['index']),k))
        last[key]=r
    return needed

def main():
    hist=read('history.csv')
    missing=events(hist)
    assert len(read('answers.csv'))>0
    for r in read('answers.csv'):
        missing[r['expert']].discard((r['task'],int(r['index']),r['prompt']))
    expected=sum(len(x) for x in missing.values())
    print('additional decodes',expected,flush=True)
    if expected and not (HERE/'extra.csv').exists():
        import decode
        decode.main(missing,'extra.csv')
    allrows=read('answers.csv')+(read('extra.csv') if expected else [])
    lookup={(r['task'],r['index'],r['prompt'],r['expert']):r for r in allrows}
    assert len(lookup)==len(allrows)
    vocab={t:{norm(r['output']) for r in split(t,'train')['Instances']} for t in ORDER}
    changes=[]
    last={}
    for r in hist:
        t,i,k=r['task'],r['index'],r['prompt']
        key=t,i,k
        if key in last:
            prev=last[key]
            assert int(prev['stage'])+1==int(r['stage'])
            for m in METHODS:
                if r[m]==prev[m]:continue
                rec=dict(task=t,index=i,prompt=k,router=m,stage=r['stage'],added=r['added'],
                         before=prev[m],after=r[m],new_wins=int(r[m]==r['added']),
                         schema_ok=int(vocab[t]==vocab[r[m]]))
                for label,version in [('both',k),('fixed','original')]:
                    old=lookup[t,i,version,prev[m]]
                    new=lookup[t,i,version,r[m]]
                    assert old['gold']==new['gold']
                    rec[label+'_delta']=int(new['em'])-int(old['em'])
                    rec[label+'_gold']=new['gold']
                    rec[label+'_old']=old['prediction']
                    rec[label+'_new']=new['prediction']
                    rec[label+'_uncovered']=int(new['gold'] not in vocab[r[m]])
                changes.append(rec)
        last[key]=r
    save('switches.csv',changes)
    for m in METHODS:
        for step in ('all','7'):
            for kind in ['original','A','B','shared']:
                rows=[r for r in changes if r['router']==m and (step=='all' or r['stage']==step) and r['prompt']==kind]
                print(m,step,kind,len(rows),sum(r['both_delta']<0 for r in rows),sum(r['both_delta']>0 for r in rows),sum(r['fixed_delta'] for r in rows))
if __name__=='__main__':main()
