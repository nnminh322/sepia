from pilot import *
import tarfile
def audit():
    r={(a['split'],a['id']):(i,a) for i,a in enumerate(data)}
    assert len(r)==len(data)
    found=[]
    with tarfile.open(W/'sgd.tgz') as tar:
        for m in tar:
            match=re.search(r'/(train|test)/dialogues_\d+.json$',m.name)
            if not match:continue
            split='support' if match[1]=='train' else 'eval'
            for a in json.load(tar.extractfile(m)):
                seen=set()
                for i,u in enumerate(a['turns']):
                    if u['speaker']!='USER':continue
                    t=a['dialogue_id']+'_'+str(i)
                    s=[f['state']['active_intent'] for f in u['frames']]
                    if (split,t) in r:
                        j,row=r[split,t];label=row['label']
                        assert s==[label] and u['utterance'].strip()==row['q']
                        found.append(dict(row=j,split=split,seen=int(label in seen),last=int(label in last),multiple=int(len(last)>1)))
                    last=s;seen.update(s)
    assert len(found)==len(data)
    print(collections.Counter(tuple(a.values())[1:] for a in found))
    save(str(outdir/'audit'),sorted(found,key=lambda a:a['row']))
if __name__=='__main__':audit()
