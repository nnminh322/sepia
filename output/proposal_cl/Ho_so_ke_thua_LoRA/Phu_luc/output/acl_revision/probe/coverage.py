"""A diagnostic upper bound for literal lists, not a general extraction model."""
from features import *
def contains(s,labels):
    return all(re.search(r'(?<!\w)'+re.escape(v.casefold())+r'(?!\w)',s.casefold()) for v in labels)
def run():
    records=[]
    for t in ORDER:
        tr=d.split(t,'train')
        te=d.split(t,'test')
        labels=sorted(set(q['output'] for q in tr['Instances']))
        head=next(iter(te['Definition']),'').strip()
        full=int(contains(head,labels))
        records.append(dict(task=t,n=len(te['Instances']),labels=' | '.join(labels),full_literal=full,definition=head))
    save(H/'literal.csv',records)
    print('all labels literal in Definition:',[r['task'] for r in records if r['full_literal']])
    print('count',sum(r['n']*r['full_literal'] for r in records),sum(r['n'] for r in records))
if __name__=='__main__':run()
