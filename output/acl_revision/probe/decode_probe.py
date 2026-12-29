"""Evaluate the two-centroid diagnostic without supplying an output list to the selector at test."""
from features import *
from contract import build
from collections import defaultdict

def main():
    from src.sigroute.evaluation.metrics_text import normalize_answer as norm
    records=[r for r in build() if r['template']=='B']
    tests={(r['task'],str(r['index']),r['intent']):r for r in records}
    answers={(a['task'],a['index'],a['prompt'],a['expert']):a for a in read(H/'contract_generations.csv')}
    choice=[q for q in read(H/'diagnostic_detail.csv') if q['fit']=='both']
    requests=defaultdict(set)
    first={'two':'imdb','five':'yelp'}
    ranks={(r['task'],r['index'],r['intent']):r for r in read(H/'diagnostic_rank.csv')}
    choice=[dict(**r,ranking=m) for r in choice for m in ('earliest','sig')]
    def expert_for(q):
        if q['ranking']=='earliest':return first[q['guess']]
        return ranks[q['task'],q['index'],q['intent']][q['guess']]
    for q in choice:
        t,i,k=q['task'],q['index'],q['intent']
        expert=expert_for(q)
        key=t,i,tests[t,i,k]['kind'],expert
        if key not in answers:requests[expert].add((t,int(i),key[2]))
    if requests:
        if '--report' not in sys.argv:
            import decode
            decode.instances=lambda:[(r['task'],r['index'],r['kind'],r['gold'],r['prompt']) for r in records]
            decode.main(requests,dest=str(H/'diagnostic_extra.csv'))
        for p in read(H/'diagnostic_extra.csv'):
            answers[p['task'],p['index'],p['prompt'],p['expert']]=p
    out=[]
    for q in choice:
        t,i,k=q['task'],q['index'],q['intent']
        expert=expert_for(q)
        r=tests[t,i,k]
        p=answers[t,i,r['kind'],expert]
        assert p['gold']==norm(r['gold'])
        out.append(dict(**q,expert=expert,gold=p['gold'],prediction=p['prediction'],em=int(p['prediction']==p['gold'])))
    save(H/'diagnostic_decoded.csv',out)
    for enc in ('lookup','t5'):
        for m in ('earliest','sig'):
            v=[r for r in out if r['encoder']==enc and r['ranking']==m]
            assert len(v)==192
            print(enc,m,len(v),sum(r['em'] for r in v))
if __name__=='__main__':main()
