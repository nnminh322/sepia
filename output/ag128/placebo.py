"""Exploratory Amazon-only control, added after observing A-F. Do not pool with A-G."""
from train import *
from collections import defaultdict

def permutation(rows):
    cells=defaultdict(list)
    source=np.arange(128)
    for i,r in enumerate(rows):
        if r['F']:cells[r['F'],r['gold']].append(i)
    rng=np.random.default_rng(788)
    for group in cells.values():
        order=rng.permutation(group)
        assert len(order)>1
        source[order]=np.roll(order,1)
    assert sorted(source.tolist())==list(range(128))
    for i,j in enumerate(source):
        assert (i!=j)==bool(rows[i]['F'])
        assert rows[i]['y']==rows[j]['y'] and rows[i]['F']==rows[j]['F']
    return source

def run():
    rows,files=load('amazon')
    source=permutation(rows)
    (DIR/'amazon_placebo.json').write_text(json.dumps(source.tolist()))
    for row in rows:
        row['H']=row['F']
        row['coef']['H']=row['coef']['F']
    # Keep F's recipient-side weight, including its original kappa, even when swapping logits.
    permuted={k:v[source] for k,v in files.items() if k!='base'}
    train(T5(),'amazon','H',rows,permuted)

if __name__=='__main__':run()
