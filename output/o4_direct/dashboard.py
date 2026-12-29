"""Export the O4 transfer matrix as a standalone file."""
from pathlib import Path
import csv,json
h=Path(__file__).resolve().parent
def load(key):
    with (h/(key+'.csv')).open() as f:return list(csv.DictReader(f))
d=json.loads((h/'design.json').read_text())
data=dict(order=d['order'],labels={t:x['labels'] for t,x in d['tasks'].items()},
          **{key:load(key) for key in ('matrix','groups','summary')})
if (h/'source_seeds.csv').exists() and (h/'amazon_draws.csv').exists():
    data.update(rep=load('source_seeds'),amazon=load('amazon_draws'))
template=(h/'viewer.template').read_text()
assert template.count('@@DATA@@')==1
(h/'compare.html').write_text(template.replace('@@DATA@@',json.dumps(data,separators=(',',':'))))
