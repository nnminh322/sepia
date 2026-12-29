"""Build the offline O4 report directly from the audited tables."""
from pathlib import Path
import csv,json
folder=Path(__file__).resolve().parent
def read(name):
    with (folder/(name+'.csv')).open() as f:return list(csv.DictReader(f))
data={name:read(name) for name in ('by_task','by_seed','macro')}
if (folder/'draws/summary.csv').exists():
    data['draws']=read('draws/by_task')
    data['draw_summary']=read('draws/summary')
template=(folder/'viewer.template').read_text()
assert template.count('@@DATA@@')==1
(folder/'compare.html').write_text(template.replace('@@DATA@@',json.dumps(data,separators=(',',':'))))
