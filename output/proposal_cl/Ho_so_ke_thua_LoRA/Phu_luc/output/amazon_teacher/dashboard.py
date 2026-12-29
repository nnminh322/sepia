"""Make a self-contained comparison of aggregate effects and all matched student pairs."""
from pathlib import Path
import json,csv
HERE=Path(__file__).resolve().parent
def read(n):
    with (HERE/f'{n}.csv').open() as f:return list(csv.DictReader(f))
data={key:read(key) for key in ['contrasts','pairs','runs','teacher_scores']}
for key in ['contrasts','pairs','runs']:
    data[key].extend(r for r in read('shuffle/'+key) if key=='runs' or 'shuffle' in r['contrast'])
text=(HERE/'viewer.template').read_text()
assert text.count('@@DATA@@')==1
(HERE/'compare.html').write_text(text.replace('@@DATA@@',json.dumps(data,separators=(',',':'))))
