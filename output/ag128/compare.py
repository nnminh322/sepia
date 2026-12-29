"""Offline viewer for the paired comparisons in contrasts.csv."""
from pathlib import Path
import csv,json
root=Path(__file__).resolve().parent
def read(name):
    with (root/name).open() as f:return list(csv.DictReader(f))
def page(scores,contrasts):
    source=(root/'viewer.template').read_text()
    assert source.count('__DATA__')==1
    return source.replace('__DATA__',json.dumps([scores,contrasts],ensure_ascii=False))
if __name__=='__main__':
    (root/'compare.html').write_text(page(read('scores.csv'),read('contrasts.csv')))
