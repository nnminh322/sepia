"""Create a single offline results viewer from independently validated measurements."""
import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def rows(name):
    with (ROOT/name).open(newline='') as f:
        return list(csv.DictReader(f))

data={'runs':rows('by_seed.csv'),'tasks':rows('by_task.csv'),'stages':rows('stages.csv'),
      'tests':[r for r in rows('contrasts.csv') if r['scope']=='after_mnli']}
source=(ROOT/'viewer.template').read_text()
(ROOT/'compare.html').write_text(source.replace('/*DATA*/',json.dumps(data,ensure_ascii=False,separators=(',',':'))))
