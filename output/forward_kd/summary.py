"""Descriptive results. Rows for different seeds reuse raw examples."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent


def groups(file,key):
    g=defaultdict(list)
    with (HERE/file).open() as f:
        for r in csv.DictReader(f):
            g[key(r)].append(r)
    return g


def vals(group,metric):
    return np.array([float(row[metric]) for row in group])


def main():
    ranks=groups('rankings.csv',lambda r:(r['seed'],r['target']))
    outcomes=groups('outcomes.csv',lambda r:r['method'])
    assert len(ranks)==40 and all(len(r)==7 for r in ranks.values())
    print('Mean within-episode Spearman and exact winner counts out of 40')
    for key in ['score','direct','centroid','teacher_acc']:
        for metric in ['gain_probe','gain_first','gain_final']:
            pairs=[(vals(g,key),vals(g,metric)) for g in ranks.values() if np.ptp(vals(g,key))>0]
            rho=[spearmanr(x,y).statistic for x,y in pairs]
            print(key,metric,len(pairs),round(float(np.mean(rho)),3),sum(int(x.argmax()==y.argmax()) for x,y in pairs))
    print('Method, probe CE, independent CE at first and final step, final accuracy, final CE wins vs CE/ties/losses')
    for method,g in outcomes.items():
        assert [(v['seed'],v['target']) for v in g]==list(ranks)
        delta=vals(g,'final_loss')-vals(outcomes['ce'],'final_loss')
        print(method, *(round(float(vals(g,k).mean()),5) for k in ['probe_loss','first_loss','final_loss','accuracy']),
              int((delta<0).sum()),int((delta==0).sum()),int((delta>0).sum()))
    print('Selected CE instead of teacher:',sum(1 for r in outcomes['query'] if r['donor']=='ce'))
    print('Same as direct gradient:',sum(a['donor']==b['donor'] for a,b in zip(outcomes['query'],outcomes['direct_gradient'])))
    print('Task: accuracy (query, CE, shuffled), mean CE advantage (CE minus query)')
    for t in dict.fromkeys(r['target'] for r in outcomes['query']):
        g={k:[r for r in rows if r['target']==t] for k,rows in outcomes.items()}
        print(t,*(round(float(vals(g[k],'accuracy').mean()),2) for k in ['query','ce','shuffle_selected']),
              round(float((vals(g['ce'],'final_loss')-vals(g['query'],'final_loss')).mean()),4))


if __name__=='__main__':
    main()
