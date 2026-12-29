"""Privileged replay diagnostic only. It intentionally violates no-replay.
Match sample counts across exposed, random and unaffected old-correct groups.
Choose lambda solely by routed current validation accuracy, before audit.
"""
from pilot import HERE, PAIRS, SEEDS, LABELS, GRID, load, freq, normal_eq, csv, np


def run(source, target, seed):
    old_fit, (xc, yc, cc), old_test = load(source, seed)
    new_fit, (xv, yv, cv), new_test = load(target, seed)
    k = len(LABELS[source])
    prior = np.linalg.solve(*normal_eq(old_fit, k))
    a, b = normal_eq(new_fit, k)
    base = np.linalg.solve(a, b)
    take = freq(new_fit[2]) > freq(old_fit[2])
    good = np.dot(xc, prior).argmax(1) == yc
    groups = {'captured': np.flatnonzero(good & take[cc]),
              'unchanged': np.flatnonzero(good & ~take[cc]),
              'random': np.flatnonzero(good)}
    count = min(map(len, groups.values()))
    if not count:
        return []
    rng = np.random.default_rng(seed)
    v0 = np.dot(xv, prior).argmax(1)

    def val_correct(w):
        return int(np.sum(np.where(take[cv], np.dot(xv,w).argmax(1), v0) == yv))

    # A diagnostic comparison under the same current validation tolerance.
    floor = val_correct(base) - len(yv)//100
    selected = {'no_replay': (0., base)}
    for name, population in groups.items():
        idx = rng.choice(population, size=count, replace=False)
        x = xc[idx]
        g, h = np.dot(x.T,x)/count, np.dot(x.T,np.eye(k)[yc[idx]])/count
        selected[name] = (0., base)
        for lam in GRID[1:]:
            w = np.linalg.solve(a + lam*g, b + lam*h)
            if val_correct(w) >= floor:
                selected[name] = (lam, w)

    def audit(split, w):
        x, y, c = split
        prev = np.dot(x,prior).argmax(1)
        curr = np.where(take[c], np.dot(x,w).argmax(1), prev)
        return 100*np.mean((prev==y) & (curr!=y)), 100*np.mean(curr==y)

    rows = []
    for name, (lam, w) in selected.items():
        flips, old_acc = audit(old_test,w)
        new_acc = audit(new_test,w)[1]
        rows.append(dict(source=source,target=target,seed=seed,method=name,
                         matched_count=count,lam=lam,new_val_pct=100*val_correct(w)/len(yv),
                         old_flip_pct=flips,old_after_pct=old_acc,new_after_pct=new_acc))
    return rows


if __name__ == '__main__':
    rows = []
    for a,b in PAIRS:
        for source,target in ((a,b),(b,a)):
            for seed in SEEDS:
                rows.extend(run(source,target,seed))
    with (HERE/'oracle_results.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for method in ['no_replay','captured','random','unchanged']:
        rr = [r for r in rows if r['method']==method]
        print(method,len(rr),'median n',np.median([r['matched_count'] for r in rr]),
              'nonzero strength',sum(r['lam']>0 for r in rr),
              'flips/old/new/val',*[round(float(np.mean([r[k] for r in rr])),3)
                 for k in ['old_flip_pct','old_after_pct','new_after_pct','new_val_pct']])
