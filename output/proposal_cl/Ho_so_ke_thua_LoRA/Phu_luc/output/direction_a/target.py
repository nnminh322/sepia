"""Diagnostic 2. Supervised scores on reassigned, previously correct examples.
Run from repo root with python3 output/direction_a/target.py.
Reuses the feature space, router, data and seeds of pilot.py. Uses its earlier
results for comparison in analysis only. No old input is passed to expand().
"""
from pilot import (HERE, PAIRS, SEEDS, LABELS, D, K, GRID, load, freq, normal_eq)
import csv
import numpy as np
from scipy.stats import spearmanr


def register(task, seed):
    fit, cal, _ = load(task, seed)
    n_labels = len(LABELS[task])
    w = np.linalg.solve(*normal_eq(fit, n_labels))
    x, y, c = cal
    good = np.dot(x, w).argmax(1) == y
    counts = np.bincount(c[good], minlength=K)
    stats = {}
    for k in np.flatnonzero(counts >= 2):
        subset = good & (c == k)
        a, b = x[subset], np.eye(n_labels)[y[subset]]
        stats[k] = (len(a), np.dot(a.T, a), np.dot(a.T, b))
    return w, freq(fit[2]), counts, stats


def aggregate(stats, mask, n_labels):
    n = 0
    g, h = np.zeros((D, D)), np.zeros((D, n_labels))
    for k, (num, gram, cross) in stats.items():
        if mask[k]:
            n += num
            g += gram
            h += cross
    return n, g / max(1, n), h / max(1, n)


def expand(old, task, seed):
    _, p0, counts, stats = old
    fit, val, _ = load(task, seed)
    take = freq(fit[2]) > p0
    k = len(LABELS[task])
    a, b = normal_eq(fit, k)
    protected, gc, hc = aggregate(stats, take, k)
    eligible = counts[take].sum()
    models = {}
    for method, mask in [('captured', take), ('global', np.ones(K, bool)), ('unchanged', ~take)]:
        n, g, h = aggregate(stats, mask, k)
        for lam in GRID:
            w = np.linalg.solve(a + lam * g, b + lam * h)
            assert np.isfinite(w).all()
            loss = 1. + np.sum(w * (np.dot(gc, w) - 2 * hc)) if protected else 0.
            upper_count = eligible - protected + protected * min(1., 2 * loss)
            val_acc = np.mean(np.dot(val[0], w).argmax(1) == val[1])
            models[method, lam] = w, loss, upper_count, val_acc, n
    return take, models


def audit(source, target, seed, old, take, models):
    w0, _, _, stats = old
    _, (xc, yc, cc), (x, y, c) = load(source, seed)
    _, _, (X, Y, C) = load(target, seed)
    good = np.dot(xc, w0).argmax(1) == yc
    eligible = good & take[cc]
    covered = eligible & np.isin(cc, list(stats))
    labels = np.eye(w0.shape[1])[yc[covered]]
    prev = np.dot(x, w0).argmax(1)
    exposed = take[c] & (prev == y)
    fallback = np.dot(X, w0).argmax(1)
    for (method, lam), (w, loss, upper, val_acc, n_reg) in models.items():
        direct = np.sum((np.dot(xc[covered], w) - labels) ** 2) / max(1, covered.sum())
        assert abs(loss - direct) < 1.e-10
        cal_flips = np.sum(eligible & (np.dot(xc, w).argmax(1) != yc))
        assert cal_flips <= upper + 1.e-8
        out, new = np.dot(x, w).argmax(1), np.dot(X, w).argmax(1)
        flips = np.sum(exposed & (out != y))
        yield dict(source=source, target=target, seed=seed, method=method, lam=lam,
                   summary_eligible=int(eligible.sum()), summary_used=int(covered.sum()),
                   regularized_n=n_reg, target_mse=loss, identity_error=abs(loss-direct),
                   cal_flip_upper=upper, cal_flips=int(cal_flips),
                   audit_exposed=int(exposed.sum()), audit_flips=int(flips),
                   old_n=len(y), old_flip_pct=100*flips/len(y),
                   old_after_pct=100*np.mean(np.where(take[c], out, prev) == y),
                   new_after_pct=100*np.mean(np.where(take[C], new, fallback) == Y),
                   new_native_pct=100*np.mean(new == Y), new_native_val_pct=100*val_acc)


def summarize(rows):
    print('Maximum discrepancy', max(r['identity_error'] for r in rows))
    for method in ['captured', 'global', 'unchanged']:
        for strength in GRID:
            group = [r for r in rows if r['method'] == method and r['lam'] == strength]
            avg = [np.mean([r[key] for r in group]) for key in
                   ['old_flip_pct', 'old_after_pct', 'new_after_pct', 'new_native_pct']]
            print(method, strength, *(round(float(x), 3) for x in avg),
                  'pooled cal bound vs eligible',round(sum(r['cal_flip_upper'] for r in group), 2),
                  sum(r['summary_eligible'] for r in group))
    for file, key in [('pilot_results.csv', 'covered_mse'), ('target_results.csv', 'target_mse')]:
        with (HERE / file).open() as f:
            base = [r for r in csv.DictReader(f) if r['method'] == 'captured' and float(r['lam']) == 0
                    and int(r['summary_used']) and int(r['audit_exposed'])]
        a = [float(r[key]) for r in base]
        b = [int(r['audit_flips']) / int(r['audit_exposed']) for r in base]
        print('Across runs, no penalty, descriptive only', key, len(base), spearmanr(a, b).statistic)


def main():
    rows = []
    for left, right in PAIRS:
        for source, target in ((left, right), (right, left)):
            for seed in SEEDS:
                old = register(source, seed)
                take, models = expand(old, target, seed)
                rows.extend(audit(source, target, seed, old, take, models))
    with (HERE / 'target_results.csv').open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    summarize(rows)


if __name__ == '__main__':
    main()
