"""Two-stage stress test. Add a truly unseen classifier as an action.
Its historical flip count is unknown. The learner charges the full exposed
correct count for that action. Compare to a simpler gate with the same budget.
"""
from policy import (HERE, PAIRS, SEEDS, LABELS, BUDGETS, choices, ledger, register, load,
                    freq, normal_eq, transfer_cost, solve, csv, np)


def expand(old, task, seed):
    gen, p, hits, size = old
    fit, val, _ = load(task, seed)
    free = np.linalg.solve(*normal_eq(fit, len(LABELS[task])))
    take = freq(fit[2]) > p
    x, y, r = val
    b, _ = choices(x, gen)
    valid = take[r] & (np.dot(x, free).argmax(1) == y)
    rewards = ledger(val, gen)[take].sum(axis=0)
    gain = np.column_stack([rewards, np.bincount(b[valid], minlength=len(rewards))])
    cost = transfer_cost(hits, np.zeros(hits.shape[:2], dtype=int), take)
    # Previous policy is always rank 0. An arbitrary unseen answer can lose
    # anywhere from 0 to every previously correct example in this state.
    upper = np.column_stack([cost, hits[take, :, 0].sum(axis=0)])
    models = {}
    m = gen.shape[1]
    for method, options in [('gate', [0, m]), ('menu', list(range(m))),
                            ('menu+free', list(range(m + 1)))]:
        ids = np.asarray(options)
        for limit in BUDGETS:
            cap = int(size * limit)
            pick = solve(gain[:, ids], upper[:, ids], cap)
            assert pick is not None
            policy = ids[pick]
            bound = upper[np.arange(len(policy)), policy].sum()
            assert bound <= cap
            models[method, limit] = policy, int(bound)
    return take, free, models


def audit(source, target, seed, old, take, free, models):
    gen, _, _, n = old
    _, cal, src = load(source, seed)
    _, _, dst = load(target, seed)

    def assess(split, policy):
        x, y, r = split
        b, ranks = choices(x, gen)
        table = np.column_stack((ranks, np.dot(x, free).argmax(1)))
        used = np.where(take[r], policy[b], 0)
        pred = table[np.arange(len(y)), used]
        return int(np.sum((ranks[:, 0] == y) & (pred != y))), 100*np.mean(pred == y)

    for (kind, limit), (policy, bound) in models.items():
        actual, _ = assess(cal, policy)
        assert actual <= bound
        if kind == 'menu':
            assert actual == bound
        flips, old_score = assess(src, policy)
        _, new_score = assess(dst, policy)
        yield dict(source=source,target=target,seed=seed,method=kind,budget_pct=100*limit,
                   cal_n=n,cal_upper=bound,cal_actual=actual,cal_upper_pct=100*bound/n,
                   cal_actual_pct=100*actual/n,old_flip_pct=100*flips/len(src[1]),
                   old_after_pct=old_score,new_after_pct=new_score)


def main():
    rows = []
    for a, b in PAIRS:
        for source, target in ((a, b), (b, a)):
            for seed in SEEDS:
                old = register(source, seed)
                take, free, models = expand(old, target, seed)
                rows.extend(audit(source, target, seed, old, take, free, models))
    with (HERE/'free_results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print('method budget cal_upper cal_actual audit_flip acc_old acc_new audit_excess')
    for method in ['menu', 'gate', 'menu+free']:
        for limit in BUDGETS:
            group = [r for r in rows if r['method'] == method and r['budget_pct'] == 100*limit]
            means = [np.mean([r[k] for r in group]) for k in
                     ['cal_upper_pct','cal_actual_pct','old_flip_pct','old_after_pct','new_after_pct']]
            print(method, 100*limit, *(round(float(v), 3) for v in means),
                  sum(r['old_flip_pct'] > 100*limit + 1e-8 for r in group))
    print('Checked', len(rows), 'historical upper bounds.')


if __name__ == '__main__':
    main()
