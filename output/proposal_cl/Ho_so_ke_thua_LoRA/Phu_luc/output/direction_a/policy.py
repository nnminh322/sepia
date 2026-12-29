"""Exact old negative-flip counts for finite candidate policies.
Run with python3 output/direction_a/policy.py. See method.md for assumptions.
This diagnostic reuses the two-task splits and routing rule of pilot.py.
"""
from pilot import HERE, PAIRS, SEEDS, LABELS, K, load, freq, normal_eq
import csv
import numpy as np
from itertools import product

BUDGETS = (0., .005, .01, .02, .05, 1.)


def choices(x, generator):
    # The old classifier is frozen before any calibration or expansion.
    ranks = np.argsort(-np.dot(x, generator), axis=1, kind='stable')
    # State determined by top two class IDs. Action selects a rank.
    code = ranks[:, 0] * generator.shape[1] + ranks[:, 1]
    return code, ranks


def ledger(split, generator):
    x, y, r = split
    b, candidates = choices(x, generator)
    m = generator.shape[1]
    hits = np.zeros((K, m*m, m), dtype=np.int64)
    row, j = np.nonzero(candidates == y[:, None])
    np.add.at(hits, (r[row], b[row], j), 1)
    return hits


def register(source, seed):
    fit, cal, _ = load(source, seed)
    gen = np.linalg.solve(*normal_eq(fit, len(LABELS[source])))
    return gen, freq(fit[2]), ledger(cal, gen), len(cal[1])


def transfer_cost(hits, old_policy, take):
    # old_policy[r,b] = rank served immediately before expansion.
    # Works for arbitrary past policies and any number of transitions.
    m = hits.shape[2]
    correct = np.take_along_axis(hits, old_policy[:, :, None], axis=2)
    lost = correct * (old_policy[:, :, None] != np.arange(m))
    return lost[take].sum(axis=0)


def solve(gain, cost, budget):
    # Exact multiple-choice knapsack. One rank per policy state b.
    # Ties prefer smaller estimated harm, then lexicographically earlier ranks.
    paths = {0: (0, ())}
    for values, fees in zip(gain, cost):
        new = {}
        for spent, (reward, path) in paths.items():
            for j in range(len(values)):
                total = spent + int(fees[j])
                if total > budget:
                    continue
                alt = (reward + int(values[j]), path + (j,))
                if total not in new or alt[0] > new[total][0] or (
                        alt[0] == new[total][0] and alt[1] < new[total][1]):
                    new[total] = alt
        paths = new
    if not paths:
        return None
    best = max(paths, key=lambda n: (paths[n][0], -n))
    return np.asarray(paths[best][1])


def expand(old, target, seed):
    gen, p, hits, size = old
    fit, _, _ = load(target, seed)
    take = freq(fit[2]) > p
    gain = ledger(fit, gen)[take].sum(axis=0)
    prev = np.zeros(hits.shape[:2], dtype=int)
    exact = transfer_cost(hits, prev, take)
    global_cost = transfer_cost(hits, prev, np.ones(K, dtype=bool))
    # Control knows the total captured correct count but loses its joint
    # distribution with the policy state. Integer scaling avoids rounding.
    total = int(global_cost[:, 1].sum())
    captured = int(exact[:, 1].sum())
    models = {}
    for limit in BUDGETS:
        cap = int(size * limit)
        for kind, fees, scale in [('joint', exact, 1), ('independent', global_cost * captured, max(1, total))]:
            policy = solve(gain, fees, cap * scale)
            assert policy is not None  # old rank 0 always feasible in stage two
            loss = exact[np.arange(len(policy)), policy].sum()
            if kind == 'joint':
                assert loss <= cap
            models[kind, limit] = policy, int(loss)
    # Explicit current-only baseline, no old score in the tie break.
    policy = gain.argmax(axis=1)
    models['current', 1.] = policy, int(exact[np.arange(len(policy)), policy].sum())
    return take, models


def audit(source, target, seed, old, take, models):
    gen, _, _, size = old
    _, cal, source_eval = load(source, seed)
    target_fit, _, target_eval = load(target, seed)
    free = np.linalg.solve(*normal_eq(target_fit, gen.shape[1]))

    def evaluate(split, policy):
        x, y, r = split
        b, ranks = choices(x, gen)
        rank = np.where(take[r], policy[b], 0)
        served = ranks[np.arange(len(y)), rank]
        return int(((ranks[:, 0] == y) & (served != y)).sum()), 100*np.mean(served == y)

    def unrestricted(split):
        x, y, r = split
        base = np.dot(x, gen).argmax(axis=1)
        out = np.where(take[r], np.dot(x, free).argmax(axis=1), base)
        return int(((base == y) & (out != y)).sum()), 100*np.mean(out == y)

    for (kind, limit), (policy, predicted) in models.items():
        actual, _ = evaluate(cal, policy)
        assert actual == predicted
        flips, old_score = evaluate(source_eval, policy)
        _, new_score = evaluate(target_eval, policy)
        yield dict(source=source, target=target, seed=seed, method=kind, budget_pct=100*limit,
                   cal_n=size, cal_predicted=predicted, cal_actual=actual,
                   cal_flip_pct=100*actual/size, old_n=len(source_eval[1]), old_flips=flips,
                   old_flip_pct=100*flips/len(source_eval[1]), old_after_pct=old_score,
                   new_after_pct=new_score, free_head_new_pct=unrestricted(target_eval)[1],
                   free_head_flips_pct=100*unrestricted(source_eval)[0]/len(source_eval[1]),
                   always_first_pct=evaluate(target_eval, np.zeros(len(policy), dtype=int))[1])


def selftest():
    # Arbitrary previous rank, changed routes and unseen policy choices.
    rng = np.random.default_rng(4)
    for _ in range(50):
        r, b, y = rng.integers(0, K, 130), rng.integers(0, 4, 130), rng.integers(0, 4, 130)
        h = np.zeros((K, 4, 3), dtype=int)
        np.add.at(h, (r[y < 3], b[y < 3], y[y < 3]), 1)
        old = rng.integers(0, 3, (K, 4))
        take = rng.random(K) > .5
        cost = transfer_cost(h, old, take)
        reward = rng.integers(0, 10, (4, 3))
        budget = int(rng.integers(0, 18))
        best = -1
        for candidate in product(range(3), repeat=4):
            policy = np.asarray(candidate)
            direct = (take[r] & (old[r, b] == y) & (policy[b] != y)).sum()
            assert cost[np.arange(4), policy].sum() == direct
            if direct <= budget:
                best = max(best, reward[np.arange(4), policy].sum())
        chosen = solve(reward, cost, budget)
        assert best == (-1 if chosen is None else reward[np.arange(4), chosen].sum())


def main():
    selftest()
    rows = []
    for left, right in PAIRS:
        for source, target in ((left, right), (right, left)):
            for seed in SEEDS:
                old = register(source, seed)
                take, models = expand(old, target, seed)
                rows.extend(audit(source, target, seed, old, take, models))
    with (HERE/'policy_results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for method in ['current', 'joint', 'independent']:
        for limit in BUDGETS:
            group = [r for r in rows if r['method'] == method and r['budget_pct'] == 100*limit]
            if not group:
                continue
            means = [np.mean([r[k] for r in group]) for k in
                     ['cal_flip_pct','old_flip_pct','old_after_pct','new_after_pct',
                      'free_head_flips_pct','free_head_new_pct','always_first_pct']]
            print(method, 100*limit, *(round(float(v), 3) for v in means),
                  'violations cal, audit', *(sum(r[k] > 100*limit+1.e-8 for r in group)
                                              for k in ['cal_flip_pct', 'old_flip_pct']))
    print('Verified', len(rows), 'policy decisions and 50 synthetic exhaustive tests.')


if __name__ == '__main__':
    main()
