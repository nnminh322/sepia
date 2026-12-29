"""Tong hop factorial.py: bang 2x2 va tach phuong sai theo seed, tap task, so task. Doi so: cac tep csv."""
import sys, csv, collections, numpy as np
R = [r for f in sys.argv[1:] for r in csv.DictReader(open(f))]; v = lambda r, c: float(r[c])
print(len(R), 'lan chay'); C = [c for c in R[0] if c.startswith(('cos_', 'maha_', 'mahaW_'))]
for rd in ('cos', 'maha', 'mahaW'):
    print('\n' + rd, '| goc, viet lai, mau thuan (thap nhat-cao nhat), mau thuan+viet lai || chi dan o cuoi: goc, mau thuan, mau thuan+viet lai')
    for a in '01':
        for c in '01':
            S = [r for r in R if r['attention'] == a and r['doichung'] == c]; m = lambda q: np.mean([v(r, rd + q) for r in S]); x = [v(r, rd + '_mt') for r in S]
            print('  %-9s %-9s n=%d  %5.1f %5.1f  %5.1f (%.1f-%.1f)  %5.1f || %5.1f %5.1f %5.1f' % ('attention' if a == '1' else 'mean', 'doi chung' if c == '1' else 'lap goc', len(S), m('_goc'), m('_vl'), np.mean(x), min(x), max(x), m('_mtvl'), m('_goc_cuoi'), m('_mt_cuoi'), m('_mtvl_cuoi')))
    d = {(r['k'], r['tap'], r['seed'], r['attention'], r['doichung']): v(r, rd + '_mt') for r in R}; key = sorted({k[:3] for k in d}); D = lambda p, q: np.array([d[(*k, *p)] - d[(*k, *q)] for k in key if (*k, *p) in d and (*k, *q) in d])
    for nm, p, q in (('B-A doi chung khi mean', '01', '00'), ('C-A attention khi lap goc', '10', '00'), ('D-B attention khi co doi chung', '11', '01'), ('D-C doi chung khi attention', '11', '10')):
        z = D(p, q); g = collections.defaultdict(list); [g[k[:2]].append(t) for k, t in zip([k for k in key if (*k, *p) in d and (*k, *q) in d], z)]; u = np.array([np.mean(t) for t in g.values()]); b = np.random.default_rng(0); q_ = np.quantile([b.choice(u, len(u)).mean() for _ in range(5000)], [.025, .975]); print('  %-32s %+.1f [%.1f, %.1f] (bootstrap theo tap task)' % (nm, z.mean(), *q_))
print('\ntach phuong sai ty le theo yeu cau tren cau mau thuan (do lech chuan, diem), k = 2, 3, 5, moi k 4 tap task, 3 seed')
for rd in ('cos', 'maha'):
    for a, c in (('1', '0'), ('1', '1')):
        Y = np.array([[[np.nan] * 3 for _ in range(4)] for _ in range(3)])
        for r in R:
            if r['k'] in '235' and r['attention'] == a and r['doichung'] == c: Y['235'.index(r['k']), int(r['tap']), int(r['seed'])] = v(r, rd + '_mt')
        if np.isnan(Y).any(): print(rd, a, c, 'thieu', int(np.isnan(Y).sum())); continue
        ms = Y.var(2, ddof=1).mean(); mt = 3 * Y.mean(2).var(1, ddof=1).mean(); mk = 12 * Y.mean((1, 2)).var(ddof=1); s2, t2 = ms, max(0, (mt - ms) / 3); k2 = max(0, (mk - mt) / 12); tot = s2 + t2 + k2
        print('  %-4s attention, %-9s | seed %.1f (%.0f%%) | danh tinh task %.1f (%.0f%%) | so task %.1f (%.0f%%) | trung binh theo k %s' % (rd, 'doi chung' if c == '1' else 'lap goc', s2 ** .5, 100 * s2 / tot, t2 ** .5, 100 * t2 / tot, k2 ** .5, 100 * k2 / tot, Y.mean((1, 2)).round(1)))
