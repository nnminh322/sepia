"""Tach phuong sai: seed (khoi tao + thu tu batch) x o (k, tap task), attention pooling. Doi so: cac tep csv."""
import sys, csv, numpy as np
R = [r for f in sys.argv[1:] for r in csv.DictReader(open(f)) if r['attention'] == '1' and r['k'] in '35' and r['tap'] in '01']
for c in '01':
    O = [(k, t) for k in '35' for t in '01']; Y = np.full((10, 4), np.nan)
    for r in R:
        if r['doichung'] == c: Y[int(r['seed']), O.index((r['k'], r['tap']))] = float(r['cos_mt'])
    Y = Y[~np.isnan(Y).any(1)]; n, m = Y.shape; g = Y.mean(); a, b = Y.mean(1), Y.mean(0); ss = m * ((a - g) ** 2).sum(), n * ((b - g) ** 2).sum(); tot = ((Y - g) ** 2).sum()
    kb = n * 2 * sum((Y[:, i].mean() - g) ** 2 for i in ([0, 1], [2, 3]))
    print('doi chung' if c == '1' else 'lap goc', Y.shape, 'tb %.1f, thap nhat %.1f, cao nhat %.1f | phan tong binh phuong: seed %.0f%%, so task %.0f%%, danh tinh task %.0f%%, tuong tac %.0f%%' % (g, Y.min(), Y.max(), 100 * ss[0] / tot, 100 * kb / tot, 100 * (ss[1] - kb) / tot, 100 * (tot - sum(ss)) / tot), '| duoi 50%%: %d/%d' % ((Y < 50).sum(), Y.size))
