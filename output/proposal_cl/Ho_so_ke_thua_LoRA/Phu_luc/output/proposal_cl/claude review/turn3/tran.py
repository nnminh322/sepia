"""Khoang cach routing thu hoi duoc bao nhieu? So Mahalanobis tuan tu voi bo phan loai duoc train chung tren moi lop da thay. Bien: D, BO, THUTU (so thu tu lop ngau nhien)."""
import os, numpy as np, json, time, warnings
from scipy.linalg import solve, cholesky, solve_triangular
from sklearn.covariance import oas
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore'); D, BO = os.environ['D'], os.environ['BO']; f = np.load(f'{D}/{BO}.npz'); H, s, yn, tr = f['H'], f['s'], f['y'], f['tr']
X = np.add.reduceat(H.astype(np.float32), s[:-1], 0) / np.diff(s)[:, None]; X = X.astype(float); C0 = json.load(open(f'{D}/categories.json')) if BO == 'bank' else sorted(set(yn)); G = 11 if BO == 'bank' else 10; K = len(C0); T = K // G
def maha(m, S, q): w = solve(S, m.T, assume_a='pos'); return q @ w - .5 * (m * w.T).sum(1)
def cov(x, y, m): return oas(x - m[y], assume_centered=True)[0]
def chay(C, lr):
    y = np.array([C.index(c) for c in yn]); a, b, u, v = X[tr], X[~tr], y[tr], y[~tr]; g = v // G; M = np.stack([a[u == k].mean(0) for k in range(K)])
    hd = np.zeros((len(v), T), int)
    for t in range(T): j = u // G == t; hd[:, t] = t * G + maha(M[t*G:(t+1)*G], cov(a[j], u[j] - t * G, M[t*G:(t+1)*G]), b).argmax(1)
    J = np.arange(len(v)); oracle = hd[J, g] == v; R = {}
    for ten in ('lr',) if lr else ('maha',):
        den, cuoi, pm = np.zeros(len(v), bool), None, []
        for t in range(T):
            if lr and t < T - 1: continue
            j = u // G <= t; q = g <= t; k = (t + 1) * G; S = cov(a[j], u[j], M)
            if not lr: sc = maha(M[:k], S, b)
            else:
                L = cholesky(S, lower=True); mu = a[j].mean(0); W = lambda z: solve_triangular(L, (z - mu).T, lower=True).T / 32; sc = LogisticRegression(C=lr, max_iter=300).fit(W(a[j]), u[j]).decision_function(W(b))
            p = sc.argmax(1); e = hd[J, p // G] == v; den[g == t] = e[g == t]; cuoi = e; last = (sc, p)
            pm.append((t + 1, round(100 * (p[q] // G == g[q]).mean(), 2), round(100 * e[q].mean(), 2), round(100 * (p[q] == v[q]).mean(), 2)))
        old = g < T - 1; R[ten] = dict(buoc_nhom_dau2cuoi_phang=pm, giam_task_cu=None if lr else round(100 * (den[old].mean() - cuoi[old].mean()), 2)); R[ten + '_'] = last
    return R, oracle, v
if __name__ == '__main__':
    t0 = time.time(); R, o, v = chay(C0, 0); print(BO, 'biet dung nhom', round(100 * o.mean(), 2)); print('maha', R['maha'], flush=True)
    sc, p = R['maha_']; top = np.argsort(-sc, 1)[:, :5]; print('maha: dung trong top 1,2,3,5:', [round(100 * (top[:, :k] == v[:, None]).any(1).mean(), 2) for k in (1, 2, 3, 5)])
    for sd in range(int(os.environ.get('THUTU', 5))):
        C = list(np.random.default_rng(sd).permutation(C0)); r, o, _ = chay(C, 0); z = r['maha']['buoc_nhom_dau2cuoi_phang'][-1]; print('thu tu lop ngau nhien', sd, 'nhom, dau cuoi, phang', z[1:], 'biet nhom', round(100 * o.mean(), 2), 'giam task cu', r['maha']['giam_task_cu'], flush=True)
    for c in (1, 10, 100): r = chay(C0, c)[0]; print('LR train chung, C =', c, r['lr']['buoc_nhom_dau2cuoi_phang'], round(time.time() - t0), flush=True)
