"""Bo phan loai train lai tu dau tren TOAN BO du lieu cac lop da thay co mat diem tren lop cu khong? Neu co, muc giam khong phai do hoc tuan tu. LR C=10 tren dac trung lam trang."""
import tran as A, numpy as np, json
from scipy.linalg import cholesky, solve_triangular
from sklearn.linear_model import LogisticRegression
y = np.array([A.C0.index(c) for c in A.yn]); a, b, u, v = A.X[A.tr], A.X[~A.tr], y[A.tr], y[~A.tr]; G, T = A.G, A.T; g = v // G; M = np.stack([a[u == k].mean(0) for k in range(A.K)])
den, dm = np.zeros(len(v), bool), np.zeros(len(v), bool); buoc = range(T) if A.BO == 'bank' else [0, T // 2, T - 1]
for t in buoc:
    j = u // G <= t; k = (t + 1) * G; S = A.cov(a[j], u[j], M); L = cholesky(S, lower=True); mu = a[j].mean(0); W = lambda z: solve_triangular(L, (z - mu).T, lower=True).T / 32
    p = LogisticRegression(C=10, max_iter=300).fit(W(a[j]), u[j]).predict(W(b)); m = A.maha(M[:k], S, b).argmax(1); q = g == t; den[q] = (p == v)[q]; dm[q] = (m == v)[q]
    print('buoc', t + 1, 'LR chung %.2f  maha %.2f' % tuple(100 * (r == v)[g <= t].mean() for r in (p, m)), flush=True)
old = (g < T - 1) & np.isin(g, list(buoc)); print('task cu, luc moi hoc -> cuoi: LR chung %.2f -> %.2f | maha %.2f -> %.2f' % tuple(100 * r[old].mean() for r in (den, p == v, dm, m == v)))
d1, d2 = ((p == v) & (m != v)).sum(), ((p != v) & (m == v)).sum(); print('cuoi: LR dung maha sai', d1, '; nguoc lai', d2, '; ca hai cung sai', ((p != v) & (m != v)).sum(), 'cung doan mot lop sai', ((p == m) & (p != v)).sum())
