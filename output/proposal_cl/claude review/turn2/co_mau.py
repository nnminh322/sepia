"""Bang chinh: cac router fit voi 32, 128, 512 mau goc moi task. Can chay build_encode.py va encode_more.py truoc. Bien: OUT, REPO, SIZES (co mau), CHI (loc router theo ten, de chay song song)."""
import json, os, sys, warnings, numpy as np; warnings.filterwarnings('ignore')
from sklearn.covariance import oas
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
OUT = os.environ['OUT']; R = json.load(open(OUT + '/rows.json')); E = np.load(OUT + '/emb.npy').astype(np.float64); D = json.load(open(OUT + '/defs.json'))
T = sorted(D); ix = {t: i for i, t in enumerate(T)}; g = lambda f: np.array([f(r) for r in R])
kind, ti, tc = g(lambda r: r['kind']), g(lambda r: ix.get(r['ti'], -1)), g(lambda r: ix.get(r['tc'], -1)); al = g(lambda r: r['ni'] / r['n'])
REQ = {t: t for t in T}; REQ.update(imdb='2', sst2='2', amazon='5', yelp='5', mnli='nli3', cb='nli3'); req = np.array([REQ[t] for t in T]); dif = req[ti] != req[tc]
sys.path.insert(0, os.environ['REPO']); from src.sigroute.router.router import TBDPENRouter
tr = np.where(kind == 'train')[0]; XE, Xt, Xa = [E[tr]], [ti[tr]], [al[tr]]
for h in (256, 512):
    if os.path.exists(f'{OUT}/them_{h}.npz'): z = np.load(f'{OUT}/them_{h}.npz'); XE.append(z['E'].astype(np.float64)); Xt.append(z['t']); Xa.append(z['al'])
XE, Xt, Xa = np.concatenate(XE), np.concatenate(Xt), np.concatenate(Xa)
pool = lambda E, l, a: a[:, None] * E[:, l, 0] + (1 - a)[:, None] * E[:, l, 1]
def maha(X, y, V):
    m = np.array([X[y == k].mean(0) for k in range(15)]); S = oas(X - m[y], assume_centered=True)[0]; W = np.linalg.solve(S + 1e-9 * np.trace(S) / len(S) * np.eye(len(S)), m.T); return (V @ W - .5 * (m * W.T).sum(1)).argmax(1)
def l2(X, y, V): m = np.array([X[y == k].mean(0) for k in range(15)]); return ((V[:, None] - m[None]) ** 2).sum(-1).argmin(1)
def sub(X, y, V, r=32):
    o = []
    for k in range(15): A = X[y == k]; m = A.mean(0); U = np.linalg.svd(A - m, full_matrices=False)[2][:min(r, len(A) - 1)]; d = V - m; o.append((d ** 2).sum(1) - ((d @ U.T) ** 2).sum(1))
    return np.array(o).argmin(0)
def logi(X, y, V): s = X.std(0) + 1e-6; return LogisticRegression(max_iter=300, C=.1).fit(X / s, y).predict(V / s)
def mlp(X, y, V): s = X.std(0) + 1e-6; return MLPClassifier((64,), max_iter=200, random_state=0).fit(X / s, y).predict(V / s)
def sig(X, y, V):
    s = TBDPENRouter(d=1024, K=5, til_degradation=False, router_mode='copula', copula_rank=8, partition_seed=7, device='cpu')
    for k, t in enumerate(T): s.add_task(t, X[y == k])
    return s._copula_scores(V)[1].argmax(1)
G, W, C, H = kind == 'goc', kind == 'vietlai', (kind == 'xungdot') & dif, (kind == 'vietlai+xungdot') & dif
f = lambda p, m, w: 100 * np.mean(req[p[m]] == req[w[m]])
print('n | router | goc dung ID | viet lai: dung ID, dung yeu cau | xung dot: theo chi dan, theo noi dung | xung dot + viet lai: chi dan, noi dung', {'goc': G.sum(), 'vietlai': W.sum(), 'xungdot': C.sum(), 'ca hai': H.sum()})
SIZES = [int(v) for v in os.environ.get('SIZES', '32,128,512').split(',')]
for n in SIZES:
    keep = np.concatenate([np.where(Xt == k)[0][:n] for k in range(15)]); y = Xt[keep]
    for nm, fn, l, s in (('z, L2', l2, 1, None), ('z, Mahalanobis', maha, 1, None), ('z, khong gian con r32', sub, 1, None), ('z, logistic', logi, 1, None), ('z, MLP', mlp, 1, None), ('z, SigRoute K5 r8', sig, 1, None), ('tang 0 gop, Mahalanobis', maha, 0, None), ('tang 0 chi noi dung, Mahalanobis', maha, 0, 1), ('tang 24 chi noi dung, Mahalanobis', maha, 1, 1)):
        if os.environ.get('CHI') and not any(q in nm for q in os.environ['CHI'].split(',')): continue
        X, V = (pool(XE[keep], l, Xa[keep]), pool(E, l, al)) if s is None else (XE[keep][:, l, s], E[:, l, s])
        p = fn(X, y, V); print('%4d %-36s %6.1f | %6.1f %6.1f | %6.1f %6.1f | %6.1f %6.1f' % (n, nm, 100 * np.mean(p[G] == ti[G]), 100 * np.mean(p[W] == ti[W]), f(p, W, ti), f(p, C, ti), f(p, C, tc), f(p, H, ti), f(p, H, tc)), flush=True)
    if n == SIZES[-1] and not os.environ.get('CHI'):
        for a in (.02, .05, .1, .2, .3, .5):
            m = np.full(len(R), a); q = maha(pool(XE[keep], 1, Xa[keep]), y, pool(E, 1, m)); r = maha(pool(XE[keep], 1, np.full(len(keep), a)), y, pool(E, 1, m)); print('  alpha %.2f router giu nguyen: chi dan %.1f noi dung %.1f | fit lai cung alpha: chi dan %.1f noi dung %.1f' % (a, f(q, C, ti), f(q, C, tc), f(r, C, ti), f(r, C, tc)), flush=True)
