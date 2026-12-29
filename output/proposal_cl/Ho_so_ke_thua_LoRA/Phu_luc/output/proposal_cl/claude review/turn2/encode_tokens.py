"""Trich trung binh theo vung (chi dan, noi dung) o moi tang va hidden state tung token o tang cuoi, cho phep thu H1, H2, H3.
Dung cung bo cau voi build_encode.py. Bien moi truong: DATA, T5, SPM, OUT."""
import collections, json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import build_encode as B
import sentencepiece as spm, torch.nn.functional as F
torch.set_num_threads(4); OUT = os.environ['OUT']; os.makedirs(OUT, exist_ok=True); sp = spm.SentencePieceProcessor(os.environ['SPM']); D, R = B.rows()
FAM = set(B.SENT + B.NLI); cnt = collections.Counter(); keep = []
for r in R:   # 64 cau train moi task, cau goc/viet lai/xung dot cua hai ho cam xuc va NLI
    key = (r['kind'], r['ti'], r['tc']); cnt[key] += 1
    if r['kind'] == 'train' and cnt[key] <= 64 or r['kind'] == 'goc' and r['ti'] in FAM and cnt[key] <= 30 or r['kind'] in ('xungdot', 'vietlai+xungdot') or r['kind'] == 'vietlai' and cnt[key] <= 30: keep.append(r)
if os.environ.get('CHEO'):   # cap doi chung giua bay task khong thuoc hai ho kiem tra: chi dan task i + noi dung task j
    base = ['agnews', 'boolq', 'dbpedia', 'multirc', 'qqp', 'wic', 'yahoo']; body = {t: [r['body'] for r in R if r['kind'] == 'train' and r['ti'] == t][64:] for t in base}
    dau = {'1': lambda i, j: i, 'doi': lambda i, j: j}.get(os.environ['CHEO'], lambda i, j: i)   # CHEO=1: chi dan task i. CHEO=doi: cung than cau, giu chi dan goc cua task j (doi chung lap mau)
    keep = [dict(kind='cheo', ti=dau(i, j), tc=j, head=D[dau(i, j)], body=x) for i in base for j in base if i != j for x in body[j][(base.index(i) * 9) % 54:][:10]]
for r in keep: ids = sp.encode((r['head'] + '\n' if r['head'] else '') + r['body'] + '\nOutput: ')[:511] + [1]; r['ids'] = ids; r['ni'] = min(len(sp.encode(r['head'])), len(ids)) if r['head'] else 0
if os.environ.get('CUOI'):   # chi dan dat cuoi input, chi dung de cham
    keep = [r for r in keep if r['kind'] != 'train']
    for r in keep: a = sp.encode(r['head']); e = sp.encode('Output: '); b = sp.encode(r['body'])[:511 - len(a) - len(e)]; r['ids'] = b + a + e + [1]; r['ns'] = len(b); r['ni'] = len(a)
# mo rong encoder cua build_encode de lay moi tang
src = open(B.__file__).read().replace("x = rms(h, P[q+'1.layer_norm.weight'])\n", "x = rms(h, P[q+'1.layer_norm.weight'])\n", 1)
src = src.replace("h = e = F.embedding(ids, P['shared.weight'])", "HS = []; h = e = F.embedding(ids, P['shared.weight'])").replace("P[q+'1.DenseReluDense.wo.weight'])\n", "P[q+'1.DenseReluDense.wo.weight']); HS.append(h)\n").replace("return e.float(), rms(", "return [e.float()] + [v.float() for v in HS[:-1]], rms(")
ns = {'__name__': 'enc', '__file__': B.__file__}; exec(compile(src, 'enc', 'exec'), ns); run = ns['encoder'](os.environ['T5'])
order = sorted(range(len(keep)), key=lambda i: len(keep[i]['ids'])); off = np.r_[0, np.cumsum([len(r['ids']) for r in keep])]
tok = np.lib.format.open_memmap(OUT + '/tok24.npy', 'w+', np.float16, (int(off[-1]), 1024)); reg = np.zeros((len(keep), 25, 2, 1024), np.float32); t0 = time.time(); k = 0
print(len(keep), 'cau', off[-1], 'token', flush=True)
with torch.inference_mode():
    while k < len(order):
        L = len(keep[order[min(k + 31, len(order) - 1)]]['ids']); bs = max(1, min(32, 6000 // L)); b = order[k:k+bs]; k += bs
        L = max(len(keep[i]['ids']) for i in b); ids = torch.zeros(len(b), L, dtype=torch.long); m = torch.zeros(len(b), L); mi = torch.zeros(len(b), L)
        for j, i in enumerate(b): n = len(keep[i]['ids']); ids[j, :n] = torch.tensor(keep[i]['ids']); m[j, :n] = 1; mi[j, keep[i].get('ns', 0):keep[i].get('ns', 0) + keep[i]['ni']] = 1
        hs, last = run(ids, m)
        for l, h in enumerate(hs + [last]):
            for s, w in enumerate((mi, m - mi)): reg[b, l, s] = ((h * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1)).numpy()
        for j, i in enumerate(b): tok[off[i]:off[i+1]] = last[j, :len(keep[i]['ids'])].numpy()
np.save(OUT + '/reg.npy', reg); np.save(OUT + '/off.npy', off); tok.flush()
json.dump([dict(kind=r['kind'], ti=r['ti'], tc=r['tc'], body=r['body'], head=r['head'], ni=r['ni'], ns=r.get('ns', 0), n=len(r['ids'])) for r in keep], open(OUT + '/rows.json', 'w')); print('xong', round(time.time() - t0), 'giay', flush=True)
