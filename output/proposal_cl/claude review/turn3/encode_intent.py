"""T5-Large dong bang, hidden state tung token cho BANKING77 va CLINC150 (toi da 48 token). Bien moi truong: T5, SPM, BE (thu muc co build_encode.py), D (thu muc du lieu va dau ra), BO=bank|clinc."""
import os, sys, csv, json, time, numpy as np, torch
sys.path.insert(0, os.environ['BE']); import build_encode as B
import sentencepiece as spm
torch.set_num_threads(4); D, BO = os.environ['D'], os.environ['BO']; sp = spm.SentencePieceProcessor(os.environ['SPM'])
if BO == 'bank': R = [(s, r['text'], r['category']) for s in ('train', 'test') for r in csv.DictReader(open(f'{D}/bank_{s}.csv', newline=''))]
else: j = json.load(open(f'{D}/clinc.json')); R = [(s, x, c) for s in ('train', 'test') for x, c in j[s]]
R = R[:int(os.environ.get('LIMIT', 10**9))]; I = [sp.encode(x)[:47] + [1] for _, x, _ in R]; n = np.array([len(i) for i in I]); o = np.argsort(n, kind='stable'); run = B.encoder(os.environ['T5'])
H = np.zeros((n.sum(), 1024), np.float16); s0 = np.concatenate([[0], np.cumsum(n)]); t = time.time()
with torch.inference_mode():
    for k in range(0, len(o), 128):
        b = o[k:k+128]; L = n[b].max(); ids = torch.zeros(len(b), L, dtype=torch.long); m = torch.zeros(len(b), L)
        for q, i in enumerate(b): ids[q, :n[i]] = torch.tensor(I[i]); m[q, :n[i]] = 1
        h = run(ids, m)[1].numpy()
        for q, i in enumerate(b): H[s0[i]:s0[i+1]] = h[q, :n[i]]
np.savez(f'{D}/{BO}.npz', H=H, s=s0, y=np.array([r[2] for r in R]), tr=np.array([r[0] == 'train' for r in R])); print(BO, len(R), 'max', n.max(), round(time.time() - t, 1), 'giay')
