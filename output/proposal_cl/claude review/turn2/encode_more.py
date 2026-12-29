"""Them mau train (128 den 512 moi task) de kiem tra ket qua co phu thuoc co mau fit router khong. Cung bien moi truong voi build_encode.py, chay sau no."""
import json, os, random, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import build_encode as B
import sentencepiece as spm
torch.set_num_threads(4); sp = spm.SentencePieceProcessor(os.environ['SPM']); run = B.encoder(os.environ['T5']); OUT = os.environ['OUT']
for lo, hi in ((128, 256), (256, 512)):
    R = []; t0 = time.time()
    for t in B.TASKS:
        a = json.load(open(f"{B.DATA}/{t}/train.json")); d = (a['Definition'] or [''])[0].strip(); x = [i['input'] for i in a['Instances']]; random.Random(2026).shuffle(x)
        for b in x[lo:hi]: ids = sp.encode((d + '\n' if d else '') + b + '\nOutput: ')[:511] + [1]; R.append((B.TASKS.index(t), ids, min(len(sp.encode(d)), len(ids)) if d else 0))
    order = sorted(range(len(R)), key=lambda i: len(R[i][1])); out = np.zeros((len(R), 2, 2, 1024), np.float32); k = 0
    with torch.inference_mode():
        while k < len(order):
            L = len(R[order[min(k + 31, len(order) - 1)]][1]); bs = max(1, min(32, 6000 // L)); b = order[k:k+bs]; k += bs
            L = max(len(R[i][1]) for i in b); ids = torch.zeros(len(b), L, dtype=torch.long); m = torch.zeros(len(b), L); mi = torch.zeros(len(b), L)
            for j, i in enumerate(b): n = len(R[i][1]); ids[j, :n] = torch.tensor(R[i][1]); m[j, :n] = 1; mi[j, :R[i][2]] = 1
            for l, h in enumerate(run(ids, m)):
                for s, w in enumerate((mi, m - mi)): out[b, l, s] = ((h * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1)).numpy()
    np.savez(f'{OUT}/them_{hi}.npz', E=out, t=np.array([r[0] for r in R]), al=np.array([r[2] / len(r[1]) for r in R])); print(hi, len(R), round(time.time() - t0), 'giay', flush=True)
