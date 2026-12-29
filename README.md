# SigRoute

Distributional task signatures for expert routing in continual learning of large
language models.

The backbone stays frozen. Each task trains one LoRA expert, frozen when the task
ends, and one *signature*: a small mixture of Student-*t* components with a
low-rank Gaussian-copula dependence correction, fitted from that task's frozen
embeddings. At inference the router scores an input under every stored signature
and takes the argmax, so nothing at test time needs a task identity, a replay
buffer, or gradient-trained routing parameters. Expert training is
competition-aware: a geometry-weighted base loss plus a directed regularizer
toward the strongest *admissible* previous expert.

Two properties follow from the construction and are worth knowing before reading
the code. Stored signatures are immutable, so a previously learned input can only
lose its route when a later task captures part of its support. And because
routing depends on the frozen backbone, the partition seed and the component
statistics alone, the entire routing half of the results is a deterministic
function of the released checkpoints — no expert weight required to reproduce it.

---

## 1. Setup

**Python 3.12.** A GPU is needed for training; routing analysis, signature
refits and the whole test suite run on CPU.

### Install

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip

# PyTorch first, matched to your CUDA (see pytorch.org for the right index URL)
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
```

Install `torch` before the rest: `requirements.txt` pins the CPU/default wheel,
and letting pip resolve it after a CUDA build can silently replace your GPU
torch with a CPU one.

LoRA is implemented in-tree (`src/sigroute/expert/bank.py`), **not** via `peft` —
there is no adapter library to install, and installing one changes nothing.

### What each dependency is for

| | |
|---|---|
| `torch`, `transformers`, `accelerate` | backbones and the training loop; `accelerate` is a hard dependency of `transformers.Trainer` |
| `numpy`, `scipy` | signature arithmetic; `scipy.stats` for the significance tests |
| `scikit-learn` | the k-means++ partition — see the warning below |
| `sentencepiece` | slow tokenizers on the LLaMA and TRACE paths |
| `tqdm` | progress bars |
| `absl-py`, `nltk`, `six` | vendored ROUGE scorer in `rouge/` |
| `datasets`, `fuzzywuzzy` | TRACE metric parity only, behind `try/except` |
| `deepspeed` | multi-GPU LLaMA/TRACE launcher only; commented out by default |

### Three settings that change results rather than fail

These are the traps. None of them raises an error; each makes a run measure
something other than what the paper describes.

**scikit-learn is not optional for reproduction.** The import is guarded, so a
missing `scikit-learn` does not crash — the router falls back to an in-tree
Lloyd implementation and every signature is fitted on a *different* partition
than the `KMeans(n_init=10)` the paper declares.

**macOS needs two environment variables.**

```bash
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1
```

Without them scikit-learn's k-means — which fits every partition — segfaults on
a duplicate OpenMP runtime, typically several tasks into a training run rather
than at startup.

**LLaMA-3 needs the GQA patch active.** `sitecustomize.py` at the repository
root swaps in grouped-query attention at interpreter start-up, so it must be
reachable on `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
export SEPIA_USE_GQA=1
```

The shell runners export this themselves; direct invocations must not forget it.
A silent fall-back to multi-head attention changes the frozen representation the
signatures are fitted in — the run completes, it just measures something else.

### Check the install

```bash
python -c "import torch, transformers, sklearn, scipy; \
print(torch.__version__, transformers.__version__, torch.cuda.is_available())"

KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 python -m pytest -q   # 185 passed
```

---

## 2. Layout

| Path | |
|---|---|
| `src/sigroute/signature/` | components, shrinkage, partition, Student-*t* scoring |
| `src/sigroute/copula/` | low-rank factor fitting, Gaussianization, Woodbury evaluation |
| `src/sigroute/router/` | signature bank, scoring, topology graph |
| `src/sigroute/expert/` | competition-aware objective, directed teacher, admissibility, multi-expert LoRA bank |
| `src/sigroute/trainer/` | `seq2seq` (T5), `causal` / `causal_sgwi` (LLaMA) |
| `src/sigroute/backbone/` | frozen backbones; LLaMA-3 GQA patch |
| `src/sigroute/embeddings/` | frozen-backbone embedding extraction |
| `src/sigroute/data/` | benchmark loaders and collators |
| `src/sigroute/evaluation/` | AP / FT / BWT aggregation, rescoring, metrics |
| `src/sigroute/ablation/` | router variants used by the ablation ladders |
| `entrypoints/` | runnable CLIs |
| `scripts/` | shell runners; defaults live in `configs/*.env` |
| `analysis/` | post-hoc probes (directional risk, gate distributions, separability) |
| `verify/` | interface lock, AST equivalence, `__file__` anchor audit |
| `tests/` | 185 tests |
| `data/` | `CL_Benchmark`, `TRACE-Benchmark`, `t5_configs` |
| `rouge/` | vendored ROUGE scorer |

---

## 3. Running

### Step 1 — extract frozen embeddings

Embeddings are not shipped; the router is fitted from them and every offline
probe reads them. Extract once per backbone and benchmark:

```bash
python src/sigroute/embeddings/extract_t5.py \
    --model google-t5/t5-large \
    --data_root data/CL_Benchmark \
    --output_dir data/embeddings_t5 \
    --benchmarks Long_Sequence \
    --splits train,dev,test \
    --max_length 512 --batch_size 64 --device cuda
```

`--splits` is comma-separated. Extract all three: `train` fits the signature,
`dev` is used by rank selection, `test` by the offline routing probes. Verify:

```bash
for s in train dev test; do
  echo -n "$s: "; find data/embeddings_t5/t5-large/Long_Sequence -name "$s.npz" | wc -l
done
```

### Step 1b — TRACE data (LLaMA/TRACE experiments only)

`data/CL_Benchmark/` ships with this archive, so SuperNI and Long Sequence run
out of the box. The TRACE benchmark does not: its eight task splits are ~257 MB,
several times the size of everything else here, so they are omitted rather than
duplicated. Skip this step unless you are reproducing the TRACE results.

TRACE is a published, publicly released continual-learning benchmark; obtain the
`LLM-CL-Benchmark_5000` release from its authors and place it so the tree reads:

```
data/TRACE-Benchmark/LLM-CL-Benchmark_5000/
    C-STANCE/     {train,eval,test}.json
    FOMC/         {train,eval,test}.json
    MeetingBank/  {train,eval,test}.json
    Py150/        {train,eval,test}.json
    ScienceQA/    {train,eval,test}.json
    NumGLUE-cm/   {train,eval,test}.json
    NumGLUE-ds/   {train,eval,test}.json
    20Minuten/    {train,eval,test}.json
```

Then point the runner at it:

```bash
bash scripts/run_sepia_trace_llama_cl.sh --order order1 \
    --data_dir data/TRACE-Benchmark/LLM-CL-Benchmark_5000
```

The runner's built-in default is `LLM-CL-Benchmark_Reasoning`; pass `--data_dir`
explicitly, as above, for the eight-task setting the paper reports. Verify with:

```bash
find data/TRACE-Benchmark/LLM-CL-Benchmark_5000 -name "*.json" | wc -l   # 24
```

### Step 2 — run a continual sequence

`--order` is one of `superni_order1`, `superni_order2` (15 SuperNI tasks,
ROUGE-L), `long_order3`, `long_order4` (15 Long Sequence tasks, exact match):

```bash
bash scripts/run_t5_sepia_cl.sh \
    --order long_order4 \
    --model google-t5/t5-large \
    --data_dir ./data/CL_Benchmark \
    --config configs/t5_sepia_defaults.env \
    --run_name sigroute_t5l_long_order4 \
    --seed 42
```

Artifacts land in `outputs/logs_and_outputs/<run_name>/`, one directory per
round (`<i>-<task>/`), each holding `saved_weights/` (the LoRA expert plus
`tbdpen_stats.npz`, the signature bank at that stage) and `all_results.json`.

The LLaMA paths are `scripts/run_sepia_trace_llama_cl.sh` (TRACE, DeepSpeed) and
`entrypoints/run_sepia_llama_cl.py` (SuperNI), with defaults in the matching
`configs/*.env`.

### Step 3 — score

```bash
python src/sigroute/evaluation/metrics_cl.py <run_name> <run_name>
```

This builds the lower-triangular evaluation matrix and prints AP / FT / FWT /
BWT. It resolves exactly one run directory and refuses to fall back to a
similarly named one elsewhere — silently scoring a stale run is the failure that
check exists to prevent. `src/sigroute/evaluation/rescore.py` recomputes the same
metrics from saved predictions without retraining.

### Configuration

Every method hyperparameter is exposed: environment variables `TBDPEN_T5_*` on
the T5 path, `--tbdpen_*` flags on the LLaMA path. The shipped defaults are the
reported configuration except where the paper's appendix explicitly records
otherwise, and `configs/*.env` carries the per-benchmark values the runners load.

---

## 4. Tests and verification

```bash
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 python -m pytest -q
```

`pytest.ini` is deliberately empty but must not be deleted: it anchors pytest's
rootdir so the top-level `conftest.py` is found when the suite is invoked from
outside the repository. Removing it looks harmless from inside the repo and
produces 14 collection errors from anywhere else — which is how
`verify/run_all.sh` runs it.

```bash
bash verify/run_all.sh check
```

Beyond pytest this runs the interface lock (a byte freeze over `configs/` and
`scripts/`, so a hyperparameter cannot drift unrecorded), AST equivalence against
a reviewed structural ledger, and the `__file__` anchor audit that catches a
moved script whose `sys.path` anchor no longer resolves.

---

## 5. What this archive contains

Everything needed to assess the paper's claims is inside this archive. It links
to no external code or data repository, anonymous or otherwise.

| | |
|---|---|
| Source code | all of it, including the analysis probes that produced the appendix tables |
| Shell runners and configs | the exact commands and hyperparameter files behind the reported runs |
| SuperNI + Long Sequence data | `data/CL_Benchmark/`, shipped in full |
| TRACE data | omitted for size; obtain as in §3, Step 1b |
| Instructions | this file |

Two things are deliberately absent, both for size, and neither is an artifact of
ours: the frozen embeddings (regenerate with §3, Step 1 — they are a
deterministic function of the public backbone and the shipped data) and the
TRACE splits (a third-party published benchmark, §3, Step 1b). Every artifact
this paper introduces — code, configuration, runners, analysis — is here.

To rebuild the archive after a run, exclude the generated directories:

```bash
zip -rq sigroute.zip . \
    -x "outputs/*" "data/embeddings_*/*" "data/TRACE-Benchmark/*" \
       "*.pyc" "__pycache__/*" ".pytest_cache/*" ".venv/*"
```
