# When Does Updating a LoRA Adapter Beat Frozen Reuse?

The English and Vietnamese manuscripts report the same exploratory study. Each PDF contains six pages of main material including references and one appendix page. No author or affiliation has been assigned. This is a research draft in a two-column article layout.

## Typesetting

Open `LoRA_Reuse.tex` for the English text or `LoRA_Reuse_VI.tex` for Vietnamese. Compile either with XeLaTeX twice or use Tectonic. The distributed tables and figures are ready to compile. Tectonic 0.17.0 and Times New Roman were used here. TeX Gyre Termes is used if Times New Roman is unavailable. Pagination may change with the fallback font.

```sh
tectonic LoRA_Reuse.tex
tectonic LoRA_Reuse_VI.tex
```

## Rebuild without model access

From this folder run the following commands. Verification uses Python's standard library. The figures require NumPy and Matplotlib.

```sh
python3 analysis/verify.py
python3 analysis/figures.py
```

- `fits.csv` contains 4 pairs × 3 budgets × 2 seeds × 2 draws × 5 probe families. `contrasts.csv` records paired differences and conditional percentile intervals. The manuscript's B, BL, BS, BLP and BLS correspond to T5, label, S, label+P and label+S. The frozen probes for Yelp and Amazon repeat the original matched control. Those for RTE and CB extend the analysis to MNLI.
- `warm.csv` and `warm_effects.csv` summarize reanalysis of saved predictions from the four-pair experiment. Positive differences favor the updated copy for either metric. The 16 common rows use 96 evaluation items per target except CB (56). The four full rows use 192 items except CB (56). CB items are the same in both scopes. Differences between interval endpoints and previous reports can arise from bootstrap random draws. The point estimates use the same underlying predictions.
- `shift.csv` and `shift_intervals.csv` reproduce the disjoint 64+64 readout control in the original four-pair experiment. In those two files, “head” means an output correction applied to sequence scores. It never denotes the rank-two LoRA correction of Section 6.
- `figures.py` produces the four vector plots and the table rows shared by the manuscripts. The table entries are rounded after differencing. Body text in Vietnamese uses decimal commas, with decimal points in mathematical displays and data tables.

## Reanalysis within the sepia workspace

The source code for the original LoRA runs and prediction files is in `output/proposal_cl/transfer4`. The additional ridge analysis requires the existing `output/o4_direct` and `output/o4_readout` artifacts and the corresponding T5 and transfer4 caches in `AGWORK` (default `~/Library/Caches/sepia-ag128`). Run these commands from the sepia root using an environment containing NumPy, PyTorch, safetensors and tokenizers. These scripts perform feature extraction, fit probes and evaluate saved predictions. They do not fine-tune T5. Feature extraction writes example-level arrays to the local analysis folder. Keep them private. No examples, cached model states, model weights, or raw per-example predictions are distributed in this archive.

```sh
P=output/pdf/LoRA_inheritance/analysis
python3 "$P/extract.py"
python3 "$P/probe.py"
python3 "$P/comparisons.py"
python3 "$P/verify.py"
python3 "$P/figures.py"
```

The original readout sensitivity experiment and its intervals are implemented in `output/proposal_cl/transfer4/probe.py` and `supplement.py`. The original source training and draw design are recorded in `output/o4_direct` and `output/proposal_cl/transfer4/protocol.md`.

## Scope

All empirical results are conditional on selected pairs and previously inspected evaluation inputs. The intervals resample evaluation items. They are descriptive and do not measure uncertainty over independent tasks. The rank-two residual, early selection rule and chronological evaluation in Section 6 and Appendix B are proposals. No empirical result in the paper refers to a trained version of that architecture.

