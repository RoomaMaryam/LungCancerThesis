# lungmm: baseline for missing-modality multimodal survival prediction in NSCLC

Re-implementation skeleton of **Ruffini et al. 2026**, "Handling missing modalities in
multimodal survival prediction for non-small cell lung cancer" (npj Digital Medicine 9:776;
preprint arXiv 2601.10386). It is the base paper of the thesis; this repo is the baseline
you reproduce **before** adding radiology reports, calibrated uncertainty and intrinsic XAI.

> **Status.** The code runs end to end and its mechanics are tested on *synthetic* data
> (13 tests, including the key NAIM property: values of missing tokens cannot change the output).
> It has **not** been validated against the paper's numbers, because the paper's data are not
> available to me. Synthetic C-indices mean nothing.

## Architecture (what comes from the paper)

```
clinical  -> TabularTokenizer -+
CT  (2048-d Merlin vector) -> VectorTokenizer -+-> NAIM encoder -> ODST -> h_i
WSI (768-d TITAN vector)   -> VectorTokenizer -+        (per modality, masked attention)

intermediate (ConcatODST):  concat(h_i) -> ODST -> FC -> risk      (encoders trained jointly)
early        (ConcatODST*): same, encoders pre-trained then frozen
late         (NAIM+ODST^n): unimodal risks, z-scored, averaged over available modalities
```
NAIM = transformer where a missing token neither casts nor receives attention and contributes
only its bias; there is no imputation and no patient is dropped. Evaluation = 5-fold CV with
**identical folds** for every experiment (`runs/folds.json`), metrics C-index, Uno C, td-AUC
(mean ± SEM), plus the modality-masking analysis (paper Fig. 4).

## What is NOT in the paper (my assumptions, all in `configs/default.yaml`)

| Item | What I used |
|---|---|
| Loss | Cox partial likelihood (paper only says "continuous hazard") |
| NAIM size, heads, layers, dropout | 64, 4, 2, 0.1 |
| How the CT/WSI vector becomes tokens | equal chunks (32 / 12 tokens) |
| ODST configuration | 64 trees, depth 4; sigmoid split instead of entmoid |
| Optimiser, lr, batch, epochs, early stopping | Adam, 1e-3, 64, 150, patience 20 on val Cox loss |
| Late-fusion aggregation | z-score on train, mean over available modalities |
| td-AUC time points, Uno truncation | 25/50/75 % of test follow-up; 95 % of train times |
| ECOG / stage encoding | categorical (paper integer-encodes them) |

Replace these with the authors' values if they share their code.

**Check the target numbers.** The arXiv v1 reports trimodal intermediate fusion C-index
68.77 ± 2.98 (best v1 setting: WSI+clinical 73.30). Numbers I read earlier on the journal page
were different (trimodal 74.42). Compare against the version you cite.

## Use

```bash
pip install -e .                                   # or: pip install -r requirements.txt
python scripts/make_synthetic.py --out data/synthetic
pytest                                             # 13 tests, ~10 s on CPU
python -m lungmm.train --mode unimodal:clinical    # also unimodal:ct / unimodal:wsi
python -m lungmm.train --mode intermediate --masking
python -m lungmm.train --mode early
python -m lungmm.train --mode late
```
Results go to `runs/<mode>/results.json`.

## Real data

`data/<dir>/clinical.csv` (patient_id, os_time, os_event + features, NaN = missing),
`ct.npz` and `wsi.npz` (`ids`, `feats`; patients without the modality are simply absent).
Point `data.dir` and the column lists in the config at them.
`scripts/extract_ct_merlin.py` and `scripts/extract_wsi_features.py` produce the vectors;
the Merlin call is an unverified template, read its header before use.

## Missing-modality additions (thesis contribution, see CHANGES.md)

```bash
# 1) the baseline you already ran (natural missingness only)
python -m lungmm.train --config configs/radiogenomics_ct.yaml --mode intermediate --masking --out runs/intermediate
# 2) NEW: same model trained with random modality dropout
python -m lungmm.train --config configs/radiogenomics_ct.yaml --mode intermediate --masking --modality-dropout 0.3 --out runs/intermediate_md03
# 3) NEW: imputation baseline (mean/mode filling, model is never told what is missing)
python -m lungmm.train --config configs/radiogenomics_ct.yaml --mode imputed --masking --out runs/imputed
# 4) NEW: AIM concept vector as a 3rd, mostly-missing modality (needs data/radiogenomics/text.npz from prepare_aim.py)
python -m lungmm.train --config configs/radiogenomics_full.yaml --mode intermediate --masking --out runs/full_md
python scripts/report_masking.py --results runs/intermediate_md03/results.json
```

## Where the thesis extensions plug in

| Extension | Hook |
|---|---|
| Radiology reports as a 4th modality | AIM multi-hot vector already works as a `vectors:` entry (`text.npz`, see `configs/radiogenomics_full.yaml`); a real text embedding needs a new tokenizer in `naim.py` |
| Calibrated uncertainty | replace the FC head in `fusion.py` (evidential / conformal), keep `masking_analysis.py` as the robustness protocol |
| Intrinsic explanations | add a concept layer between `NaimEncoder` and `ODST` |
