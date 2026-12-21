# Changes for the missing-modality focus

Original code: 13 tests pass, results match the progress report. Nothing in it was changed in behaviour:
all new options are OFF by default, so `runs/*/results.json` are still reproducible.

## What was missing
1. **No training with missing modalities.** `train.fit` trained only on the natural missingness (clinical is
   never missing, CT in 2/211 patients), so the model never learned to predict without clinical. This is why
   removing clinical at test time costs 4-7 C-index points.
2. **No imputation baseline** (listed as "planned" in the report), so "handling missing modalities" had nothing to be compared with.
3. **AIM / `text` was not wired in.** `prepare_aim.py` writes `text.npz`, but no config used it.
4. CT vs clinical: the model ignores CT (2048-d vector, ~170 training patients). Not fixed here, see "Next".

## What was added
| File | Change |
|---|---|
| `src/lungmm/missing.py` (new) | `random_modality_dropout`, `Imputer` / `impute_dataset`, `resolve_vector_dims` |
| `src/lungmm/train.py` | `train.modality_dropout` (float or per-modality dict; `--modality-dropout`), mode `imputed`, early stopping on clean + masked validation loss, dims auto-read |
| `configs/radiogenomics_full.yaml` (new) | clinical + CT + AIM `text` (dim/n_tokens `auto`), modality dropout 0.3, PET line ready to enable |
| `tests/test_smoke.py` | 5 new tests (18 total, all pass) |

Modality dropout never empties a patient (at least one of his/her available modalities stays), never adds
data, and does not modify the input batch. Late fusion and unimodal models are not affected by it.

## Honest status
* Tested on SYNTHETIC data only (the zip contains no real data). Mechanics are verified; the benefit on
  NSCLC Radiogenomics is NOT yet shown. On synthetic data the differences were inside one SEM.
* Run steps 2-4 of the README on the real data and compare against `runs/intermediate`.

## Next (not done)
* Reduce the CT vector (PCA fitted on train, or tumour crop / a lung-trained encoder) so CT is not ignored.
* PET SUV features, then add `pet` to the config.
* Train on the SAME missing patterns you test on (e.g. dropout schedule per modality) and report C-index per availability pattern.
* Calibrated uncertainty and the concept layer (planned in the diagram).
