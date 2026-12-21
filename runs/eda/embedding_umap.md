# Prognostic separability of representation spaces
Groups: poor = died <= 730 d, good = follow-up >= 1095 d; others excluded.
Test: centroid-distance permutation (5000 perms) in standardised PCA-10 space; AUC = 5-fold logistic regression.

| Modality | n poor | n good | p (permutation) | CV AUC |
|---|---|---|---|---|
| CT (Merlin, 2048-d) | 36 | 108 | 0.001 | 0.73 |
| PET (16 SUV features) | 33 | 101 | 0.001 | 0.68 |
| Clinical | 36 | 108 | 0.045 | 0.66 |

Reading: p < 0.05 and AUC clearly above 0.5 => the vector alone carries prognostic signal.
A picture with two visible clusters but p >> 0.05 means the clusters are not related to outcome.
Small groups (n < ~30) make p and AUC unstable; do not over-interpret one number.