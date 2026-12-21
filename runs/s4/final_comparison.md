## 1. Accuracy (reference = intermediate_aux_md; C-index x100; 15 fold results)

| run | C-index | Uno C | td-AUC | diff C vs ref | p (corrected t) |
|---|---|---|---|---|---|
| early | 65.2 ± 2.0 | 66.0 ± 2.2 | 66.2 ± 2.3 | -0.4 | 0.929 |
| gbs | 64.7 ± 2.3 | 63.5 ± 1.8 | 66.0 ± 3.0 | -0.9 | 0.841 |
| imputed | 64.0 ± 2.3 | 65.2 ± 1.8 | 65.7 ± 2.6 | -1.6 | 0.749 |
| intermediate | 61.4 ± 2.6 | 61.3 ± 2.5 | 62.4 ± 3.0 | -4.2 | 0.507 |
| intermediate_aux | 64.4 ± 2.3 | 65.7 ± 2.3 | 65.8 ± 2.4 | -1.2 | 0.840 |
| intermediate_aux_asym | 62.7 ± 1.8 | 62.9 ± 2.0 | 63.0 ± 2.3 | -2.9 | 0.564 |
| intermediate_aux_md | 65.6 ± 2.4 | 66.6 ± 1.9 | 66.3 ± 2.8 | nan | nan |
| intermediate_md | 51.4 ± 2.2 | 50.0 ± 2.2 | 53.0 ± 2.8 | -14.2 | 0.045 |
| late | 65.4 ± 2.2 | 66.0 ± 2.1 | 67.2 ± 2.4 | -0.2 | 0.966 |
| m3net2 | 62.6 ± 1.8 | 63.3 ± 1.7 | 63.3 ± 2.0 | -3.0 | 0.588 |
| m3net2_d10 | 61.7 ± 2.1 | 62.5 ± 2.0 | 63.7 ± 2.4 | -3.9 | 0.476 |
| ridge | 63.5 ± 1.5 | 62.0 ± 2.4 | 65.6 ± 1.6 | -2.1 | 0.707 |
| ridge_wo_clinical | 63.9 ± 2.2 | 62.3 ± 2.3 | 66.1 ± 2.4 | -1.7 | 0.757 |
| ridge_wo_ct | 63.9 ± 1.4 | 64.0 ± 1.8 | 65.6 ± 1.6 | -1.7 | 0.758 |
| ridge_wo_pet | 62.7 ± 1.8 | 62.8 ± 2.2 | 63.9 ± 2.1 | -2.9 | 0.516 |
| rsf | 68.0 ± 1.7 | 66.1 ± 1.5 | 69.4 ± 2.3 | +2.4 | 0.641 |
| rsf_wo_clinical | 64.4 ± 1.8 | 62.3 ± 1.6 | 66.5 ± 2.6 | -1.2 | 0.820 |
| rsf_wo_ct | 65.4 ± 2.2 | 64.4 ± 1.9 | 66.9 ± 2.8 | -0.2 | 0.971 |
| rsf_wo_pet | 68.3 ± 1.7 | 68.2 ± 1.7 | 69.5 ± 2.2 | +2.7 | 0.562 |
| uni_clinical | 65.0 ± 1.6 | 65.6 ± 2.1 | 66.1 ± 1.9 | -0.6 | 0.909 |
| uni_ct | 63.2 ± 2.4 | 64.9 ± 2.3 | 64.8 ± 3.1 | -2.4 | 0.681 |
| uni_pet | 52.7 ± 2.4 | 50.8 ± 1.9 | 54.3 ± 2.8 | -13.0 | 0.044 |

## 2. Robustness: C-index x100 when ONE modality is removed from the test patients

| run | removed | 0 % | 100 % | drop |
|---|---|---|---|---|
| early | clinical | 65.2 | 60.8 | -4.5 |
| early | ct | 65.2 | 63.7 | -1.5 |
| early | pet | 65.2 | 65.2 | -0.0 |
| gbs | clinical | 64.7 | 62.5 | -2.2 |
| gbs | ct | 64.7 | 59.9 | -4.7 |
| gbs | pet | 64.7 | 65.7 | +1.1 |
| imputed | clinical | 64.0 | 63.5 | -0.5 |
| imputed | ct | 64.0 | 63.4 | -0.6 |
| imputed | pet | 64.0 | 62.5 | -1.5 |
| intermediate | clinical | 61.4 | 60.0 | -1.4 |
| intermediate | ct | 61.4 | 61.8 | +0.3 |
| intermediate | pet | 61.4 | 60.3 | -1.2 |
| intermediate_aux | clinical | 64.4 | 59.8 | -4.6 |
| intermediate_aux | ct | 64.4 | 61.9 | -2.6 |
| intermediate_aux | pet | 64.4 | 65.5 | +1.0 |
| intermediate_aux_asym | clinical | 62.7 | 59.2 | -3.5 |
| intermediate_aux_asym | ct | 62.7 | 60.0 | -2.7 |
| intermediate_aux_asym | pet | 62.7 | 64.9 | +2.2 |
| intermediate_aux_md | clinical | 65.6 | 59.6 | -6.0 |
| intermediate_aux_md | ct | 65.6 | 63.3 | -2.3 |
| intermediate_aux_md | pet | 65.6 | 66.1 | +0.5 |
| intermediate_md | clinical | 51.4 | 51.8 | +0.3 |
| intermediate_md | ct | 51.4 | 53.9 | +2.4 |
| intermediate_md | pet | 51.4 | 50.1 | -1.3 |
| late | clinical | 65.4 | 60.2 | -5.2 |
| late | ct | 65.4 | 61.1 | -4.3 |
| late | pet | 65.4 | 65.3 | -0.1 |
| m3net2 | clinical | 62.6 | 61.4 | -1.2 |
| m3net2 | ct | 62.6 | 58.5 | -4.1 |
| m3net2 | pet | 62.6 | 65.5 | +2.9 |
| m3net2_d10 | clinical | 61.7 | 61.0 | -0.7 |
| m3net2_d10 | ct | 61.7 | 60.7 | -1.0 |
| m3net2_d10 | pet | 61.7 | 65.0 | +3.3 |
| ridge | clinical | 63.5 | 57.7 | -5.9 |
| ridge | ct | 63.5 | 61.8 | -1.7 |
| ridge | pet | 63.5 | 64.3 | +0.7 |
| rsf | clinical | 68.0 | 63.7 | -4.3 |
| rsf | ct | 68.0 | 64.7 | -3.4 |
| rsf | pet | 68.0 | 67.7 | -0.4 |

## 2b. Oracle gap: modality REMOVED at test time vs. a model TRAINED without it (C-index x100)

Gap = (fused model with the modality removed) - (best oracle trained without it). 0 = as good as having
trained for the missing case; negative = loses to the oracle.

| run | removed | after removal | best oracle | oracle name | gap |
|---|---|---|---|---|---|
| early | clinical | 60.8 | 64.4 | rsf_wo_clinical | -3.7 |
| early | ct | 63.7 | 65.4 | rsf_wo_ct | -1.7 |
| early | pet | 65.2 | 68.3 | rsf_wo_pet | -3.2 |
| gbs | clinical | 62.5 | 64.4 | rsf_wo_clinical | -2.0 |
| gbs | ct | 59.9 | 65.4 | rsf_wo_ct | -5.5 |
| gbs | pet | 65.7 | 68.3 | rsf_wo_pet | -2.6 |
| imputed | clinical | 63.5 | 64.4 | rsf_wo_clinical | -0.9 |
| imputed | ct | 63.4 | 65.4 | rsf_wo_ct | -2.0 |
| imputed | pet | 62.5 | 68.3 | rsf_wo_pet | -5.9 |
| intermediate | clinical | 60.0 | 64.4 | rsf_wo_clinical | -4.4 |
| intermediate | ct | 61.8 | 65.4 | rsf_wo_ct | -3.6 |
| intermediate | pet | 60.3 | 68.3 | rsf_wo_pet | -8.1 |
| intermediate_aux | clinical | 59.8 | 64.4 | rsf_wo_clinical | -4.6 |
| intermediate_aux | ct | 61.9 | 65.4 | rsf_wo_ct | -3.5 |
| intermediate_aux | pet | 65.5 | 68.3 | rsf_wo_pet | -2.9 |
| intermediate_aux_asym | clinical | 59.2 | 64.4 | rsf_wo_clinical | -5.3 |
| intermediate_aux_asym | ct | 60.0 | 65.4 | rsf_wo_ct | -5.4 |
| intermediate_aux_asym | pet | 64.9 | 68.3 | rsf_wo_pet | -3.5 |
| intermediate_aux_md | clinical | 59.6 | 64.4 | rsf_wo_clinical | -4.9 |
| intermediate_aux_md | ct | 63.3 | 65.4 | rsf_wo_ct | -2.1 |
| intermediate_aux_md | pet | 66.1 | 68.3 | rsf_wo_pet | -2.3 |
| intermediate_md | clinical | 51.8 | 64.4 | rsf_wo_clinical | -12.7 |
| intermediate_md | ct | 53.9 | 65.4 | rsf_wo_ct | -11.5 |
| intermediate_md | pet | 50.1 | 68.3 | rsf_wo_pet | -18.2 |
| late | clinical | 60.2 | 64.4 | rsf_wo_clinical | -4.2 |
| late | ct | 61.1 | 65.4 | rsf_wo_ct | -4.3 |
| late | pet | 65.3 | 68.3 | rsf_wo_pet | -3.1 |
| m3net2 | clinical | 61.4 | 64.4 | rsf_wo_clinical | -3.0 |
| m3net2 | ct | 58.5 | 65.4 | rsf_wo_ct | -6.9 |
| m3net2 | pet | 65.5 | 68.3 | rsf_wo_pet | -2.8 |
| m3net2_d10 | clinical | 61.0 | 64.4 | rsf_wo_clinical | -3.4 |
| m3net2_d10 | ct | 60.7 | 65.4 | rsf_wo_ct | -4.7 |
| m3net2_d10 | pet | 65.0 | 68.3 | rsf_wo_pet | -3.4 |
| ridge | clinical | 57.7 | 64.4 | rsf_wo_clinical | -6.8 |
| ridge | ct | 61.8 | 65.4 | rsf_wo_ct | -3.6 |
| ridge | pet | 64.3 | 68.3 | rsf_wo_pet | -4.1 |
| rsf | clinical | 63.7 | 64.4 | rsf_wo_clinical | -0.7 |
| rsf | ct | 64.7 | 65.4 | rsf_wo_ct | -0.7 |
| rsf | pet | 67.7 | 68.3 | rsf_wo_pet | -0.7 |

## 3. Only these modalities are present (same test patients for every column)

| run | clinical | ct | pet | clinical+ct | clinical+pet | ct+pet | clinical+ct+pet |
|---|---|---|---|---|---|---|---|
| early | 65.5 | 59.6 | 52.9 | 65.1 | 64.0 | 60.6 | 64.9 |
| gbs | 60.1 | 62.7 | 56.2 | 64.0 | 59.3 | 61.5 | 63.1 |
| imputed | 61.2 | 62.3 | 57.2 | 63.0 | 64.5 | 64.2 | 64.7 |
| intermediate | 60.2 | 56.9 | 56.4 | 60.2 | 62.6 | 60.2 | 61.6 |
| intermediate_aux | 64.7 | 60.4 | 49.8 | 64.7 | 62.3 | 59.4 | 63.8 |
| intermediate_aux_asym | 65.1 | 60.4 | 49.9 | 64.2 | 61.3 | 58.4 | 62.1 |
| intermediate_aux_md | 63.5 | 60.7 | 51.3 | 65.2 | 63.2 | 59.7 | 64.9 |
| intermediate_md | 51.9 | 51.8 | 54.5 | 50.9 | 53.5 | 52.5 | 51.8 |
| late | 65.4 | 60.4 | 53.3 | 64.9 | 62.0 | 59.6 | 65.2 |
| m3net2 | 63.6 | 60.2 | 52.6 | 64.8 | 60.1 | 60.6 | 62.5 |
| m3net2_d10 | 62.7 | 62.2 | 53.0 | 64.3 | 60.4 | 60.4 | 61.1 |
| ridge | 61.0 | 57.7 | 55.0 | 63.4 | 62.6 | 57.6 | 63.2 |
| rsf | 62.1 | 61.4 | 61.0 | 65.7 | 64.2 | 63.7 | 67.3 |

(about 36 test patients per fold are scored in this table)
