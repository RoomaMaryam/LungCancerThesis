## 1. Accuracy (reference = intermediate; C-index x100; 15 fold results)

| run | C-index | Uno C | td-AUC | diff C vs ref | p (corrected t) |
|---|---|---|---|---|---|
| uni_clinical | 65.0 ± 1.6 | 65.6 ± 2.1 | 66.1 ± 1.9 | -0.3 | 0.941 |
| uni_ct | 63.2 ± 2.4 | 64.9 ± 2.3 | 64.8 ± 3.1 | -2.1 | 0.662 |
| uni_pet | 59.2 ± 2.1 | 59.3 ± 2.1 | 60.0 ± 2.6 | -6.2 | 0.315 |
| late | 66.2 ± 1.9 | 66.0 ± 1.8 | 67.8 ± 2.2 | +0.8 | 0.840 |
| early | 65.3 ± 1.8 | 65.6 ± 1.9 | 66.0 ± 2.0 | -0.0 | 0.997 |
| intermediate | 65.4 ± 1.5 | 67.0 ± 1.8 | 66.5 ± 1.6 | nan | nan |
| imputed | 64.0 ± 1.8 | 65.5 ± 1.9 | 65.1 ± 2.0 | -1.3 | 0.711 |
| m3net2 | 64.4 ± 1.9 | 66.7 ± 1.8 | 65.2 ± 2.3 | -0.9 | 0.842 |
| m3net2_d10 | 66.9 ± 2.0 | 67.4 ± 2.2 | 68.9 ± 2.2 | +1.5 | 0.768 |
| intermediate_md | 61.9 ± 1.7 | 63.4 ± 1.7 | 62.0 ± 1.7 | -3.4 | 0.562 |
| intermediate_aux | 64.0 ± 2.2 | 65.0 ± 1.7 | 64.5 ± 2.6 | -1.4 | 0.796 |
| intermediate_aux_md | 63.7 ± 1.9 | 65.8 ± 1.4 | 64.0 ± 2.5 | -1.6 | 0.745 |
| ridge | 63.5 ± 1.6 | 62.0 ± 2.5 | 65.4 ± 1.7 | -1.8 | 0.700 |
| rsf | 68.3 ± 1.8 | 66.4 ± 1.5 | 69.6 ± 2.4 | +3.0 | 0.549 |
| gbs | 64.6 ± 2.4 | 63.5 ± 2.0 | 65.7 ± 3.2 | -0.8 | 0.897 |
| ridge_wo_clinical | 64.4 ± 2.0 | 62.8 ± 2.1 | 66.7 ± 2.3 | -1.0 | 0.833 |
| ridge_wo_ct | 64.2 ± 1.6 | 64.1 ± 2.0 | 65.7 ± 1.8 | -1.1 | 0.837 |
| ridge_wo_pet | 62.7 ± 1.8 | 62.8 ± 2.2 | 63.9 ± 2.1 | -2.7 | 0.633 |
| rsf_wo_clinical | 64.5 ± 1.8 | 62.3 ± 1.6 | 66.7 ± 2.6 | -0.9 | 0.869 |
| rsf_wo_ct | 65.7 ± 2.1 | 64.6 ± 1.9 | 67.2 ± 2.7 | +0.4 | 0.950 |
| rsf_wo_pet | 68.3 ± 1.7 | 68.2 ± 1.7 | 69.5 ± 2.2 | +3.0 | 0.518 |
| intermediate_aux_asym | 62.4 ± 3.1 | 64.9 ± 2.7 | 63.2 ± 3.9 | -3.0 | 0.652 |

## 2. Robustness: C-index x100 when ONE modality is removed from the test patients

| run | removed | 0 % | 100 % | drop |
|---|---|---|---|---|
| late | clinical | 66.2 | 62.5 | -3.7 |
| late | ct | 66.2 | 63.4 | -2.7 |
| late | pet | 66.2 | 65.3 | -0.9 |
| early | clinical | 65.3 | 61.8 | -3.5 |
| early | ct | 65.3 | 64.1 | -1.3 |
| early | pet | 65.3 | 65.4 | +0.0 |
| intermediate | clinical | 65.4 | 61.1 | -4.2 |
| intermediate | ct | 65.4 | 65.2 | -0.2 |
| intermediate | pet | 65.4 | 63.5 | -1.9 |
| imputed | clinical | 64.0 | 60.7 | -3.4 |
| imputed | ct | 64.0 | 63.8 | -0.2 |
| imputed | pet | 64.0 | 63.8 | -0.3 |
| m3net2 | clinical | 64.4 | 62.6 | -1.8 |
| m3net2 | ct | 64.4 | 64.1 | -0.3 |
| m3net2 | pet | 64.4 | 63.9 | -0.5 |
| m3net2_d10 | clinical | 66.9 | 65.8 | -1.1 |
| m3net2_d10 | ct | 66.9 | 65.4 | -1.5 |
| m3net2_d10 | pet | 66.9 | 66.4 | -0.5 |
| intermediate_md | clinical | 61.9 | 61.6 | -0.4 |
| intermediate_md | ct | 61.9 | 60.7 | -1.3 |
| intermediate_md | pet | 61.9 | 59.7 | -2.2 |
| intermediate_aux | clinical | 64.0 | 60.7 | -3.3 |
| intermediate_aux | ct | 64.0 | 63.4 | -0.6 |
| intermediate_aux | pet | 64.0 | 64.1 | +0.1 |
| intermediate_aux_md | clinical | 63.7 | 60.6 | -3.1 |
| intermediate_aux_md | ct | 63.7 | 62.8 | -0.9 |
| intermediate_aux_md | pet | 63.7 | 63.8 | +0.1 |
| ridge | clinical | 63.5 | 58.7 | -4.8 |
| ridge | ct | 63.5 | 61.8 | -1.8 |
| ridge | pet | 63.5 | 64.2 | +0.7 |
| rsf | clinical | 68.3 | 63.6 | -4.8 |
| rsf | ct | 68.3 | 64.8 | -3.5 |
| rsf | pet | 68.3 | 67.6 | -0.7 |
| gbs | clinical | 64.6 | 62.7 | -1.9 |
| gbs | ct | 64.6 | 59.2 | -5.4 |
| gbs | pet | 64.6 | 65.9 | +1.3 |
| intermediate_aux_asym | clinical | 62.4 | 57.9 | -4.5 |
| intermediate_aux_asym | ct | 62.4 | 63.3 | +0.9 |
| intermediate_aux_asym | pet | 62.4 | 62.3 | -0.1 |

## 2b. Oracle gap: modality REMOVED at test time vs. a model TRAINED without it (C-index x100)

Gap = (fused model with the modality removed) - (best oracle trained without it). 0 = as good as having
trained for the missing case; negative = loses to the oracle.

| run | removed | after removal | best oracle | oracle name | gap |
|---|---|---|---|---|---|
| late | clinical | 62.5 | 64.5 | rsf_wo_clinical | -1.9 |
| late | ct | 63.4 | 65.7 | rsf_wo_ct | -2.3 |
| late | pet | 65.3 | 68.3 | rsf_wo_pet | -3.1 |
| early | clinical | 61.8 | 64.5 | rsf_wo_clinical | -2.7 |
| early | ct | 64.1 | 65.7 | rsf_wo_ct | -1.6 |
| early | pet | 65.4 | 68.3 | rsf_wo_pet | -3.0 |
| intermediate | clinical | 61.1 | 64.5 | rsf_wo_clinical | -3.4 |
| intermediate | ct | 65.2 | 65.7 | rsf_wo_ct | -0.6 |
| intermediate | pet | 63.5 | 68.3 | rsf_wo_pet | -4.9 |
| imputed | clinical | 60.7 | 64.5 | rsf_wo_clinical | -3.8 |
| imputed | ct | 63.8 | 65.7 | rsf_wo_ct | -1.9 |
| imputed | pet | 63.8 | 68.3 | rsf_wo_pet | -4.6 |
| m3net2 | clinical | 62.6 | 64.5 | rsf_wo_clinical | -1.9 |
| m3net2 | ct | 64.1 | 65.7 | rsf_wo_ct | -1.6 |
| m3net2 | pet | 63.9 | 68.3 | rsf_wo_pet | -4.4 |
| m3net2_d10 | clinical | 65.8 | 64.5 | rsf_wo_clinical | +1.3 |
| m3net2_d10 | ct | 65.4 | 65.7 | rsf_wo_ct | -0.3 |
| m3net2_d10 | pet | 66.4 | 68.3 | rsf_wo_pet | -2.0 |
| intermediate_md | clinical | 61.6 | 64.5 | rsf_wo_clinical | -2.9 |
| intermediate_md | ct | 60.7 | 65.7 | rsf_wo_ct | -5.1 |
| intermediate_md | pet | 59.7 | 68.3 | rsf_wo_pet | -8.6 |
| intermediate_aux | clinical | 60.7 | 64.5 | rsf_wo_clinical | -3.8 |
| intermediate_aux | ct | 63.4 | 65.7 | rsf_wo_ct | -2.3 |
| intermediate_aux | pet | 64.1 | 68.3 | rsf_wo_pet | -4.3 |
| intermediate_aux_md | clinical | 60.6 | 64.5 | rsf_wo_clinical | -3.9 |
| intermediate_aux_md | ct | 62.8 | 65.7 | rsf_wo_ct | -2.9 |
| intermediate_aux_md | pet | 63.8 | 68.3 | rsf_wo_pet | -4.5 |
| ridge | clinical | 58.7 | 64.5 | rsf_wo_clinical | -5.7 |
| ridge | ct | 61.8 | 65.7 | rsf_wo_ct | -4.0 |
| ridge | pet | 64.2 | 68.3 | rsf_wo_pet | -4.1 |
| rsf | clinical | 63.6 | 64.5 | rsf_wo_clinical | -0.9 |
| rsf | ct | 64.8 | 65.7 | rsf_wo_ct | -0.9 |
| rsf | pet | 67.6 | 68.3 | rsf_wo_pet | -0.8 |
| gbs | clinical | 62.7 | 64.5 | rsf_wo_clinical | -1.8 |
| gbs | ct | 59.2 | 65.7 | rsf_wo_ct | -6.5 |
| gbs | pet | 65.9 | 68.3 | rsf_wo_pet | -2.5 |
| intermediate_aux_asym | clinical | 57.9 | 64.5 | rsf_wo_clinical | -6.6 |
| intermediate_aux_asym | ct | 63.3 | 65.7 | rsf_wo_ct | -2.4 |
| intermediate_aux_asym | pet | 62.3 | 68.3 | rsf_wo_pet | -6.0 |

## 3. Only these modalities are present (same test patients for every column)

| run | clinical | ct | pet | clinical+ct | clinical+pet | ct+pet | clinical+ct+pet |
|---|---|---|---|---|---|---|---|
| late | 65.4 | 60.4 | 57.0 | 64.9 | 64.3 | 62.6 | 66.2 |
| early | 65.5 | 59.7 | 54.8 | 65.2 | 64.4 | 61.4 | 65.2 |
| intermediate | 61.4 | 56.2 | 62.1 | 62.5 | 64.3 | 60.5 | 64.3 |
| imputed | 62.6 | 59.4 | 60.0 | 63.3 | 64.3 | 60.9 | 63.8 |
| m3net2 | 63.3 | 59.4 | 59.9 | 63.1 | 64.5 | 62.4 | 63.9 |
| m3net2_d10 | 63.7 | 61.2 | 60.2 | 65.5 | 66.1 | 65.3 | 66.6 |
| intermediate_md | 57.9 | 58.6 | 60.2 | 58.8 | 61.5 | 61.3 | 61.5 |
| intermediate_aux | 63.7 | 60.3 | 59.0 | 63.8 | 63.9 | 60.5 | 63.8 |
| intermediate_aux_md | 62.0 | 60.9 | 58.5 | 62.8 | 62.0 | 60.4 | 62.7 |
| ridge | 61.1 | 57.8 | 55.0 | 63.5 | 62.6 | 58.8 | 63.3 |
| rsf | 62.5 | 61.2 | 61.1 | 65.5 | 64.4 | 63.7 | 67.7 |
| gbs | 60.1 | 62.2 | 56.7 | 64.1 | 58.4 | 61.6 | 62.9 |
| intermediate_aux_asym | 64.0 | 57.8 | 61.1 | 62.5 | 64.1 | 58.6 | 62.8 |

(about 36 test patients per fold are scored in this table)
