## 1. Accuracy (reference = intermediate; C-index x100; 15 fold results)

| run | C-index | Uno C | td-AUC | diff C vs ref | p (corrected t) |
|---|---|---|---|---|---|
| uni_clinical | 65.0 ± 1.6 | 65.6 ± 2.1 | 66.1 ± 1.9 | +2.5 | 0.720 |
| uni_ct | 63.2 ± 2.4 | 64.9 ± 2.3 | 64.8 ± 3.1 | +0.7 | 0.904 |
| uni_pet | 50.6 ± 2.9 | 49.4 ± 1.6 | 52.1 ± 3.9 | -12.0 | 0.098 |
| late | 64.5 ± 2.3 | 63.6 ± 2.6 | 66.0 ± 2.4 | +2.0 | 0.788 |
| early | 64.8 ± 2.0 | 65.5 ± 2.0 | 65.4 ± 2.2 | +2.2 | 0.743 |
| intermediate | 62.6 ± 2.7 | 64.0 ± 2.7 | 64.2 ± 2.9 | nan | nan |
| imputed | 61.6 ± 2.0 | 62.0 ± 2.1 | 62.3 ± 2.4 | -1.0 | 0.882 |
| intermediate_md | 51.2 ± 1.7 | 50.3 ± 1.9 | 51.5 ± 2.2 | -11.4 | 0.079 |
| intermediate_aux | 64.4 ± 1.9 | 65.8 ± 2.0 | 65.3 ± 2.3 | +1.9 | 0.733 |
| intermediate_aux_md | 65.6 ± 2.4 | 66.4 ± 2.1 | 66.3 ± 2.8 | +3.1 | 0.619 |

## 2. Robustness: C-index x100 when ONE modality is removed from the test patients

| run | removed | 0 % | 100 % | drop |
|---|---|---|---|---|
| late | clinical | 64.5 | 59.0 | -5.5 |
| late | ct | 64.5 | 61.0 | -3.5 |
| late | pet | 64.5 | 65.3 | +0.8 |
| early | clinical | 64.8 | 60.0 | -4.8 |
| early | ct | 64.8 | 63.7 | -1.1 |
| early | pet | 64.8 | 65.2 | +0.4 |
| intermediate | clinical | 62.6 | 60.1 | -2.5 |
| intermediate | ct | 62.6 | 57.6 | -4.9 |
| intermediate | pet | 62.6 | 62.4 | -0.2 |
| imputed | clinical | 61.6 | 61.3 | -0.2 |
| imputed | ct | 61.6 | 60.6 | -0.9 |
| imputed | pet | 61.6 | 61.8 | +0.2 |
| intermediate_md | clinical | 51.2 | 50.5 | -0.7 |
| intermediate_md | ct | 51.2 | 50.0 | -1.2 |
| intermediate_md | pet | 51.2 | 52.6 | +1.4 |
| intermediate_aux | clinical | 64.4 | 60.2 | -4.2 |
| intermediate_aux | ct | 64.4 | 63.2 | -1.3 |
| intermediate_aux | pet | 64.4 | 65.0 | +0.6 |
| intermediate_aux_md | clinical | 65.6 | 63.6 | -2.1 |
| intermediate_aux_md | ct | 65.6 | 63.9 | -1.8 |
| intermediate_aux_md | pet | 65.6 | 65.7 | +0.0 |

## 3. Only these modalities are present (same test patients for every column)

| run | clinical | ct | pet | clinical+ct | clinical+pet | ct+pet | clinical+ct+pet |
|---|---|---|---|---|---|---|---|
| late | 64.2 | 60.5 | 49.7 | 63.3 | 58.3 | 57.6 | 61.9 |
| early | 63.8 | 59.9 | 51.6 | 63.7 | 62.4 | 60.1 | 63.1 |
| intermediate | 55.6 | 60.4 | 46.6 | 60.7 | 56.2 | 59.4 | 61.3 |
| imputed | 59.3 | 60.1 | 48.5 | 60.0 | 59.2 | 60.3 | 60.1 |
| intermediate_md | 50.7 | 51.2 | 48.1 | 53.0 | 50.6 | 51.0 | 52.1 |
| intermediate_aux | 63.3 | 61.9 | 48.7 | 63.5 | 61.8 | 59.9 | 63.0 |
| intermediate_aux_md | 62.5 | 62.3 | 56.9 | 64.1 | 62.8 | 63.6 | 64.1 |

(about 29 test patients per fold are scored in this table)
