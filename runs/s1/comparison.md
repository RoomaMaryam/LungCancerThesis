## 1. Accuracy (reference = intermediate; C-index x100; 15 fold results)

| run | C-index | Uno C | td-AUC | diff C vs ref | p (corrected t) |
|---|---|---|---|---|---|
| uni_clinical | 65.0 ± 1.6 | 65.6 ± 2.1 | 66.1 ± 1.9 | +0.1 | 0.989 |
| uni_ct | 63.2 ± 2.4 | 64.9 ± 2.3 | 64.8 ± 3.1 | -1.7 | 0.687 |
| late | 65.3 ± 1.8 | 66.7 ± 1.9 | 66.2 ± 2.1 | +0.3 | 0.935 |
| early | 65.2 ± 1.8 | 66.3 ± 2.0 | 65.7 ± 2.2 | +0.2 | 0.954 |
| intermediate | 65.0 ± 2.0 | 65.4 ± 1.8 | 65.7 ± 2.5 | nan | nan |
| imputed | 63.8 ± 2.0 | 64.8 ± 2.1 | 64.9 ± 2.5 | -1.2 | 0.817 |
| intermediate_md | 57.4 ± 2.4 | 60.2 ± 2.4 | 57.9 ± 2.8 | -7.6 | 0.137 |
| intermediate_aux | 65.6 ± 2.2 | 66.4 ± 2.2 | 65.6 ± 2.6 | +0.6 | 0.867 |
| intermediate_aux_md | 65.4 ± 2.0 | 65.7 ± 2.3 | 66.6 ± 2.1 | +0.4 | 0.910 |

## 2. Robustness: C-index x100 when ONE modality is removed from the test patients

| run | removed | 0 % | 100 % | drop |
|---|---|---|---|---|
| late | clinical | 65.3 | 61.1 | -4.2 |
| late | ct | 65.3 | 65.0 | -0.2 |
| early | clinical | 65.2 | 60.5 | -4.7 |
| early | ct | 65.2 | 65.3 | +0.1 |
| intermediate | clinical | 65.0 | 59.6 | -5.4 |
| intermediate | ct | 65.0 | 61.5 | -3.4 |
| imputed | clinical | 63.8 | 61.2 | -2.6 |
| imputed | ct | 63.8 | 60.2 | -3.6 |
| intermediate_md | clinical | 57.4 | 55.9 | -1.5 |
| intermediate_md | ct | 57.4 | 55.6 | -1.8 |
| intermediate_aux | clinical | 65.6 | 61.5 | -4.1 |
| intermediate_aux | ct | 65.6 | 63.5 | -2.1 |
| intermediate_aux_md | clinical | 65.4 | 58.4 | -7.0 |
| intermediate_aux_md | ct | 65.4 | 64.9 | -0.5 |

## 3. Only these modalities are present (same test patients for every column)

| run | clinical | ct | clinical+ct |
|---|---|---|---|
| late | 65.1 | 61.1 | 65.3 |
| early | 65.3 | 60.5 | 65.2 |
| intermediate | 61.6 | 59.6 | 65.0 |
| imputed | 60.2 | 61.2 | 63.7 |
| intermediate_md | 55.5 | 55.9 | 57.5 |
| intermediate_aux | 63.6 | 61.6 | 65.7 |
| intermediate_aux_md | 65.0 | 58.5 | 65.4 |

(about 41 test patients per fold are scored in this table)
