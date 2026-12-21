## 1. Accuracy (reference = intermediate; C-index x100; 15 fold results)

| run | C-index | Uno C | td-AUC | diff C vs ref | p (corrected t) |
|---|---|---|---|---|---|
| intermediate | 64.0 ± 2.3 | 64.4 ± 2.4 | 65.2 ± 2.8 | nan | nan |
| imputed | 59.3 ± 1.6 | 59.5 ± 1.7 | 59.8 ± 1.9 | -4.7 | 0.315 |
| intermediate_aux | 64.4 ± 2.8 | 66.5 ± 2.3 | 64.8 ± 3.2 | +0.4 | 0.956 |
| intermediate_aux_md | 66.8 ± 2.0 | 68.6 ± 2.1 | 68.5 ± 2.2 | +2.8 | 0.669 |

## 2. Robustness: C-index x100 when ONE modality is removed from the test patients

| run | removed | 0 % | 100 % | drop |
|---|---|---|---|---|
| intermediate | clinical | 64.0 | 60.2 | -3.8 |
| intermediate | ct | 64.0 | 62.9 | -1.0 |
| intermediate | text | 64.0 | 63.9 | -0.1 |
| imputed | clinical | 59.3 | 56.1 | -3.2 |
| imputed | ct | 59.3 | 63.2 | +3.9 |
| imputed | text | 59.3 | 59.1 | -0.2 |
| intermediate_aux | clinical | 64.4 | 57.8 | -6.6 |
| intermediate_aux | ct | 64.4 | 63.7 | -0.6 |
| intermediate_aux | text | 64.4 | 64.3 | -0.1 |
| intermediate_aux_md | clinical | 66.8 | 60.7 | -6.0 |
| intermediate_aux_md | ct | 66.8 | 64.4 | -2.3 |
| intermediate_aux_md | text | 66.8 | 66.8 | +0.0 |

## 3. Only these modalities are present (same test patients for every column)

| run | clinical | ct | text | clinical+ct | clinical+text | ct+text | clinical+ct+text |
|---|---|---|---|---|---|---|---|
| intermediate | 62.8 | 59.9 | 53.1 | 64.0 | 63.0 | 60.2 | 64.0 |
| imputed | 63.0 | 55.7 | 51.2 | 59.1 | 63.2 | 56.0 | 59.2 |
| intermediate_aux | 63.7 | 57.6 | 51.2 | 64.3 | 63.7 | 57.8 | 64.4 |
| intermediate_aux_md | 64.4 | 60.7 | 50.4 | 66.8 | 64.4 | 60.8 | 66.8 |

(about 41 test patients per fold are scored in this table)
