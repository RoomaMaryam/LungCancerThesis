## 1. Accuracy (reference = m3net2; C-index x100; 15 fold results)

| run | C-index | Uno C | td-AUC | diff C vs ref | p (corrected t) |
|---|---|---|---|---|---|
| m3net2 | 62.6 ± 1.8 | 63.3 ± 1.7 | 63.3 ± 2.0 | nan | nan |
| m3net2_d10 | 61.7 ± 2.1 | 62.5 ± 2.0 | 63.7 ± 2.4 | -0.9 | 0.878 |

## 2. Robustness: C-index x100 when ONE modality is removed from the test patients

| run | removed | 0 % | 100 % | drop |
|---|---|---|---|---|
| m3net2 | clinical | 62.6 | 61.4 | -1.2 |
| m3net2 | ct | 62.6 | 58.5 | -4.1 |
| m3net2 | pet | 62.6 | 65.5 | +2.9 |
| m3net2_d10 | clinical | 61.7 | 61.0 | -0.7 |
| m3net2_d10 | ct | 61.7 | 60.7 | -1.0 |
| m3net2_d10 | pet | 61.7 | 65.0 | +3.3 |

## 3. Only these modalities are present (same test patients for every column)

| run | clinical | ct | pet | clinical+ct | clinical+pet | ct+pet | clinical+ct+pet |
|---|---|---|---|---|---|---|---|
| m3net2 | 63.6 | 60.2 | 52.6 | 64.8 | 60.1 | 60.6 | 62.5 |
| m3net2_d10 | 62.7 | 62.2 | 53.0 | 64.3 | 60.4 | 60.4 | 61.1 |

(about 36 test patients per fold are scored in this table)
