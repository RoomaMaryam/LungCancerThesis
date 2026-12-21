## 1. Accuracy (reference = intermediate; C-index x100; 15 fold results)

| run | C-index | Uno C | td-AUC | diff C vs ref | p (corrected t) |
|---|---|---|---|---|---|
| m3net2 | 64.4 ± 1.9 | 66.7 ± 1.8 | 65.2 ± 2.3 | -0.9 | 0.842 |
| m3net2_d10 | 66.9 ± 2.0 | 67.4 ± 2.2 | 68.9 ± 2.2 | +1.5 | 0.768 |
| intermediate | 65.4 ± 1.5 | 67.0 ± 1.8 | 66.5 ± 1.6 | nan | nan |

## 2. Robustness: C-index x100 when ONE modality is removed from the test patients

| run | removed | 0 % | 100 % | drop |
|---|---|---|---|---|
| m3net2 | clinical | 64.4 | 62.6 | -1.8 |
| m3net2 | ct | 64.4 | 64.1 | -0.3 |
| m3net2 | pet | 64.4 | 63.9 | -0.5 |
| m3net2_d10 | clinical | 66.9 | 65.8 | -1.1 |
| m3net2_d10 | ct | 66.9 | 65.4 | -1.5 |
| m3net2_d10 | pet | 66.9 | 66.4 | -0.5 |
| intermediate | clinical | 65.4 | 61.1 | -4.2 |
| intermediate | ct | 65.4 | 65.2 | -0.2 |
| intermediate | pet | 65.4 | 63.5 | -1.9 |

## 3. Only these modalities are present (same test patients for every column)

| run | clinical | ct | pet | clinical+ct | clinical+pet | ct+pet | clinical+ct+pet |
|---|---|---|---|---|---|---|---|
| m3net2 | 63.3 | 59.4 | 59.9 | 63.1 | 64.5 | 62.4 | 63.9 |
| m3net2_d10 | 63.7 | 61.2 | 60.2 | 65.5 | 66.1 | 65.3 | 66.6 |
| intermediate | 61.4 | 56.2 | 62.1 | 62.5 | 64.3 | 60.5 | 64.3 |

(about 36 test patients per fold are scored in this table)
