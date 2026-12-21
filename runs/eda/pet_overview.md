# PET overview: 183 of 211 patients have features (16 failed, 12 without a selected PET)
- groups for the p-values: poor = died <= 730 d, good = follow-up >= 1095 d
- patients whose lung_suv_median is outside (0.1, 1.2) (check their QC picture): 0
- p-values are unadjusted for 16 features: with ~60 deaths expect 0-1 'significant' ones by chance alone

| Feature | n | median | min - max | poor vs good p |
|---|---|---|---|---|
| suv_max | 183 | 5.70 | 1.59 - 29.62 | 0.004 |
| suv_peak | 183 | 4.33 | 1.26 - 22.85 | 0.004 |
| suv_p99 | 183 | 1.60 | 0.90 - 4.98 | 0.013 |
| suv_mean_lesion41 | 183 | 3.28 | 1.12 - 17.04 | 0.005 |
| suv_std_lesion41 | 183 | 0.80 | 0.11 - 4.10 | 0.005 |
| suv_cv_lesion41 | 183 | 0.24 | 0.10 - 0.38 | 0.992 |
| mtv_2_5_ml | 183 | 5.57 | 0.00 - 251.23 | 0.004 |
| tlg_2_5 | 183 | 19.12 | 0.00 - 935.89 | 0.002 |
| mtv_41_ml | 183 | 6.26 | 0.25 - 1168.19 | 0.216 |
| tlg_41 | 183 | 23.86 | 1.73 - 1853.64 | 0.006 |
| n_hot_2_5 | 183 | 1.00 | 0.00 - 6.00 | 0.195 |
| frac_primary_2_5 | 183 | 0.69 | 0.00 - 1.00 | 0.579 |
| lung_suv_median | 183 | 0.54 | 0.26 - 1.18 | 0.225 |
| lung_suv_p95 | 183 | 1.13 | 0.66 - 3.03 | 0.063 |
| tbr | 183 | 10.04 | 2.64 - 55.86 | 0.033 |
| max_z_rel | 183 | 0.51 | 0.03 - 0.95 | 0.487 |