## 1. Cohort
- patients 211 | deaths (events) 63 (30 %) | censored 148 (70 %)
- survival time days: median 1123, IQR 590-1777, max 3388; median follow-up (reverse KM) 1477 days = 4.0 y
- site (id prefix): R01 162, AMC 49
- known dead by 1 y: 21 | known alive at 1 y: 173 | censored before 1 y: 17
- known dead by 2 y: 36 | known alive at 2 y: 144 | censored before 2 y: 31
- known dead by 3 y: 48 | known alive at 3 y: 108 | censored before 3 y: 55

## 2. Events per variable (rule of thumb: >= 10 events per predictor for a stable model)
- 63 events vs 23 clinical columns -> 2.7 events per variable
- ct: 209 patients, 63 events, 2048 dimensions -> 0.031 events per dimension  (a model fitted on this cannot be stable; it can only use a few directions)
- pet: 183 patients, 59 events, 16 dimensions -> 3.688 events per dimension
- text(AIM): 42 patients, 3 events, 64 dimensions -> 0.047 events per dimension  (a model fitted on this cannot be stable; it can only use a few directions)

## 3. Which modalities does each patient have?
pattern (clinical,ct,pet,text(AIM))   n  events
                               1110 155      56
                               1111  28       3
                               1100  13       4
                               1101  13       0
                               1001   1       0
                               1000   1       0

Availability by site:
     clinical   ct  pet  text(AIM)    n
0                                      
AMC        49   48   33         42   49
R01       162  161  150          0  162

AIM site confound: AIM present in 42 patients, all sites: {'AMC': 42, 'R01': 0}

## 4. Clinical features: missingness and UNIVARIATE survival signal (no model, no training)
    feature           type  missing %   n   |C|                   note  log-rank p
        age        numeric      0.000 211 0.591 C=0.59 (higher->worse)         NaN
 weight_lbs        numeric     27.962 152 0.528 C=0.53 (higher->worse)         NaN
 pack_years        numeric     26.540 155 0.507 C=0.51 (higher->worse)         NaN
        sex categorical(2)      0.000 211   NaN                              0.001
    n_stage categorical(3)     23.223 162   NaN                              0.001
    loc_rul categorical(2)      0.000 211   NaN                              0.008
    smoking categorical(3)      0.000 211   NaN                              0.028
    m_stage categorical(2)     23.223 162   NaN                              0.031
       egfr categorical(2)     18.483 172   NaN                              0.056
     pct_gg categorical(6)     30.806 146   NaN                              0.070
    t_stage categorical(5)     23.223 162   NaN                              0.105
  histology categorical(3)      0.000 211   NaN                              0.135
      grade categorical(5)     23.223 162   NaN                              0.205
        lvi categorical(2)     27.014 154   NaN                              0.221
    loc_rll categorical(2)      0.000 211   NaN                              0.269
    loc_lul categorical(2)      0.000 211   NaN                              0.305
    loc_rml categorical(2)      0.000 211   NaN                              0.377
  ethnicity categorical(5)     23.223 162   NaN                              0.479
pleural_inv categorical(2)     24.645 159   NaN                              0.501
loc_lingula categorical(2)      0.000 211   NaN                              0.530
    loc_lll categorical(2)      0.000 211   NaN                              0.693
       kras categorical(2)     18.957 171   NaN                              0.817
        alk categorical(2)     25.592 157   NaN                                NaN

(raw log-rank p; 5 of 19 categoricals below 0.05; with this many tests 1-2 are expected by chance, so only p < ~0.01 deserves attention)

## 5. How much does the CT vector contain?
- 209 patients x 2048 dims; PCA components for 50/80/90 % variance: 5/14/24
- read: the fewer components needed, the fewer 'real' numbers the vector holds; either way a model sees ~170 training patients, and the encoder was not trained on lung CT, so which directions relate to the tumour is unknown

## 6. How precisely can THIS cohort measure a C-index?
- bootstrap 95 % interval of a single C-index (example 'age', n=211): width 0.155, standard error 0.040
- model differences of 1-3 C-index points are smaller than this standard error. Repeated CV reduces split noise, NOT this sampling noise.

figure: runs\eda\eda.png