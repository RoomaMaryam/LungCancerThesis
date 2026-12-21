"""NSCLC Radiogenomics clinical table -> data/radiogenomics/clinical.csv (survival + features).

  python scripts/prepare_clinical.py --labels "<xls>" --out data/radiogenomics

What it does (all decisions are printed, nothing is silent):
  * survival time = days from SURGERY to death / last-known-alive.
    Surgery date = CT Date + 'Days between CT and surgery'. For dead patients this reproduces the
    table's own 'Time to Death (days)' column; the script prints how many rows agree (check it!).
  * event = 1 if Survival Status == Dead.
  * 'Not Collected' / 'Not Assessed' / ... -> NaN (these are REAL missing clinical values).
  * LEAKAGE columns are never used as features: recurrence, dates, survival, death, last alive.
  * 'Patient affiliation' (site) and the treatment columns (adjuvant / chemo / radiation) are
    excluded by default (site = batch effect; treatment is decided after baseline).
    Add --include-treatment to keep the treatment columns.
Prints the numeric/categorical lists to paste into configs/default.yaml.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

MISSING = {"not collected", "not assessed", "not recorded in database", "unknown", "", "nan", "na", "n/a"}
LOC = {"Tumor Location (choice=RUL)": "loc_rul", "Tumor Location (choice=RML)": "loc_rml",
       "Tumor Location (choice=RLL)": "loc_rll", "Tumor Location (choice=LUL)": "loc_lul",
       "Tumor Location (choice=LLL)": "loc_lll", "Tumor Location (choice=L Lingula)": "loc_lingula"}
NUMERIC = {"Age at Histological Diagnosis": "age", "Weight (lbs)": "weight_lbs", "Pack Years": "pack_years"}
CATEG = {"Gender": "sex", "Ethnicity": "ethnicity", "Smoking status": "smoking", "%GG": "pct_gg",
         "Histology": "histology", "Pathological T stage": "t_stage", "Pathological N stage": "n_stage",
         "Pathological M stage": "m_stage", "Histopathological Grade": "grade",
         "Lymphovascular invasion": "lvi", "Pleural invasion (elastic, visceral, or parietal)": "pleural_inv",
         "EGFR mutation status": "egfr", "KRAS mutation status": "kras", "ALK translocation status": "alk"}
TREAT = {"Adjuvant Treatment": "adjuvant", "Chemotherapy": "chemo", "Radiation": "radiation"}


def read_table(path):
    try:
        df = pd.read_excel(path)
    except Exception:
        df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def clean_cat(s: pd.Series) -> pd.Series:
    s = s.astype(object).where(s.notna(), None)
    s = s.map(lambda v: None if v is None or str(v).strip().lower() in MISSING else str(v).strip())
    return s


def stage_simplify(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    m = re.match(r"^([TNM][0-4X])", v.upper())
    return m.group(1) if m else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="data/radiogenomics")
    ap.add_argument("--include-treatment", action="store_true")
    a = ap.parse_args()
    df = read_table(a.labels)
    out = pd.DataFrame({"patient_id": df["Case ID"].astype(str).str.strip()})

    d = lambda c: pd.to_datetime(df[c], format="%m/%d/%Y", errors="coerce")  # noqa: E731
    surgery = d("CT Date") + pd.to_timedelta(pd.to_numeric(df["Days between CT and surgery"], errors="coerce"), unit="D")
    dead = df["Survival Status"].astype(str).str.strip().str.lower().eq("dead")
    t_alive = (d("Date of Last Known Alive") - surgery).dt.days
    t_death_dates = (d("Date of Death") - surgery).dt.days
    t_death_col = pd.to_numeric(df["Time to Death (days)"], errors="coerce")
    both = dead & t_death_col.notna() & t_death_dates.notna()
    agree = int((t_death_col[both] - t_death_dates[both]).abs().le(1).sum())
    print(f"[check] dead patients where (death date - surgery) matches 'Time to Death (days)' (+-1 d): {agree}/{int(both.sum())}")
    out["os_event"] = dead.astype(int)
    out["os_time"] = np.where(dead, t_death_col.fillna(t_death_dates), t_alive).astype(float)
    bad = out.os_time.isna() | (out.os_time <= 0)
    print(f"[survival] rows: {len(out)} | events: {int(out.os_event.sum())} | invalid/non-positive time: {int(bad.sum())}")
    if bad.any():
        print("  dropped:", out.patient_id[bad].tolist())
    print("[survival] follow-up days: median %.0f, min %.0f, max %.0f" % (out.os_time[~bad].median(), out.os_time[~bad].min(), out.os_time[~bad].max()))

    num_cols, cat_cols = [], []
    for src, name in NUMERIC.items():
        x = pd.to_numeric(df[src], errors="coerce")  # 'Not Collected' -> NaN
        out[name] = x
        num_cols.append(name)
    for src, name in CATEG.items():
        x = clean_cat(df[src])
        if name.endswith("_stage"):
            x = x.map(stage_simplify)
        out[name] = x
        cat_cols.append(name)
    for src, name in LOC.items():  # tumour location: Checked -> 1
        out[name] = df[src].astype(str).str.strip().str.lower().eq("checked").astype(float)
        cat_cols.append(name)
    if a.include_treatment:
        for src, name in TREAT.items():
            out[name] = clean_cat(df[src])
            cat_cols.append(name)

    out = out[~bad].reset_index(drop=True)
    dst = Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst / "clinical.csv", index=False)
    print(f"\nsaved {dst/'clinical.csv'}  shape={out.shape}")
    print("\nmissing % per feature (these are natural missing values the model must handle):")
    print((out[num_cols + cat_cols].isna().mean() * 100).round(1).sort_values(ascending=False).to_string())
    print("\n--- paste into configs/default.yaml (data: section) ---")
    print(f"  dir: {str(dst).replace(chr(92), '/')}")
    print(f"  numeric: [{', '.join(num_cols)}]")
    print(f"  categorical: [{', '.join(cat_cols)}]")


if __name__ == "__main__":
    main()