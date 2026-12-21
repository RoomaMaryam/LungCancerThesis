"""Pick ONE CT series and ONE PET series per patient (READ-ONLY, header reads only).

  python scripts/select_series.py --root data/nsclc_radiogenomics --labels "$labels" --out runs/inventory

Rules (printed counts let you check them):
  CT : Modality CT, >= 30 slices, description NOT scout/topogram/localizer/sagittal/coronal/MIP/dose.
       Prefer the study whose date == 'CT Date' in the clinical table (else the closest one);
       inside it take the series with most slices.
  PET: Modality PT, >= 30 slices, description NOT NAC / non-AC / sagittal / coronal / MIP.
       Prefer explicit attenuation-corrected names (MAC, CTAC, _AC, ATTENUATION), then the rest;
       prefer the study closest to the CT date; most slices wins ties.
Empty series folders (no files) are ignored and COUNTED per patient: if a patient has CT/PET
folders that are empty, the modality is 'missing' only because the download is incomplete.

Output: <out>/selected_series.csv and <out>/selection_report.txt
"""
import argparse
import re
from pathlib import Path

import pandas as pd
import pydicom

BAD_CT = re.compile(r"scout|topogram|localiz|scanogram|\bsag|\bcor|coronal|sagittal|mip|dose|report|screen|patient\s*protocol", re.I)
BAD_PT = re.compile(r"\bnac\b|non[-_ ]?ac|nonattn|\bsag|\bcor|coronal|sagittal|mip|_nac|nac_|scout|report", re.I)
AC_PT = re.compile(r"mac|ctac|_ac\b|_ac_|\bac\b|attenuation|attn", re.I)


def read_table(path):
    try:
        df = pd.read_excel(path)
    except Exception:
        df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def scan(root: Path) -> pd.DataFrame:
    rows = []
    pats = sorted(p for p in root.iterdir() if p.is_dir())
    for i, pat in enumerate(pats, 1):
        for study in sorted(p for p in pat.iterdir() if p.is_dir()):
            for ser in sorted(p for p in study.iterdir() if p.is_dir()):
                files = [f for f in ser.iterdir() if f.is_file()]
                r = dict(patient=pat.name, series_dir=str(ser), n_files=len(files), modality=None,
                         desc="", study_date=None, thickness=None, error=None)
                if files:
                    try:
                        ds = pydicom.dcmread(str(files[0]), stop_before_pixels=True, force=True)
                        r.update(modality=getattr(ds, "Modality", None), desc=str(getattr(ds, "SeriesDescription", "")),
                                 study_date=pd.to_datetime(str(getattr(ds, "StudyDate", "")), format="%Y%m%d", errors="coerce"),
                                 thickness=getattr(ds, "SliceThickness", None))
                    except Exception as e:  # noqa: BLE001
                        r["error"] = f"{type(e).__name__}: {e}"
                rows.append(r)
        if i % 50 == 0:
            print(f"  scanned {i}/{len(pats)} patients", flush=True)
    return pd.DataFrame(rows)


def pick(cands: pd.DataFrame, ref_date, prefer_ac=False):
    if cands.empty:
        return None
    c = cands.copy()
    c["dd"] = (c.study_date - ref_date).abs().dt.days if pd.notna(ref_date) else 0
    c["dd"] = c["dd"].fillna(9999)
    c["ac"] = c.desc.map(lambda s: 0 if (prefer_ac and AC_PT.search(s)) else 1) if prefer_ac else 0
    return c.sort_values(["dd", "ac", "n_files"], ascending=[True, True, False]).iloc[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="runs/inventory")
    ap.add_argument("--allow-post-surgery", action="store_true",
                    help="keep scans dated after surgery (NOT recommended: leaks information from after time zero)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lab = read_table(a.labels)
    ct_date = dict(zip(lab["Case ID"].astype(str).str.strip(), pd.to_datetime(lab["CT Date"], format="%m/%d/%Y", errors="coerce")))
    inv = scan(Path(a.root))
    # surgery date = CT Date + 'Days between CT and surgery' (time zero of the survival data).
    surgery = dict(zip(lab["Case ID"].astype(str).str.strip(),
                       pd.to_datetime(lab["CT Date"], format="%m/%d/%Y", errors="coerce")
                       + pd.to_timedelta(pd.to_numeric(lab["Days between CT and surgery"], errors="coerce"), unit="D")))
    rows = []
    n_ct_post = n_pt_post = 0
    for pid in sorted(inv.patient.unique()):
        g = inv[inv.patient == pid]
        ref = ct_date.get(pid, pd.NaT)
        surg = surgery.get(pid, pd.NaT)
        ct = g[(g.modality == "CT") & (g.n_files >= 30) & ~g.desc.str.contains(BAD_CT)]
        pt = g[(g.modality == "PT") & (g.n_files >= 30) & ~g.desc.str.contains(BAD_PT)]
        if pd.notna(surg) and not a.allow_post_surgery:
            # scans dated AFTER surgery would leak information from after time zero -> not allowed
            n_ct_post += int((ct.study_date > surg).any() and (ct.study_date <= surg).sum() == 0)
            n_pt_post += int((pt.study_date > surg).any() and (pt.study_date <= surg).sum() == 0)
            ct, pt = ct[ct.study_date <= surg], pt[pt.study_date <= surg]
        c, p = pick(ct, ref), pick(pt, ref, prefer_ac=True)
        rows.append(dict(
            ct_days_before_surgery=None if c is None or pd.isna(surg) else (surg - c.study_date).days,
            pet_days_before_surgery=None if p is None or pd.isna(surg) else (surg - p.study_date).days,
            patient_id=pid, n_series=len(g), n_empty_series=int((g.n_files == 0).sum()),
            ct_dir=None if c is None else c.series_dir, ct_desc=None if c is None else c.desc,
            ct_slices=None if c is None else c.n_files, ct_date=None if c is None else c.study_date,
            ct_date_matches_table=None if c is None or pd.isna(ref) else bool(c.study_date == ref),
            pet_dir=None if p is None else p.series_dir, pet_desc=None if p is None else p.desc,
            pet_slices=None if p is None else p.n_files, pet_date=None if p is None else p.study_date))
    sel = pd.DataFrame(rows)
    sel.to_csv(out / "selected_series.csv", index=False)

    has_ct, has_pet = sel.ct_dir.notna(), sel.pet_dir.notna()
    L = [f"patients: {len(sel)}",
         f"series folders: {len(inv)} | empty: {int((inv.n_files == 0).sum())}",
         f"patients with a usable CT : {int(has_ct.sum())}",
         f"patients with a usable PET: {int(has_pet.sum())}",
         f"CT and PET both: {int((has_ct & has_pet).sum())} | CT only: {int((has_ct & ~has_pet).sum())} | "
         f"PET only: {int((~has_ct & has_pet).sum())} | neither: {int((~has_ct & ~has_pet).sum())}",
         f"chosen CT study date == table CT Date: {int((sel.ct_date_matches_table == True).sum())} / {int(has_ct.sum())}",  # noqa: E712
         f"patients with NO usable CT that have empty series folders (download problem?): "
         f"{int((~has_ct & (sel.n_empty_series > 0)).sum())}",
         f"patients whose ONLY usable CT / PET is dated after surgery (set to missing): {n_ct_post} / {n_pt_post}",
         "CT days before surgery (chosen):", sel.ct_days_before_surgery.describe().round(1).to_string(),
         "PET days before surgery (chosen):", sel.pet_days_before_surgery.describe().round(1).to_string(),
         "\nchosen CT descriptions:", sel.ct_desc.value_counts().head(12).to_string(),
         "\nchosen PET descriptions:", sel.pet_desc.value_counts().head(12).to_string(),
         "\nCT slices:", sel.ct_slices.describe().round(1).to_string()]
    (out / "selection_report.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\nSaved {out/'selected_series.csv'} and {out/'selection_report.txt'}")


if __name__ == "__main__":
    main()