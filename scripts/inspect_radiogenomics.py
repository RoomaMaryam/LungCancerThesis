"""READ-ONLY inventory of the NSCLC Radiogenomics download and its clinical table.

Nothing is modified or deleted. Run it, then send me `runs/inventory/report.txt`
(and, if you like, the first rows of `series_inventory.csv`).

  (PowerShell, one line; put the real file name of your labels file)
  python scripts/inspect_radiogenomics.py --root "data/nsclc_radiogenomics" --labels "E:/MyThesis/Lungs cancer/<your labels file>.xls" --out runs/inventory

Expected image layout (TCIA download):  <root>/<patient>/<study folder>/<series folder>/*.dcm
Only the FIRST file of each series is read (header only, no pixels), so this is fast.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pydicom


def first_dicom(series_dir: Path):
    n = 0
    first = None
    for p in series_dir.iterdir():
        if p.is_file():
            n += 1
            if first is None and p.suffix.lower() in {".dcm", ""}:
                first = p
    if first is None:  # any file
        first = next((p for p in series_dir.iterdir() if p.is_file()), None)
    return first, n


def inventory(root: Path) -> pd.DataFrame:
    rows = []
    patients = sorted(p for p in root.iterdir() if p.is_dir())
    for i, pat in enumerate(patients, 1):
        for study in sorted(p for p in pat.iterdir() if p.is_dir()):
            for series in sorted(p for p in study.iterdir() if p.is_dir()):
                f, n = first_dicom(series)
                row = dict(patient=pat.name, study_folder=study.name, series_folder=series.name,
                           n_files=n, modality=None, series_desc=None, slice_thickness=None,
                           pixel_spacing=None, rows=None, cols=None, study_date=None, error=None)
                try:
                    ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
                    row.update(
                        modality=getattr(ds, "Modality", None),
                        series_desc=str(getattr(ds, "SeriesDescription", "")),
                        slice_thickness=getattr(ds, "SliceThickness", None),
                        pixel_spacing=str(list(getattr(ds, "PixelSpacing", []) or [])),
                        rows=getattr(ds, "Rows", None), cols=getattr(ds, "Columns", None),
                        study_date=str(getattr(ds, "StudyDate", "")),
                    )
                except Exception as e:  # noqa: BLE001  (report, never crash)
                    row["error"] = f"{type(e).__name__}: {e}"
                rows.append(row)
        if i % 25 == 0:
            print(f"  scanned {i}/{len(patients)} patients", file=sys.stderr, flush=True)
    return pd.DataFrame(rows)


def read_table(path: Path) -> pd.DataFrame:
    try:
        return pd.read_excel(path)
    except Exception:  # some '.xls' files are really csv/tsv
        return pd.read_csv(path, sep=None, engine="python")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="runs/inventory")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L: list[str] = []

    def p(*s):
        line = " ".join(str(x) for x in s)
        print(line)
        L.append(line)

    # ---------------------------------------------------------------- images
    inv = inventory(Path(a.root))
    inv.to_csv(out / "series_inventory.csv", index=False)
    p("=" * 70, "\nIMAGES\n", "=" * 70)
    p("patients (folders):", inv.patient.nunique(), "| studies:", inv.groupby("patient").study_folder.nunique().sum(),
      "| series:", len(inv))
    p("series per modality:", dict(Counter(inv.modality.fillna("UNREADABLE"))))
    p("series that could not be read:", int(inv.error.notna().sum()))
    for mod in ["CT", "PT", "SEG", "RTSTRUCT", "SR"]:
        sub = inv[inv.modality == mod]
        p(f"patients with at least one {mod} series:", sub.patient.nunique())
    ct = inv[inv.modality == "CT"]
    p("\nCT series: number of slices (n_files) -> describe\n", ct.n_files.describe().round(1).to_string())
    p("\nCT slice thickness (mm), most common:", dict(Counter(ct.slice_thickness.astype(str)).most_common(6)))
    p("\nCT series descriptions, most common:", dict(Counter(ct.series_desc).most_common(10)))
    pt = inv[inv.modality == "PT"]
    p("\nPT series descriptions, most common:", dict(Counter(pt.series_desc).most_common(10)))
    studies_per_pat = inv.groupby("patient").study_folder.nunique()
    p("\nstudies per patient:", dict(Counter(studies_per_pat)))
    p("CT series with <= 3 files (probably localizers):", int((ct.n_files <= 3).sum()))
    p("\nexample rows:\n", inv.head(8).to_string())

    # ---------------------------------------------------------------- labels
    p("\n", "=" * 70, "\nCLINICAL TABLE\n", "=" * 70)
    df = read_table(Path(a.labels))
    p("shape:", df.shape)
    p("columns:", list(df.columns))
    miss = (df.isna().mean() * 100).round(1).sort_values(ascending=False)
    p("\nmissing % per column:\n", miss.to_string())
    p("\nfirst 3 rows:\n", df.head(3).T.to_string())
    surv_cols = [c for c in df.columns if re.search(r"surviv|death|dead|alive|follow|recur|date", str(c), re.I)]
    p("\ncolumns that look like survival/date information:", surv_cols)
    for c in surv_cols:
        if df[c].nunique() <= 12:
            p(f"  value counts for '{c}':", dict(df[c].value_counts(dropna=False)))
    id_col = next((c for c in df.columns if re.search(r"case|patient|subject|^id$", str(c), re.I)), df.columns[0])
    p("\nguessed id column:", id_col, "| example ids:", df[id_col].astype(str).head(5).tolist())
    img_ids, lab_ids = set(inv.patient.astype(str)), set(df[id_col].astype(str))
    p("patients with images:", len(img_ids), "| rows in table:", len(lab_ids),
      "| in both:", len(img_ids & lab_ids))
    p("in images but not in table (first 10):", sorted(img_ids - lab_ids)[:10])
    p("in table but not in images (first 10):", sorted(lab_ids - img_ids)[:10])

    (out / "report.txt").write_text("\n".join(L), encoding="utf-8")
    print(f"\nSaved: {out/'report.txt'} and {out/'series_inventory.csv'}")


if __name__ == "__main__":
    main()