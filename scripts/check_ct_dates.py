"""Why does the chosen CT study differ from the table's CT Date? (READ-ONLY, uses folder names only)

  python scripts/check_ct_dates.py --root "C:\\TCIA\\nsclc_radiogenomics" --labels "$labels" --sel runs/inventory_new/selected_series.csv
"""
import argparse
import re
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--sel", required=True)
    a = ap.parse_args()
    try:
        lab = pd.read_excel(a.labels)
    except Exception:
        lab = pd.read_csv(a.labels, sep=None, engine="python")
    lab.columns = [str(c).strip() for c in lab.columns]
    lab["pid"] = lab["Case ID"].astype(str).str.strip()
    tdate = dict(zip(lab.pid, pd.to_datetime(lab["CT Date"], format="%m/%d/%Y", errors="coerce")))
    sel = pd.read_csv(a.sel, parse_dates=["ct_date"]).set_index("patient_id")

    rows = []
    for pat in sorted(p for p in Path(a.root).iterdir() if p.is_dir()):
        studies = {}
        for s in pat.iterdir():
            m = re.match(r"(\d{4}-\d{2}-\d{2})-(.*)-\d+$", s.name)
            if s.is_dir() and m:
                studies[pd.Timestamp(m.group(1))] = m.group(2)
        t = tdate.get(pat.name, pd.NaT)
        chosen = sel.ct_date.get(pat.name, pd.NaT)
        rows.append(dict(pid=pat.name, n_studies=len(studies), table=t, chosen=chosen,
                         table_date_is_a_study=t in studies,
                         chosen_eq_table=(pd.notna(chosen) and chosen == t),
                         diff_days=(chosen - t).days if pd.notna(chosen) and pd.notna(t) else None,
                         study_names=" | ".join(f"{d.date()} {n}" for d, n in sorted(studies.items()))))
    d = pd.DataFrame(rows)
    mism = d[(d.chosen.notna()) & (~d.chosen_eq_table)]
    print(f"patients: {len(d)} | chosen CT date == table CT Date: {int(d.chosen_eq_table.sum())} | different: {len(mism)}")
    print(f"  ...of the different ones, table CT Date matches NO study folder at all: {int((~mism.table_date_is_a_study).sum())}")
    print(f"  ...table date IS a study, but that study had no usable CT series: {int(mism.table_date_is_a_study.sum())}")
    print("\ndays between chosen CT and table CT Date (different ones):")
    print(pd.cut(mism.diff_days.abs(), [-1, 7, 30, 100, 365, 1e6], labels=["<=7", "8-30", "31-100", "101-365", ">365"]).value_counts().sort_index().to_string())
    print("\nexamples:")
    print(mism[["pid", "table", "chosen", "diff_days", "study_names"]].head(8).to_string(index=False))
    d.to_csv(Path(a.sel).with_name("ct_date_check.csv"), index=False)


if __name__ == "__main__":
    main()