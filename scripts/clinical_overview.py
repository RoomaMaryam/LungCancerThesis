"""One-page overview of the CLINICAL modality: what each variable is, what values it has, how much is missing.
No model is trained.

  python scripts/clinical_overview.py
Output: runs/eda/clinical_overview.png (bar chart of missingness + patient x variable missing map)
        runs/eda/clinical_overview.md  (table: variable | group | type | % missing | values)

"Missing" = empty cell/NaN, or a text placeholder such as 'Not collected', 'Unknown', 'N/A'.
Placeholders found are printed so you can check that nothing is mis-counted.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

D = Path("data/radiogenomics")
OUT = Path("runs/eda")
OUT.mkdir(parents=True, exist_ok=True)

GROUPS = {
    "Patient": ["age", "weight_lbs", "pack_years", "sex", "ethnicity", "smoking"],
    "Tumour": ["histology", "grade", "pct_gg", "lvi", "pleural_inv"],
    "Stage (TNM)": ["t_stage", "n_stage", "m_stage"],
    "Genetics": ["egfr", "kras", "alk"],
    "Location (lobe)": ["loc_rul", "loc_rml", "loc_rll", "loc_lul", "loc_lll", "loc_lingula"],
}
COLORS = {"Patient": "#4C78A8", "Tumour": "#F58518", "Stage (TNM)": "#54A24B", "Genetics": "#B279A2",
          "Location (lobe)": "#9D755D", "Other": "#888888"}
PLACEHOLDERS = {"", "nan", "none", "na", "n/a", "unknown", "not collected", "not recorded", "not assessed",
                "not available", "missing", "unk", "-"}
NUMERIC = {"age", "weight_lbs", "pack_years"}


def main():
    df = pd.read_csv(D / "clinical.csv")
    skip = {"patient_id", "os_time", "os_event"}
    cols = [c for g in GROUPS.values() for c in g if c in df.columns]
    cols += [c for c in df.columns if c not in cols and c not in skip]
    grp = {c: g for g, cs in GROUPS.items() for c in cs}

    found: dict[str, int] = {}
    miss = pd.DataFrame(False, index=df.index, columns=cols)
    for c in cols:
        s = df[c]
        m = s.isna()
        if c not in NUMERIC:
            txt = s.astype(str).str.strip().str.lower()
            ph = txt.isin(PLACEHOLDERS) & ~s.isna()
            for k, v in txt[ph].value_counts().items():
                found[f"{c}='{k}'"] = int(v)
            m |= ph
        miss[c] = m
    pct = miss.mean() * 100
    order = pct.sort_values(ascending=False).index.tolist()

    # ---------------------------------------------------------------- figure
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 0.28 * len(cols) + 3), gridspec_kw={"width_ratios": [1, 1.25]})
    y = np.arange(len(order))
    a1.barh(y, pct[order], color=[COLORS[grp.get(c, "Other")] for c in order])
    a1.set_yticks(y, order)
    a1.invert_yaxis()
    a1.set_xlabel("% of patients with the value missing")
    a1.set_xlim(0, max(100, pct.max() + 5))
    for i, c in enumerate(order):
        a1.text(pct[c] + 1, i, f"{pct[c]:.0f}%  (n={int(miss[c].sum())})", va="center", fontsize=8)
    a1.set_title(f"Clinical variables: how much is missing (n={len(df)} patients)", fontweight="bold")
    a1.legend(handles=[Patch(color=COLORS[g], label=g) for g in COLORS if g in set(grp.values()) | {"Other"}
                       and (g != "Other" or any(c not in grp for c in cols))], loc="lower right", fontsize=8)

    srt = miss[order].astype(int)
    srt = srt.loc[srt.sum(axis=1).sort_values().index]  # patients with fewest gaps on top
    a2.imshow(srt.T.to_numpy(), aspect="auto", cmap="Greys", interpolation="nearest")
    a2.set_yticks(np.arange(len(order)), order, fontsize=8)
    a2.set_xlabel(f"patients ({len(df)}), sorted by number of gaps")
    a2.set_xticks([])
    a2.set_title("Missing map (black = missing, white = present)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "clinical_overview.png", dpi=170)

    # ---------------------------------------------------------------- table
    rows = ["| Variable | Group | Type | % missing | Values (present only) |", "|---|---|---|---|---|"]
    for c in cols:
        ok = df.loc[~miss[c], c]
        if c in NUMERIC:
            v = pd.to_numeric(ok, errors="coerce")
            desc = f"median {v.median():.1f} (range {v.min():.1f}-{v.max():.1f})"
            typ = "numeric"
        else:
            vc = ok.astype(str).value_counts()
            desc = ", ".join(f"{k} ({n})" for k, n in vc.head(6).items()) + (" ..." if len(vc) > 6 else "")
            typ = "categorical"
        rows.append(f"| {c} | {grp.get(c, 'Other')} | {typ} | {pct[c]:.0f}% | {desc} |")
    full = int((~miss.any(axis=1)).sum())
    txt = [f"# Clinical modality overview ({len(df)} patients, {len(cols)} variables)",
           f"- patients with NO missing variable: {full} ({full/len(df)*100:.0f}%)",
           f"- median variables missing per patient: {miss.sum(axis=1).median():.0f} of {len(cols)}",
           f"- text placeholders counted as missing: {found if found else 'none'}", ""] + rows
    (OUT / "clinical_overview.md").write_text("\n".join(txt))
    print("\n".join(txt))
    print(f"\nsaved {OUT/'clinical_overview.png'}")


if __name__ == "__main__":
    main()