"""Overview of the PET modality: how many patients, what the 16 SUV features look like, and whether they relate to
outcome.  READ-ONLY: it only reads files that extract_pet_features.py already wrote.  No model is trained.

  python scripts/pet_overview.py
  python scripts/pet_overview.py --poor-days 730 --good-days 1095

Input : data/radiogenomics/pet_features.csv (raw values), pet_failed.csv, pet_qc/*.png, clinical.csv
Output: runs/eda/pet_overview.png   coverage, failure reasons, SUVmax / lung-SUV histograms, poor-vs-good boxplots,
                                    feature correlation
        runs/eda/pet_examples.png   QC pictures of the lowest / median / highest SUVmax patient
        runs/eda/pet_overview.md    table: feature | n | median | range | poor-vs-good p (Mann-Whitney)

poor = died within --poor-days, good = followed >= --good-days (others excluded), same rule as embedding_umap.py.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

D = Path("data/radiogenomics")
OUT = Path("runs/eda")
OUT.mkdir(parents=True, exist_ok=True)
FEATURES = ["suv_max", "suv_peak", "suv_p99", "suv_mean_lesion41", "suv_std_lesion41", "suv_cv_lesion41",
            "mtv_2_5_ml", "tlg_2_5", "mtv_41_ml", "tlg_41", "n_hot_2_5", "frac_primary_2_5",
            "lung_suv_median", "lung_suv_p95", "tbr", "max_z_rel"]
KEY = ["suv_max", "suv_peak", "mtv_41_ml", "tlg_41", "tbr", "lung_suv_median"]
SUV_OK = (0.1, 1.2)  # the extraction script's guard for lung_suv_median


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poor-days", type=float, default=730)
    ap.add_argument("--good-days", type=float, default=1095)
    a = ap.parse_args()

    clin = pd.read_csv(D / "clinical.csv")
    clin["patient_id"] = clin["patient_id"].astype(str)
    pf = pd.read_csv(D / "pet_features.csv").rename(columns=lambda c: "patient_id" if c == "patient_id" else c)
    pf["patient_id"] = pf["patient_id"].astype(str)
    fail = pd.read_csv(D / "pet_failed.csv") if (D / "pet_failed.csv").exists() else pd.DataFrame(columns=["patient_id", "error"])
    fail = fail.drop_duplicates("patient_id", keep="last")
    fail = fail[~fail.patient_id.isin(pf.patient_id)]

    n = len(clin)
    n_ok, n_fail = clin.patient_id.isin(pf.patient_id).sum(), clin.patient_id.isin(fail.patient_id).sum()
    n_none = n - n_ok - n_fail
    d = clin.merge(pf, on="patient_id", how="inner")
    grp = np.full(len(d), -1)
    t, e = d.os_time.to_numpy(float), d.os_event.to_numpy(int)
    grp[(e == 1) & (t <= a.poor_days)] = 1
    grp[(t >= a.good_days) & ~((e == 1) & (t <= a.poor_days))] = 0
    d["grp"] = grp

    # ------------------------------------------------------------ figure 1
    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(2, 4)
    ax = fig.add_subplot(gs[0, 0])
    ax.bar(["PET features\nOK", "extraction\nfailed", "no PET\nselected"], [n_ok, n_fail, n_none],
           color=["#54A24B", "#E45756", "#BBBBBB"])
    for i, v in enumerate([n_ok, n_fail, n_none]):
        ax.text(i, v + 1, str(v), ha="center")
    ax.set_title(f"PET coverage (of {n} patients)")

    ax = fig.add_subplot(gs[0, 1])
    if len(fail):
        why = fail.error.astype(str).str.replace(r"[A-Za-z]+Error: ", "", regex=True).str[:38].value_counts().head(6)
        ax.barh(why.index[::-1], why.values[::-1], color="#E45756")
        ax.tick_params(axis="y", labelsize=7)
    else:
        ax.text(0.5, 0.5, "no failures", ha="center")
    ax.set_title("Why extraction failed")

    ax = fig.add_subplot(gs[0, 2])
    ax.hist(pf.suv_max, bins=30, color="#4C78A8")
    ax.axvline(2.5, color="k", ls="--", lw=1)
    ax.text(2.6, ax.get_ylim()[1] * 0.9, "SUV 2.5\n(usual 'hot' cut-off)", fontsize=8)
    ax.set_title("SUVmax per patient")
    ax.set_xlabel("SUVmax")

    ax = fig.add_subplot(gs[0, 3])
    ax.hist(pf.lung_suv_median, bins=30, color="#F58518")
    ax.axvspan(*SUV_OK, color="green", alpha=0.12)
    ax.set_title("QC: median SUV of normal lung\n(green = plausible 0.1-1.2)")
    ax.set_xlabel("lung_suv_median")

    for k, f in enumerate(KEY[:3]):
        ax = fig.add_subplot(gs[1, k]) if k < 3 else None
        vals = [d.loc[d.grp == g, f].dropna().to_numpy() for g in (0, 1)]
        ok = all(len(v) >= 5 for v in vals)
        pv = mannwhitneyu(*vals).pvalue if ok else np.nan
        bp = ax.boxplot(vals, tick_labels=[f"good\n(n={len(vals[0])})", f"poor\n(n={len(vals[1])})"], patch_artist=True)
        for p, c in zip(bp["boxes"], ["#8fd18f", "#f08a8a"]):
            p.set_facecolor(c)
        ax.set_title(f"{f}   p={pv:.3f}" if ok else f"{f}  (too few)")
        if f in ("mtv_41_ml", "tlg_41", "mtv_2_5_ml", "tlg_2_5"):
            ax.set_yscale("log")
    ax = fig.add_subplot(gs[1, 3])
    cm = pf[FEATURES].corr(method="spearman")
    im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=90, fontsize=6)
    ax.set_yticks(range(len(FEATURES)), FEATURES, fontsize=6)
    ax.set_title("Feature correlation (Spearman)")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.suptitle("PET modality overview (16 hand-made SUV features)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "pet_overview.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------ figure 2: QC pictures
    qc = D / "pet_qc"
    srt = pf.sort_values("suv_max").reset_index(drop=True)
    picks = [("lowest SUVmax", srt.iloc[0]), ("median SUVmax", srt.iloc[len(srt) // 2]), ("highest SUVmax", srt.iloc[-1])]
    fig, axs = plt.subplots(1, 3, figsize=(17, 6))
    for ax, (lab, r) in zip(axs, picks):
        f = qc / f"{r.patient_id}.png"
        if f.exists():
            ax.imshow(plt.imread(f))
        else:
            ax.text(0.5, 0.5, "no QC picture", ha="center")
        ax.axis("off")
        ax.set_title(f"{lab}: {r.patient_id}  (SUVmax {r.suv_max:.1f})")
    fig.suptitle("PET QC pictures.  cyan = lung region, red = hottest connected region used for the features", y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "pet_examples.png", dpi=130)
    plt.close(fig)

    # ------------------------------------------------------------ table
    rows = ["| Feature | n | median | min - max | poor vs good p |", "|---|---|---|---|---|"]
    for f in FEATURES:
        v = pf[f].astype(float)
        g = [d.loc[d.grp == k, f].dropna().to_numpy() for k in (0, 1)]
        pv = f"{mannwhitneyu(*g).pvalue:.3f}" if all(len(x) >= 5 for x in g) else "n/a"
        rows.append(f"| {f} | {int(v.notna().sum())} | {v.median():.2f} | {v.min():.2f} - {v.max():.2f} | {pv} |")
    bad = int((~pf.lung_suv_median.between(*SUV_OK)).sum())
    txt = [f"# PET overview: {n_ok} of {n} patients have features ({n_fail} failed, {n_none} without a selected PET)",
           f"- groups for the p-values: poor = died <= {a.poor_days:.0f} d, good = follow-up >= {a.good_days:.0f} d",
           f"- patients whose lung_suv_median is outside {SUV_OK} (check their QC picture): {bad}",
           "- p-values are unadjusted for 16 features: with ~60 deaths expect 0-1 'significant' ones by chance alone", ""] + rows
    (OUT / "pet_overview.md").write_text("\n".join(txt))
    print("\n".join(txt))
    print(f"\nsaved {OUT/'pet_overview.png'}, {OUT/'pet_examples.png'}, {OUT/'pet_overview.md'}")


if __name__ == "__main__":
    main()