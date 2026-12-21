"""Visual overview of the CT modality (READ-ONLY: nothing is changed, no model is run).

  python scripts/ct_overview.py                        # stats for all CTs + 6 random example patients
  python scripts/ct_overview.py --n 8 --seed 1         # other random examples
  python scripts/ct_overview.py --ids R01-005 AMC-004  # specific patients

Input : runs/inventory_new/selected_series.csv (columns patient_id, ct_dir, ct_slices, ct_desc ...; the same file
        extract_ct_merlin.py uses), data/radiogenomics/clinical.csv (survival, for the colour of the example titles)
Output: runs/eda/ct_overview_stats.png   cohort-level: slices, slice thickness, pixel spacing, scanner, by site
        runs/eda/ct_examples.png         axial + coronal image per example patient (lung window -1000..400 HU)
        runs/eda/ct_overview.md          the numbers behind the first figure

Stats come from the DICOM header of ONE slice per patient (fast).  Example images read the full series (a few seconds each).
The white frame on the images is the part the Merlin encoder keeps: 224 x 224 voxels at 1.5 mm in-plane (= 336 mm
square) and 160 slices at 3 mm (= 480 mm); the rest is cropped, anything smaller is zero-padded.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as mp  # noqa: E402
import pydicom  # noqa: E402

D = Path("data/radiogenomics")
OUT = Path("runs/eda")
OUT.mkdir(parents=True, exist_ok=True)
MERLIN_FOV_XY_MM, MERLIN_FOV_Z_MM = 224 * 1.5, 160 * 3.0


def site_of(pid: str) -> str:
    return str(pid).replace("_", "-").split("-")[0]


def header_row(ct_dir: str) -> dict:
    files = sorted(f for f in Path(ct_dir).iterdir() if f.is_file())
    r = dict(n_files=len(files), thickness=np.nan, px=np.nan, maker="?", model="?", kernel="?", kvp=np.nan)
    if not files:
        return r
    try:
        ds = pydicom.dcmread(str(files[len(files) // 2]), stop_before_pixels=True, force=True)
    except Exception:  # noqa: BLE001
        return r
    g = lambda k, d=np.nan: getattr(ds, k, d)  # noqa: E731
    ps = g("PixelSpacing", None)
    r.update(thickness=float(g("SliceThickness")) if g("SliceThickness") not in ("", None) else np.nan,
             px=float(ps[0]) if ps is not None else np.nan, maker=str(g("Manufacturer", "?")).strip() or "?",
             model=str(g("ManufacturerModelName", "?")).strip(), kernel=str(g("ConvolutionKernel", "?")).strip(),
             kvp=float(g("KVP")) if g("KVP") not in ("", None) else np.nan)
    return r


def read_volume(ct_dir: str):
    import SimpleITK as sitk

    ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(ct_dir)
    by = {i: sitk.ImageSeriesReader.GetGDCMSeriesFileNames(ct_dir, i) for i in ids}
    best = max(by, key=lambda i: len(by[i]))
    rd = sitk.ImageSeriesReader()
    rd.SetFileNames(by[best])
    img = rd.Execute()
    return sitk.GetArrayFromImage(img).astype(np.float32), img.GetSpacing()[::-1]  # (z,y,x) HU, spacing (z,y,x)


def lung_window(a):
    return np.clip((a + 1000) / 1400.0, 0, 1)


def stats_figure(df: pd.DataFrame, n_total: int):
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    ax = ax.ravel()
    ax[0].hist(df.n_files, bins=30, color="#4C78A8")
    ax[0].set_title("Slices per chosen CT series")
    ax[0].set_xlabel("slices")
    ax[1].hist(df.thickness.dropna(), bins=20, color="#F58518")
    ax[1].set_title("Slice thickness (mm)")
    ax[1].set_xlabel("mm  (Merlin resamples to 3 mm)")
    ax[2].hist(df.px.dropna(), bins=20, color="#54A24B")
    ax[2].set_title("In-plane pixel size (mm)")
    ax[2].set_xlabel("mm  (Merlin resamples to 1.5 mm)")
    mk = df.groupby(["site", "maker"]).size().unstack(fill_value=0)
    mk.plot.bar(ax=ax[3], stacked=True, rot=0)
    ax[3].set_title("Scanner manufacturer by site")
    ax[3].set_ylabel("patients")
    ax[3].legend(fontsize=7)
    kt = df.kernel.value_counts().head(8)
    ax[4].barh(kt.index[::-1], kt.values[::-1], color="#B279A2")
    ax[4].set_title("Reconstruction kernel (top 8)")
    ax[4].set_xlabel("patients")
    for s, c in zip(sorted(df.site.unique()), ["#4C78A8", "#E45756", "#54A24B", "#F58518"]):
        ax[5].scatter(df[df.site == s].thickness, df[df.site == s].n_files, s=14, alpha=0.7, label=s, color=c)
    ax[5].set_title("Slice thickness vs number of slices, by site")
    ax[5].set_xlabel("thickness (mm)")
    ax[5].set_ylabel("slices")
    ax[5].legend()
    fig.suptitle(f"CT overview: {len(df)} patients with a chosen series (of {n_total} in the clinical table)",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "ct_overview_stats.png", dpi=150)
    plt.close(fig)


def examples_figure(sel: pd.DataFrame, clin: pd.DataFrame):
    n = len(sel)
    fig, ax = plt.subplots(2, n, figsize=(3.3 * n, 7.2), squeeze=False)
    surv = clin.set_index("patient_id")
    for j, r in enumerate(sel.itertuples()):
        try:
            vol, sp = read_volume(r.ct_dir)
        except Exception as e:  # noqa: BLE001
            for i in (0, 1):
                ax[i, j].text(0.5, 0.5, f"{r.patient_id}\nread failed\n{type(e).__name__}", ha="center", va="center")
                ax[i, j].axis("off")
            continue
        z, y, x = vol.shape
        # middle slice of the volume; the coronal slice goes through the middle row
        axial, coronal = vol[z // 2], vol[:, y // 2, :]
        for i, (img, h, w, dh, dw, name) in enumerate((
                (axial, y, x, sp[1], sp[2], "axial"), (coronal, z, x, sp[0], sp[2], "coronal"))):
            a = ax[i, j]
            a.imshow(lung_window(img), cmap="gray", aspect=dh / dw, origin="upper" if i == 0 else "lower")
            a.set_xticks([])
            a.set_yticks([])
            fw, fh = MERLIN_FOV_XY_MM / dw, (MERLIN_FOV_XY_MM if i == 0 else MERLIN_FOV_Z_MM) / dh
            a.add_patch(mp.Rectangle((w / 2 - fw / 2, h / 2 - fh / 2), fw, fh, fill=False, ec="white", lw=1,
                                     ls="--"))
        row = surv.loc[r.patient_id] if r.patient_id in surv.index else None
        tag = ""
        if row is not None and pd.notna(row.get("os_time")):
            tag = f"\n{'died' if int(row.os_event) else 'alive/cens.'} at {row.os_time/365.25:.1f} y"
        ax[0, j].set_title(f"{r.patient_id}\n{z} sl, {sp[0]:.1f} mm, px {sp[1]:.2f}{tag}", fontsize=9)
    ax[0, 0].set_ylabel("axial")
    ax[1, 0].set_ylabel("coronal")
    fig.suptitle("Example CTs (lung window).  Dashed frame = field of view kept by the Merlin encoder", y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "ct_examples.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selected", default="runs/inventory_new/selected_series.csv")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ids", nargs="*", default=None)
    a = ap.parse_args()

    sel = pd.read_csv(a.selected)
    clin = pd.read_csv(D / "clinical.csv")
    clin["patient_id"] = clin["patient_id"].astype(str)
    n_total = len(clin)
    sel = sel[sel.ct_dir.notna()].reset_index(drop=True)
    print(f"{len(sel)} patients with a chosen CT; reading one header each ...", flush=True)
    hd = pd.DataFrame([header_row(d) for d in sel.ct_dir])
    df = pd.concat([sel[["patient_id"]], hd], axis=1)
    df["site"] = df.patient_id.map(site_of)
    stats_figure(df, n_total)

    L = [f"# CT overview: {len(df)} patients with a chosen series (clinical table: {n_total})",
         f"- slices: median {df.n_files.median():.0f} (min {df.n_files.min()}, max {df.n_files.max()})",
         f"- slice thickness mm: median {df.thickness.median():.2f} (min {df.thickness.min():.2f}, max {df.thickness.max():.2f})",
         f"- pixel size mm: median {df.px.median():.2f} (min {df.px.min():.2f}, max {df.px.max():.2f})",
         f"- thicker than 3 mm (Merlin must interpolate): {int((df.thickness > 3.0).sum())} patients", "",
         "## scanner manufacturer by site", df.groupby(["site", "maker"]).size().unstack(fill_value=0).to_string(), "",
         "## scanner model (top 10)", df.model.value_counts().head(10).to_string(), "",
         "## kernel (top 10)", df.kernel.value_counts().head(10).to_string(), "",
         "## slice thickness by site (mm, median)", df.groupby("site").thickness.median().round(2).to_string()]
    (OUT / "ct_overview.md").write_text("\n".join(L))
    print("\n".join(L))

    if a.ids:
        ex = sel[sel.patient_id.isin(a.ids)]
    else:
        ex = sel.sample(min(a.n, len(sel)), random_state=a.seed)
    print(f"\nreading {len(ex)} example volumes ...", flush=True)
    examples_figure(ex, clin)
    print(f"saved {OUT/'ct_overview_stats.png'}, {OUT/'ct_examples.png'}, {OUT/'ct_overview.md'}")


if __name__ == "__main__":
    main()