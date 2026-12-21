"""Why is one patient's PET/lung-mask result wrong?  Prints geometry, SUV statistics inside/outside the body and the
mask, and saves 3 pictures.  Usage:   python scripts/pet_debug.py AMC-004   [--loose-ct]
Send the printed text and data/radiogenomics/pet_debug_<id>.png back.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("pet", Path(__file__).parent / "extract_pet_features.py")
pet = importlib.util.module_from_spec(spec)
sys.modules["pet"] = pet
spec.loader.exec_module(pet)

ap = argparse.ArgumentParser()
ap.add_argument("pid")
ap.add_argument("--selected", default="runs/inventory_new/selected_series.csv")
ap.add_argument("--out", default="data/radiogenomics")
ap.add_argument("--loose-ct", action="store_true")
a = ap.parse_args()
import SimpleITK as sitk  # noqa: E402

r = pd.read_csv(a.selected).set_index("patient_id").loc[a.pid]
dss, raw = pet._read_series(Path(r.pet_dir))
suv, info = pet.suv_volume(dss, raw)
pimg = pet._to_sitk(dss, suv.astype(np.float32))
print("PET dir :", r.pet_dir, "|", r.pet_desc, "| slices", len(dss))
print("PET     : size", pimg.GetSize(), "spacing", tuple(round(x, 2) for x in pimg.GetSpacing()), "origin", tuple(round(x, 1) for x in pimg.GetOrigin()))
print("          direction", tuple(round(x, 2) for x in pimg.GetDirection()))
print("          info", info, "| FoR", str(getattr(dss[0], 'FrameOfReferenceUID', ''))[-12:])
zp = [float(d.ImagePositionPatient[2]) for d in dss]
print(f"          z range {min(zp):.0f}..{max(zp):.0f} mm | SUV raw: p50 {np.median(suv):.2f} p99 {np.percentile(suv, 99):.2f} max {suv.max():.1f}")
zr = (min(zp), max(zp))
ctd, how = pet.find_ct(Path(r.pet_dir), str(getattr(dss[0], "FrameOfReferenceUID", "")), r.ct_dir, zr if a.loose_ct else None)
cdss, craw = pet._read_series(ctd)
cimg = pet._to_sitk(cdss, craw)
print("CT dir  :", ctd, f"({how}) | slices", len(cdss))
print("CT      : size", cimg.GetSize(), "spacing", tuple(round(x, 2) for x in cimg.GetSpacing()), "origin", tuple(round(x, 1) for x in cimg.GetOrigin()))
print("          direction", tuple(round(x, 2) for x in cimg.GetDirection()))
cz = [float(d.ImagePositionPatient[2]) for d in cdss]
print(f"          z range {min(cz):.0f}..{max(cz):.0f} mm | HU p1 {np.percentile(craw, 1):.0f} p50 {np.median(craw):.0f} p99 {np.percentile(craw, 99):.0f}")
ct = sitk.GetArrayFromImage(sitk.Resample(cimg, pimg, sitk.Transform(), sitk.sitkLinear, -1000.0))
sp = pimg.GetSpacing()[::-1]
mask = pet.lung_region(ct, sp, body=pet.pet_body(suv))
body = ct > -300
print(f"\nPET grid: {suv.shape} | body (CT>-300 on PET grid): {body.sum()*np.prod(sp)/1000:.0f} ml | mask: {mask.sum()*np.prod(sp)/1000:.0f} ml")
print(f"SUV inside body: p50 {np.median(suv[body]):.2f} p95 {np.percentile(suv[body], 95):.2f}  (expect ~1 / ~2-3)")
print(f"SUV inside mask: p50 {np.median(suv[mask]):.3f} p95 {np.percentile(suv[mask], 95):.2f}  (expect ~0.3-0.6)")
print(f"mask voxels with SUV < 0.05: {(suv[mask] < 0.05).mean()*100:.0f} %  | with CT resampled == -1000 exactly (outside CT): {(ct[mask] <= -999.5).mean()*100:.0f} %")
zi = np.where(mask.any((1, 2)))[0]
print(f"mask z slices {zi.min()}..{zi.max()} of {suv.shape[0]}; per-slice mask area percentiles (cm2): "
      f"{np.percentile(mask.sum((1, 2))[zi]*sp[1]*sp[2]/100, [10, 50, 90]).round(0)}")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

k = int(np.median(zi))
fig, ax = plt.subplots(1, 4, figsize=(16, 4.5))
ax[0].imshow(suv[k], cmap="gray_r", vmin=0, vmax=4); ax[0].set_title(f"PET SUV axial z={k}")
ax[1].imshow(ct[k], cmap="gray", vmin=-1000, vmax=300); ax[1].set_title("CT on PET grid")
ax[2].imshow(suv[k], cmap="gray_r", vmin=0, vmax=4); ax[2].contour(mask[k], levels=[0.5], colors="c"); ax[2].set_title("mask on PET")
ax[3].imshow(np.flipud(suv.max(1)), cmap="gray_r", vmin=0, vmax=8, aspect=sp[0] / sp[2]); ax[3].contour(np.flipud(mask.max(1)), levels=[0.5], colors="c"); ax[3].set_title("coronal MIP + mask")
for x in ax:
    x.axis("off")
out = Path(a.out) / f"pet_debug_{a.pid}.png"
fig.savefig(out, dpi=80, bbox_inches="tight")
print("\nsaved", out)