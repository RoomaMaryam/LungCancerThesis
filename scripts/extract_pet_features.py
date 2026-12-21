"""PET/CT DICOM -> 16 hand-made SUV features per patient -> data/<dir>/pet.npz  (the 'pet' modality).

  # 1) test on 2 patients (prints every feature, saves QC pictures):
  python scripts/extract_pet_features.py --limit 2
  # 2) everything (resumable: finished patients are skipped; --workers 3 uses 3 CPU processes):
  python scripts/extract_pet_features.py --workers 3
  # 3) rebuild pet.npz from the per-patient files only:
  python scripts/extract_pet_features.py --assemble-only

Needs only: pydicom, SimpleITK, scipy, numpy, pandas (matplotlib optional, for the QC pictures).
Input: runs/inventory_new/selected_series.csv (made by select_seriesPET.py: columns patient_id, pet_dir, ct_dir).

What is computed
  1. PET series -> SUV(body weight) volume, from the DICOM headers (weight, injected dose, half-life,
     injection time, scan time, decay-correction flag).  Units BQML, GML and Philips CNTS are handled;
     anything else -> the patient is reported as FAILED (= PET missing), never guessed.
  2. A LUNG REGION from the CT of the SAME PET/CT study (same FrameOfReferenceUID, so no registration is
     needed): air < -320 HU, outside air removed, two largest components, closed (12 mm) and hole-filled so
     that nodules and vessels inside the lung are included.  The CT is first resampled to the PET grid.
  3. Features inside that region.  No tumour mask exists for most patients, so 'lesion' means the
     connected hot region around the hottest voxel (>= 41 % of SUVmax and >= 1.0).

LIMITS (write them in the thesis): a tumour that touches the mediastinum / chest wall can be cut off by the
lung region, and physiological or inflammatory uptake inside the lung counts as 'hot'.  The QC pictures
(data/<dir>/pet_qc/*.png) and the column lung_suv_median (normal lung is about 0.2-0.7) let you check both.
Validate the proxy against the DICOM-SEG tumour masks of the ~75 patients that have one before trusting it.

Features (pet_features.csv has the RAW values; pet.npz has log1p of the skewed ones, z-scoring is done later
by the training code):
  suv_max suv_peak suv_p99 suv_mean_lesion41 suv_std_lesion41 suv_cv_lesion41 mtv_2_5_ml tlg_2_5 mtv_41_ml tlg_41
  n_hot_2_5 frac_primary_2_5 lung_suv_median lung_suv_p95 tbr max_z_rel
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

FEATURES = ["suv_max", "suv_peak", "suv_p99", "suv_mean_lesion41", "suv_std_lesion41", "suv_cv_lesion41",
            "mtv_2_5_ml", "tlg_2_5", "mtv_41_ml", "tlg_41", "n_hot_2_5", "frac_primary_2_5",
            "lung_suv_median", "lung_suv_p95", "tbr", "max_z_rel"]
LOG_COLS = ["suv_max", "suv_peak", "suv_p99", "mtv_2_5_ml", "tlg_2_5", "mtv_41_ml", "tlg_41", "n_hot_2_5"]
BAD_CT = re.compile(r"scout|topogram|localiz|scanogram|\bsag|\bcor|coronal|sagittal|mip|dose|report|screen|patient\s*protocol", re.I)


# ------------------------------------------------------------------ DICOM -> sitk volume
def _read_series(folder: Path):
    """All slices of the (largest) series in `folder` -> (list of datasets sorted along the normal, image array [z,y,x] raw*slope+intercept)."""
    import pydicom

    by_uid: dict[str, list] = {}
    for f in sorted(p for p in folder.iterdir() if p.is_file()):
        try:
            ds = pydicom.dcmread(str(f), force=True)
            if hasattr(ds, "PixelData") and hasattr(ds, "ImagePositionPatient"):
                by_uid.setdefault(str(ds.SeriesInstanceUID), []).append(ds)
        except Exception:  # noqa: BLE001  non-DICOM file
            continue
    if not by_uid:
        raise RuntimeError(f"no readable DICOM image slices in {folder}")
    dss = max(by_uid.values(), key=len)
    iop = np.array(dss[0].ImageOrientationPatient, float)
    normal = np.cross(iop[:3], iop[3:])
    dss.sort(key=lambda d: float(np.dot(np.array(d.ImagePositionPatient, float), normal)))
    vol = np.stack([d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1) or 1)
                    + float(getattr(d, "RescaleIntercept", 0) or 0) for d in dss])
    return dss, vol


def _to_sitk(dss, vol):
    import SimpleITK as sitk

    iop = np.array(dss[0].ImageOrientationPatient, float)
    normal = np.cross(iop[:3], iop[3:])
    pos = np.array([np.dot(np.array(d.ImagePositionPatient, float), normal) for d in dss])
    dz = float(np.median(np.diff(pos))) if len(pos) > 1 else float(getattr(dss[0], "SliceThickness", 1.0))
    ps = [float(x) for x in dss[0].PixelSpacing]            # [row spacing (y), column spacing (x)]
    img = sitk.GetImageFromArray(vol)                          # size (x, y, z)
    img.SetSpacing((ps[1], ps[0], dz))
    img.SetOrigin(tuple(float(x) for x in dss[0].ImagePositionPatient))
    img.SetDirection(tuple(np.concatenate([iop[:3], iop[3:], normal]).tolist()))
    return img


def _dt(date, time_) -> datetime:
    t = str(time_).split("+")[0]
    hms = t.split(".")[0].ljust(6, "0")[:6]
    frac = float("0." + t.split(".")[1]) if "." in t else 0.0
    return datetime.strptime(str(date)[:8] + hms, "%Y%m%d%H%M%S") + timedelta(seconds=frac)


def suv_volume(dss, vol):
    """Return (SUVbw volume [z,y,x], info dict). Raises RuntimeError when SUV cannot be computed reliably."""
    d0 = dss[0]
    units = str(getattr(d0, "Units", "")).upper()
    info = {"units": units, "manufacturer": str(getattr(d0, "Manufacturer", ""))}
    if units == "GML":                       # already SUVbw
        return vol, info
    if units == "CNTS":                      # Philips: private SUV scale factor
        tag = d0.get((0x7053, 0x1000))
        if tag is None:
            raise RuntimeError("Units=CNTS but no Philips SUV scale factor (7053,1000)")
        return vol * float(tag.value), info
    if units != "BQML":
        raise RuntimeError(f"unsupported PET Units '{units}'")
    w_kg = float(getattr(d0, "PatientWeight", 0) or 0)
    if not 20 <= w_kg <= 300:
        raise RuntimeError(f"PatientWeight missing/implausible ({w_kg})")
    rp = d0.RadiopharmaceuticalInformationSequence[0]
    dose, half = float(rp.RadionuclideTotalDose), float(rp.RadionuclideHalfLife)
    # injection time
    if hasattr(rp, "RadiopharmaceuticalStartDateTime"):
        t_inj = _dt(str(rp.RadiopharmaceuticalStartDateTime)[:8], str(rp.RadiopharmaceuticalStartDateTime)[8:])
    else:
        t_inj = _dt(getattr(d0, "SeriesDate", getattr(d0, "StudyDate", "")), rp.RadiopharmaceuticalStartTime)
    # scan start = earliest acquisition time of the series (else series time)
    acq = []
    for d in dss:
        if hasattr(d, "AcquisitionTime") and hasattr(d, "AcquisitionDate"):
            try:
                acq.append(_dt(d.AcquisitionDate, d.AcquisitionTime))
            except Exception:  # noqa: BLE001
                pass
    t_scan = min(acq) if acq else _dt(getattr(d0, "SeriesDate", d0.StudyDate), d0.SeriesTime)
    dt_s = (t_scan - t_inj).total_seconds()
    if dt_s < 0:                             # injection 'time' on the previous day is impossible; crossing midnight
        dt_s += 86400
    if not 10 * 60 <= dt_s <= 5 * 3600:
        raise RuntimeError(f"implausible uptake time {dt_s/60:.0f} min")
    decay = str(getattr(d0, "DecayCorrection", "START")).upper()
    dose_scan = dose * 0.5 ** (dt_s / half) if decay == "START" else dose
    info.update(uptake_min=round(dt_s / 60, 1), weight_kg=w_kg, dose_mbq=round(dose / 1e6, 1), decay_corr=decay)
    return vol * (w_kg * 1000.0) / dose_scan, info


# ------------------------------------------------------------------ lung region from CT
def pet_body(suv: np.ndarray) -> np.ndarray:
    """Patient silhouette from the PET itself (smoothed SUV > 0.1, largest component, holes filled per slice).
    The CT table (foam shell, 'air' on CT) has NO uptake, so it is outside this mask; lungs (SUV ~0.3-0.6) are inside."""
    b = ndi.gaussian_filter(suv.astype(np.float32), 1.0) > 0.1
    lab, n = ndi.label(b)
    if n == 0:
        raise RuntimeError("PET has no body above SUV 0.1")
    sz = np.bincount(lab.ravel())
    sz[0] = 0
    b = lab == int(sz.argmax())
    for k in range(b.shape[0]):
        b[k] = ndi.binary_fill_holes(b[k])
    return b


def lung_region(ct_hu: np.ndarray, spacing_zyx, close_mm=12.0, dilate_mm=0.0, body=None) -> np.ndarray:
    """ct_hu on the PET grid [z,y,x] -> bool lung region (see module docstring). `body` (bool, same grid) keeps only
    air INSIDE the patient (removes the CT table / cushions)."""
    air = ct_hu < -320
    # Outside air is removed SLICE BY SLICE (2D): in a 3D labelling the trachea would connect the lungs to the
    # outside air whenever the scan includes the head/neck, and the lungs would be thrown away with it.
    # 2D components smaller than ~5 cm2 (trachea, bronchi, sinuses) are dropped too.
    min_vox = max(1, int(round(500.0 / (spacing_zyx[1] * spacing_zyx[2]))))
    inside = np.zeros_like(air)
    for k in range(air.shape[0]):
        lab2, n2 = ndi.label(air[k])
        if n2 == 0:
            continue
        sz2 = np.bincount(lab2.ravel())
        bad = np.unique(np.concatenate([lab2[0], lab2[-1], lab2[:, 0], lab2[:, -1]]))
        sz2[bad] = 0
        sz2[0] = 0
        sz2[sz2 < min_vox] = 0
        inside[k] = (sz2 > 0)[lab2]
    if body is not None:
        inside &= body
    lab, n = ndi.label(inside)
    if n == 0:
        raise RuntimeError("no lung-like air found in CT")
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    order = np.argsort(sizes)[::-1]
    keep = [i for i in order[:2] if sizes[i] > 0.15 * sizes[order[0]]]
    m = np.isin(lab, keep)
    rz, ry, rx = [max(1, int(round(close_mm / s))) for s in spacing_zyx]
    zz, yy, xx = np.ogrid[-rz:rz + 1, -ry:ry + 1, -rx:rx + 1]
    ball = (zz / rz) ** 2 + (yy / ry) ** 2 + (xx / rx) ** 2 <= 1
    m = ndi.binary_closing(np.pad(m, ((rz, rz), (ry, ry), (rx, rx))), ball)[rz:-rz, ry:-ry, rx:-rx]
    for k in range(m.shape[0]):               # nodules / vessels inside the lung
        m[k] = ndi.binary_fill_holes(m[k])
    if dilate_mm > 0:
        r = [max(1, int(round(dilate_mm / s))) for s in spacing_zyx]
        zz, yy, xx = np.ogrid[-r[0]:r[0] + 1, -r[1]:r[1] + 1, -r[2]:r[2] + 1]
        m = ndi.binary_dilation(m, (zz / r[0]) ** 2 + (yy / r[1]) ** 2 + (xx / r[2]) ** 2 <= 1)
    return m


# ------------------------------------------------------------------ features
def features(suv: np.ndarray, mask: np.ndarray, spacing_zyx, z_phys: np.ndarray) -> dict:
    vox_ml = float(np.prod(spacing_zyx)) / 1000.0
    v = suv[mask]
    if v.size < 1000:
        raise RuntimeError(f"lung region too small ({v.size} voxels)")
    lung_med = float(np.median(v))
    sm = np.where(mask, suv, -np.inf)
    imax = np.unravel_index(int(np.argmax(sm)), suv.shape)
    suv_max = float(suv[imax])
    # peak: mean SUV in a ~1 mL sphere (r = 6.2 mm) around the hottest voxel
    r = [max(1, int(round(6.2 / s))) for s in spacing_zyx]
    sl = tuple(slice(max(0, i - ri), min(n, i + ri + 1)) for i, ri, n in zip(imax, r, suv.shape))
    zz, yy, xx = np.ogrid[sl[0].start - imax[0]:sl[0].stop - imax[0], sl[1].start - imax[1]:sl[1].stop - imax[1],
                          sl[2].start - imax[2]:sl[2].stop - imax[2]]
    ball = ((zz * spacing_zyx[0]) ** 2 + (yy * spacing_zyx[1]) ** 2 + (xx * spacing_zyx[2]) ** 2) <= 6.2 ** 2
    peak = float(suv[sl][ball].mean())

    def comp_with_max(hot):
        lab, _ = ndi.label(hot)
        return lab == lab[imax] if lab[imax] > 0 else np.zeros_like(hot)

    hot25 = mask & (suv > 2.5)
    lab25, n25 = ndi.label(hot25)
    sizes = np.bincount(lab25.ravel())[1:] if n25 else np.array([])
    n_hot = int((sizes * vox_ml >= 0.5).sum())
    mtv25 = float(hot25.sum() * vox_ml)
    tlg25 = float(suv[hot25].sum() * vox_ml)
    primary25 = float(sizes.max() * vox_ml) if n25 else 0.0
    thr = max(0.41 * suv_max, 1.0)
    les = comp_with_max(mask & (suv >= thr)) if suv_max >= 1.0 else np.zeros_like(mask)
    lv = suv[les]
    mean_l = float(lv.mean()) if lv.size else 0.0
    std_l = float(lv.std()) if lv.size > 1 else 0.0
    zs = z_phys[np.where(mask.any((1, 2)))[0]]
    zrel = float((z_phys[imax[0]] - zs.min()) / max(zs.max() - zs.min(), 1e-6))
    return dict(suv_max=suv_max, suv_peak=peak, suv_p99=float(np.percentile(v, 99)),
                suv_mean_lesion41=mean_l, suv_std_lesion41=std_l, suv_cv_lesion41=std_l / mean_l if mean_l > 0 else 0.0,
                mtv_2_5_ml=mtv25, tlg_2_5=tlg25, mtv_41_ml=float(les.sum() * vox_ml), tlg_41=float(lv.sum() * vox_ml),
                n_hot_2_5=float(n_hot), frac_primary_2_5=primary25 / mtv25 if mtv25 > 0 else 0.0,
                lung_suv_median=lung_med, lung_suv_p95=float(np.percentile(v, 95)),
                tbr=suv_max / max(lung_med, 0.05), max_z_rel=zrel), les, imax


# ------------------------------------------------------------------ one patient
def _zrange(folder: Path):
    import pydicom

    z = []
    for f in folder.iterdir():
        if f.is_file():
            try:
                z.append(float(pydicom.dcmread(str(f), stop_before_pixels=True, force=True).ImagePositionPatient[2]))
            except Exception:  # noqa: BLE001
                pass
    return (min(z), max(z)) if z else None


def find_ct(pet_dir: Path, pet_for: str, fallback: str | None, loose_z=None):
    """CT of the same PET/CT study. loose_z=(zmin,zmax) of the PET enables the fallback 'any CT of the same study
    whose z-range covers >= 70 % of the PET' (scanner PET/CT is co-registered by hardware even when the
    FrameOfReferenceUID was rewritten by anonymisation). Returns (folder, 'strict'|'loose')."""
    import pydicom

    cands = []
    for d in sorted(p for p in pet_dir.parent.iterdir() if p.is_dir() and p != pet_dir):
        files = [f for f in d.iterdir() if f.is_file()]
        if len(files) < 30:
            continue
        try:
            h = pydicom.dcmread(str(files[0]), stop_before_pixels=True, force=True)
        except Exception:  # noqa: BLE001
            continue
        if getattr(h, "Modality", "") == "CT" and str(getattr(h, "FrameOfReferenceUID", "")) == pet_for \
                and not BAD_CT.search(str(getattr(h, "SeriesDescription", ""))):
            cands.append((len(files), d))
    if cands:
        return max(cands, key=lambda t: t[0])[1], "strict"
    if fallback and isinstance(fallback, str) and Path(fallback).is_dir():
        files = [f for f in Path(fallback).iterdir() if f.is_file()]
        if files:
            h = pydicom.dcmread(str(files[0]), stop_before_pixels=True, force=True)
            if str(getattr(h, "FrameOfReferenceUID", "")) == pet_for:
                return Path(fallback), "strict"
    if loose_z is not None:
        best = None
        for d in sorted(p for p in pet_dir.parent.iterdir() if p.is_dir() and p != pet_dir):
            files = [f for f in d.iterdir() if f.is_file()]
            if len(files) < 30:
                continue
            h = pydicom.dcmread(str(files[0]), stop_before_pixels=True, force=True)
            if getattr(h, "Modality", "") != "CT" or BAD_CT.search(str(getattr(h, "SeriesDescription", ""))):
                continue
            zr = _zrange(d)
            if zr is None:
                continue
            cover = (min(zr[1], loose_z[1]) - max(zr[0], loose_z[0])) / max(loose_z[1] - loose_z[0], 1e-6)
            if cover >= 0.7 and (best is None or len(files) > best[0]):
                best = (len(files), d)
        if best:
            return best[1], "loose"
    raise RuntimeError("no CT with the same FrameOfReferenceUID as the PET (cannot place the lung mask without registration)")


def process(args):
    pid, pet_dir, ct_dir_sel, out, dilate_mm, qc = args[:6]
    loose = args[6] if len(args) > 6 else False
    t0 = time.time()
    try:
        import SimpleITK as sitk

        dss, raw = _read_series(Path(pet_dir))
        suv, info = suv_volume(dss, raw)
        pet_img = _to_sitk(dss, suv.astype(np.float32))
        zp = [float(d.ImagePositionPatient[2]) for d in dss]
        ct_dir, ct_match = find_ct(Path(pet_dir), str(getattr(dss[0], "FrameOfReferenceUID", "")), ct_dir_sel,
                                   (min(zp), max(zp)) if loose else None)
        cdss, craw = _read_series(ct_dir)
        ct_img = _to_sitk(cdss, craw)
        ct_on_pet = sitk.Resample(ct_img, pet_img, sitk.Transform(), sitk.sitkLinear, -1000.0)
        ct_arr = sitk.GetArrayFromImage(ct_on_pet)
        sp = pet_img.GetSpacing()[::-1]                                   # z, y, x
        mask = lung_region(ct_arr, sp, dilate_mm=dilate_mm, body=pet_body(suv))
        z_phys = np.array([pet_img.TransformIndexToPhysicalPoint((0, 0, k))[2] for k in range(suv.shape[0])])
        feats, les, imax = features(suv, mask, sp, z_phys)
        if not 0.1 <= feats["lung_suv_median"] <= 1.2:   # SUV scale or mask placement is wrong -> never keep silently
            raise RuntimeError(f"implausible lung SUV median {feats['lung_suv_median']:.3f} (SUVmax {feats['suv_max']:.1f}, "
                               f"lung {mask.sum()*np.prod(sp)/1000:.0f} ml): wrong mask or SUV scaling")
        feats.update(lung_ml=float(mask.sum() * np.prod(sp) / 1000.0), spacing_mm="x".join(f"{s:.2f}" for s in sp[::-1]),
                     n_slices=int(suv.shape[0]), ct_match=ct_match, **info)
        if qc:
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                fig, ax = plt.subplots(1, 2, figsize=(8, 5))
                for a, axis, title in ((ax[0], 1, "coronal MIP"), (ax[1], 2, "sagittal MIP")):
                    a.imshow(np.flipud(np.where(mask, suv, 0).max(axis)), cmap="gray_r", vmin=0, vmax=min(max(feats["suv_max"], 3), 10),
                             aspect=sp[0] / sp[1 if axis == 2 else 2])
                    a.contour(np.flipud(mask.max(axis)), levels=[0.5], colors="c", linewidths=0.6)
                    a.contour(np.flipud(les.max(axis)), levels=[0.5], colors="r", linewidths=0.8)
                    a.set_title(f"{pid} {title}", fontsize=8)
                    a.axis("off")
                (out / "pet_qc").mkdir(exist_ok=True)
                fig.savefig(out / "pet_qc" / f"{pid}.png", dpi=90, bbox_inches="tight")
                plt.close(fig)
            except Exception as e:  # noqa: BLE001
                feats["qc_png_error"] = str(e)
        (out / "pet_feats").mkdir(exist_ok=True)
        (out / "pet_feats" / f"{pid}.json").write_text(json.dumps(feats))
        return pid, feats, None, time.time() - t0
    except Exception as e:  # noqa: BLE001  never stop the whole run for one patient
        return pid, None, f"{type(e).__name__}: {e}", time.time() - t0


# ------------------------------------------------------------------ assemble
def assemble(out: Path):
    rows = []
    for f in sorted((out / "pet_feats").glob("*.json")):
        d = json.loads(f.read_text())
        d["patient_id"] = f.stem
        rows.append(d)
    if not rows:
        print("no per-patient files yet")
        return
    df = pd.DataFrame(rows).set_index("patient_id")
    df.to_csv(out / "pet_features.csv")
    X = df[FEATURES].astype(float).copy()
    X[LOG_COLS] = np.log1p(X[LOG_COLS])
    ok = np.isfinite(X.values).all(1)
    np.savez(out / "pet.npz", ids=X.index[ok].to_numpy().astype(str), feats=X.values[ok].astype(np.float32))
    print(f"saved {out/'pet.npz'}: {int(ok.sum())} patients x {len(FEATURES)} features (raw values: {out/'pet_features.csv'})")
    print("\nraw feature summary (check: lung_suv_median ~0.2-0.7, suv_max of NSCLC mostly 2-30):")
    print(df[FEATURES].describe().T[["count", "min", "50%", "max"]].round(2).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selected", default="runs/inventory_new/selected_series.csv")
    ap.add_argument("--out", default="data/radiogenomics")
    ap.add_argument("--limit", type=int, default=None, help="process at most N NEW patients (test run)")
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--dilate-mm", type=float, default=0.0, help="grow the lung region (captures tumours at the lung border but also heart wall; default 0)")
    ap.add_argument("--no-qc", action="store_true")
    ap.add_argument("--loose-ct", action="store_true", help="if no CT shares the PET FrameOfReferenceUID, accept a CT of the same study that covers >=70%% of the PET z-range (check the QC pictures!)")
    ap.add_argument("--assemble-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.assemble_only:
        assemble(out)
        return
    sel = pd.read_csv(a.selected)
    sel = sel[sel.pet_dir.notna()]
    if a.ids:
        sel = sel[sel.patient_id.isin(a.ids)]
    done = {p.stem for p in (out / "pet_feats").glob("*.json")} if (out / "pet_feats").exists() else set()
    todo = [r for r in sel.itertuples() if r.patient_id not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"patients with a selected PET: {len(sel)} | already done: {len(done)} | to process now: {len(todo)}", flush=True)
    jobs = [(r.patient_id, r.pet_dir, getattr(r, "ct_dir", None), out, a.dilate_mm, not a.no_qc, a.loose_ct) for r in todo]
    failed, t_all = [], time.time()
    it = map(process, jobs)
    if a.workers > 1:
        import multiprocessing as mp

        pool = mp.Pool(a.workers)
        it = pool.imap_unordered(process, jobs)
    for k, (pid, f, err, sec) in enumerate(it, 1):
        if err:
            failed.append((pid, err))
            print(f"[{k}/{len(jobs)}] {pid}: FAILED  {err}", flush=True)
        else:
            print(f"[{k}/{len(jobs)}] {pid}: SUVmax {f['suv_max']:.1f} peak {f['suv_peak']:.1f} MTV2.5 {f['mtv_2_5_ml']:.1f} ml "
                  f"TLG {f['tlg_2_5']:.0f} | lung median SUV {f['lung_suv_median']:.2f}, lung {f['lung_ml']:.0f} ml, "
                  f"uptake {f.get('uptake_min', '?')} min, {f['units']} | {sec:.0f}s (ETA {(time.time()-t_all)/k*(len(jobs)-k)/60:.0f} min)",
                  flush=True)
    if failed:
        pd.DataFrame(failed, columns=["patient_id", "error"]).to_csv(out / "pet_failed.csv", mode="a", index=False,
                                                                     header=not (out / "pet_failed.csv").exists())
        print(f"\n{len(failed)} failed -> {out/'pet_failed.csv'} (those patients simply have PET missing)")
    assemble(out)


if __name__ == "__main__":
    sys.exit(main())