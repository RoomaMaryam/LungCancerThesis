"""CT DICOM series -> Merlin image embedding, one .npy per patient, then data/<dir>/ct.npz.

Uses the package's OWN preprocessing (merlin.data.monai_transforms.ImageTransforms: RAS orientation,
1.5x1.5x3 mm spacing, HU window -1000..1000 -> 0..1, pad/crop to 224x224x160) and
`Merlin(ImageEmbedding=True)` (checkpoint is downloaded from Hugging Face on first use).
Verified from the installed merlin-vlm 0.0.7 source.

  # 1) test preprocessing only (no model, no download), 2 patients:
  python scripts/extract_ct_merlin.py --root "C:\\TCIA\\nsclc_radiogenomics" --limit 2 --no-model
  # 2) time ONE patient with the model:
  python scripts/extract_ct_merlin.py --root "C:\\TCIA\\nsclc_radiogenomics" --limit 1
  # 3) everything (resumable: patients that already have a .npy are skipped):
  python scripts/extract_ct_merlin.py --root "C:\\TCIA\\nsclc_radiogenomics"

Needs:  pip install SimpleITK     (merlin-vlm already brings monai, nibabel, torch)
"""
import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd


def dicom_series_to_nifti(series_dir: str, out_path: Path):
    """Read the largest DICOM series in a folder (HU applied by ITK) and write a NIfTI file."""
    import SimpleITK as sitk

    ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(series_dir)
    if not ids:
        raise RuntimeError("no DICOM series found")
    files_by_id = {i: sitk.ImageSeriesReader.GetGDCMSeriesFileNames(series_dir, i) for i in ids}
    best = max(files_by_id, key=lambda i: len(files_by_id[i]))
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files_by_id[best])
    img = reader.Execute()
    sitk.WriteImage(img, str(out_path))
    return len(files_by_id[best]), img.GetSize(), img.GetSpacing()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder with the patient folders (only used for messages)")
    ap.add_argument("--selected", default="runs/inventory_new/selected_series.csv")
    ap.add_argument("--out", default="data/radiogenomics")
    ap.add_argument("--limit", type=int, default=None, help="process at most N NEW patients (for timing tests)")
    ap.add_argument("--ids", nargs="*", default=None, help="only these patient ids")
    ap.add_argument("--no-model", action="store_true", help="preprocessing only: no model, no download")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: all)")
    a = ap.parse_args()

    import torch

    if a.threads:
        torch.set_num_threads(a.threads)
    sel = pd.read_csv(a.selected)
    sel = sel[sel.ct_dir.notna()]
    if a.ids:
        sel = sel[sel.patient_id.isin(a.ids)]
    out = Path(a.out)
    feat_dir = out / "ct_feats"
    feat_dir.mkdir(parents=True, exist_ok=True)

    from merlin.data.monai_transforms import ImageTransforms

    model = None
    if not a.no_model:
        from merlin import Merlin

        print("loading Merlin (first time: downloads the checkpoint from Hugging Face) ...", flush=True)
        model = Merlin(ImageEmbedding=True).eval()

    todo = [r for r in sel.itertuples() if a.no_model or not (feat_dir / f"{r.patient_id}.npy").exists()]
    if a.limit:
        todo = todo[: a.limit]
    print(f"patients with a selected CT: {len(sel)} | to process now: {len(todo)}", flush=True)

    t_all = time.time()
    for k, r in enumerate(todo, 1):
        t0 = time.time()
        try:
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                nii = Path(tmp) / "ct.nii.gz"
                n, size, spacing = dicom_series_to_nifti(r.ct_dir, nii)
                t_read = time.time() - t0
                x = ImageTransforms({"image": str(nii)})["image"]  # [1, 224, 224, 160]
            if model is None:
                print(f"[{k}/{len(todo)}] {r.patient_id}: {n} slices, size {size}, spacing "
                      f"{tuple(round(s, 2) for s in spacing)} -> tensor {tuple(x.shape)} "
                      f"range [{float(x.min()):.2f}, {float(x.max()):.2f}] (read {t_read:.0f}s, total {time.time()-t0:.0f}s)",
                      flush=True)
                continue
            with torch.no_grad():
                emb = model(x.unsqueeze(0))
            if isinstance(emb, (tuple, list)):
                emb = emb[0]
            v = emb.detach().float().cpu().numpy().reshape(-1)
            if not np.isfinite(v).all():
                raise RuntimeError("non-finite embedding")
            np.save(feat_dir / f"{r.patient_id}.npy", v.astype(np.float32))
            el = time.time() - t_all
            print(f"[{k}/{len(todo)}] {r.patient_id}: {n} slices -> embedding {v.shape} in {time.time()-t0:.0f}s "
                  f"(elapsed {el/60:.1f} min, ETA {(el/k)*(len(todo)-k)/60:.0f} min)", flush=True)
        except Exception as e:  # noqa: BLE001  never stop the whole run for one patient
            print(f"[{k}/{len(todo)}] {r.patient_id}: FAILED  {type(e).__name__}: {e}", flush=True)

    files = sorted(feat_dir.glob("*.npy"))
    if files:
        ids = np.array([f.stem for f in files])
        feats = np.stack([np.load(f) for f in files]).astype(np.float32)
        np.savez(out / "ct.npz", ids=ids, feats=feats)
        print(f"saved {out/'ct.npz'}: {feats.shape[0]} patients x {feats.shape[1]} dims")


if __name__ == "__main__":
    main()