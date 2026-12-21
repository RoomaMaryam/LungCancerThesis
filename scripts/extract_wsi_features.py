"""WSI -> 768-d TITAN slide vector. This script only documents the pipeline and writes
the .npz in the format `lungmm.data` expects; the heavy steps use the original tools.

Pipeline in Ruffini et al. 2026:
  1. tissue segmentation + non-overlapping 256x256 patches at 20x   -> CLAM
       (https://github.com/mahmoodlab/CLAM, `create_patches_fp.py`)
  2. patch features (512-d)                                         -> MI-Zero encoder
  3. slide embedding (768-d)                                        -> TITAN
       (https://huggingface.co/MahmoodLab/TITAN -- gated, request access first)

Check each repository's own README for exact commands: they are not reproduced here
because I could not verify them. Patients WITHOUT a slide are simply left out of the
npz -- the loader then marks them as missing (about 66 % of the paper's cohort).

  python scripts/extract_wsi_features.py --slide-vectors slide_vectors.csv --out data/real/wsi.npz
  slide_vectors.csv columns: patient_id, f0 ... f767   (one TITAN vector per patient)
"""
import argparse

import numpy as np
import pandas as pd

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide-vectors", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = pd.read_csv(a.slide_vectors)
    feats = df.drop(columns=["patient_id"]).to_numpy(np.float32)
    assert feats.shape[1] == 768, f"expected 768-d, got {feats.shape[1]}"
    np.savez(a.out, ids=df.patient_id.astype(str).to_numpy(), feats=feats)
    print("saved", feats.shape)
