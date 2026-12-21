"""Is there ANY survival signal in the PET features? (no model, no training, so nothing to overfit)

  python scripts/pet_sanity.py

For each raw PET feature: Harrell C-index of the feature itself as a risk score on all patients that have PET
(0.5 = nothing; C is reported as max(C, 1-C) together with the direction), plus the same for clinical
stage-like columns if present, as a yardstick.  Bootstrap 95 % interval shows how little n=~200 can resolve.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from lungmm.metrics import harrell_c  # noqa: E402

d = Path("data/radiogenomics")
pet = pd.read_csv(d / "pet_features.csv").set_index("patient_id")
clin = pd.read_csv(d / "clinical.csv").astype({"patient_id": str}).set_index("patient_id")
df = pet.join(clin[["os_time", "os_event"]], how="inner").dropna(subset=["os_time", "os_event"])
t, e = df.os_time.to_numpy(float), df.os_event.to_numpy(int)
print(f"patients with PET features and survival: {len(df)} | events: {int(e.sum())}")
print(f"lung_suv_median: median {df.lung_suv_median.median():.2f} (normal ~0.2-0.7) | suv_max median {df.suv_max.median():.1f} "
      f"| suv_max < 1.5 in {(df.suv_max < 1.5).mean()*100:.0f} % of patients | uptake time median {df.get('uptake_min', pd.Series([np.nan])).median():.0f} min")
rng = np.random.default_rng(0)
rows = []
for f in ["suv_max", "suv_peak", "suv_p99", "suv_mean_lesion41", "mtv_2_5_ml", "tlg_2_5", "mtv_41_ml", "tlg_41", "n_hot_2_5",
          "lung_suv_median", "tbr", "max_z_rel"]:
    x = df[f].to_numpy(float)
    c = harrell_c(t, e, x)
    bs = [harrell_c(t[i], e[i], x[i]) for i in (rng.integers(0, len(df), len(df)) for _ in range(200))]
    rows.append((f, c, np.percentile(bs, 2.5), np.percentile(bs, 97.5)))
out = pd.DataFrame(rows, columns=["feature", "C (higher value = higher risk)", "lo95", "hi95"]).round(3)
print(out.to_string(index=False))
print("\nRead: C > 0.5 means larger value -> worse survival; C < 0.5 means the opposite. A feature is only 'signal' if the 95 % interval excludes 0.5.")