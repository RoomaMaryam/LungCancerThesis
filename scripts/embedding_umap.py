"""Prognostic separability of each modality's representation space (same idea as Sec. 2.4 of Ruffini et al.).
No survival model is trained. Question: do the raw vectors of CT / PET / clinical already separate
"poor" from "good" outcome patients?

  pip install umap-learn            # once (falls back to t-SNE if missing)
  python scripts/embedding_umap.py                     # default groups, real data
  python scripts/embedding_umap.py --poor-days 730 --good-days 1095 --perms 10000

Groups (defined from os_time in DAYS, os_event):
  poor = died within --poor-days   (default 730  = 2 years)
  good = still followed >= --good-days (default 1095 = 3 years), alive or censored
  Patients in between (censored early, or died late) are EXCLUDED -> their outcome is unclear.

What is plotted: UMAP-2D of each modality (dot = patient, red = poor, green = good, X = group centroid, shaded =
density of each group).  UMAP is only for the picture (it distorts distances).
The p-value is NOT computed in the 2-D picture: it is a permutation test on the distance between the two group
centroids in a standardised PCA-10 space of the original vector (labels shuffled --perms times).
Also reported: 5-fold cross-validated AUC of a logistic regression "poor vs good" on the same PCA-10 space
(0.5 = no information).  Output: runs/eda/embedding_umap.png and embedding_umap.md
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

D = Path("data/radiogenomics")
OUT = Path("runs/eda")
OUT.mkdir(parents=True, exist_ok=True)
NUM = ["age", "weight_lbs", "pack_years"]
CAT = ["sex", "ethnicity", "smoking", "pct_gg", "histology", "t_stage", "n_stage", "m_stage", "grade", "lvi",
       "pleural_inv", "egfr", "kras", "alk", "loc_rul", "loc_rml", "loc_rll", "loc_lul", "loc_lll", "loc_lingula"]


def clinical_matrix(df: pd.DataFrame) -> np.ndarray:
    """Plain clinical vector: numerics median-imputed, categoricals one-hot (missing = its own level)."""
    num = df[[c for c in NUM if c in df]].apply(pd.to_numeric, errors="coerce")
    num = num.fillna(num.median())
    cat = pd.get_dummies(df[[c for c in CAT if c in df]].astype(str), dtype=float)
    return np.hstack([num.to_numpy(float), cat.to_numpy(float)])


def load_vec(fname: str, ids: pd.Series):
    z = np.load(D / fname, allow_pickle=False)
    m = {str(i): k for k, i in enumerate(z["ids"])}
    idx = np.array([m.get(str(i), -1) for i in ids])
    feats = np.full((len(ids), z["feats"].shape[1]), np.nan, np.float32)
    ok = idx >= 0
    feats[ok] = z["feats"][idx[ok]]
    ok &= ~np.isnan(feats).any(1)
    return feats, ok


def embed2d(x: np.ndarray, seed: int):
    try:
        import umap
        return umap.UMAP(n_neighbors=min(15, len(x) - 1), min_dist=0.3, random_state=seed).fit_transform(x), "UMAP"
    except ImportError:
        from sklearn.manifold import TSNE
        return TSNE(perplexity=min(30, (len(x) - 1) / 3), random_state=seed).fit_transform(x), "t-SNE (umap-learn missing)"


def perm_test(z: np.ndarray, y: np.ndarray, n_perm: int, seed: int):
    """Centroid-distance permutation test (labels shuffled)."""
    rng = np.random.default_rng(seed)

    def stat(lab):
        return np.linalg.norm(z[lab == 1].mean(0) - z[lab == 0].mean(0))

    obs = stat(y)
    null = np.array([stat(rng.permutation(y)) for _ in range(n_perm)])
    return obs, (1 + (null >= obs).sum()) / (1 + n_perm)


def cv_auc(z, y, seed):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    pr = cross_val_predict(LogisticRegression(C=0.1, max_iter=2000), z, y, cv=skf, method="predict_proba")[:, 1]
    return roc_auc_score(y, pr)


def density(ax, xy, color):
    if len(xy) < 5:
        return
    try:
        k = gaussian_kde(xy.T)
    except np.linalg.LinAlgError:
        return
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    gx, gy = np.meshgrid(np.linspace(x0, x1, 80), np.linspace(y0, y1, 80))
    dens = k(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    # shade only the dense core (top ~50 % of the density) + thin contour lines, so the two groups stay readable
    lv = np.linspace(0.5 * dens.max(), dens.max(), 4)
    ax.contourf(gx, gy, dens, levels=lv, alpha=0.20, colors=[color] * 3, extend="max")
    ax.contour(gx, gy, dens, levels=lv[:1], colors=[color], linewidths=1.2, alpha=0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poor-days", type=float, default=730)
    ap.add_argument("--good-days", type=float, default=1095)
    ap.add_argument("--perms", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    clin = pd.read_csv(D / "clinical.csv")
    clin["patient_id"] = clin["patient_id"].astype(str)
    t, e = clin.os_time.to_numpy(float), clin.os_event.to_numpy(int)
    poor = (e == 1) & (t <= a.poor_days)
    good = t >= a.good_days
    grp = np.full(len(clin), -1)
    grp[poor], grp[good & ~poor] = 1, 0

    mods = {"CT (Merlin, 2048-d)": load_vec("ct.npz", clin.patient_id)}
    if (D / "pet.npz").exists():
        mods["PET (16 SUV features)"] = load_vec("pet.npz", clin.patient_id)
    cm = clinical_matrix(clin)
    mods["Clinical"] = (cm, np.ones(len(clin), bool))

    L = [f"# Prognostic separability of representation spaces",
         f"Groups: poor = died <= {a.poor_days:.0f} d, good = follow-up >= {a.good_days:.0f} d; others excluded.",
         f"Test: centroid-distance permutation ({a.perms} perms) in standardised PCA-10 space; AUC = 5-fold logistic regression.\n",
         "| Modality | n poor | n good | p (permutation) | CV AUC |", "|---|---|---|---|---|"]
    fig, axs = plt.subplots(1, len(mods), figsize=(5.2 * len(mods), 4.6))
    axs = np.atleast_1d(axs)
    for ax, (name, (x, ok)) in zip(axs, mods.items()):
        m = ok & (grp >= 0)
        xs, y = x[m], grp[m]
        n1, n0 = int((y == 1).sum()), int((y == 0).sum())
        if min(n1, n0) < 8:
            ax.set_title(f"{name}\n(too few patients: poor {n1}, good {n0})")
            L.append(f"| {name} | {n1} | {n0} | n/a | n/a |")
            continue
        xs = StandardScaler().fit_transform(xs)
        z = PCA(n_components=min(10, xs.shape[1], len(xs) - 1), random_state=a.seed).fit_transform(xs)
        _, pv = perm_test(z, y, a.perms, a.seed)
        auc = cv_auc(z, y, a.seed)
        xy, how = embed2d(xs if xs.shape[1] <= 50 else PCA(50, random_state=a.seed).fit_transform(xs), a.seed)
        ax.scatter(*xy[y == 0].T, c="green", s=14, alpha=0.8)
        ax.scatter(*xy[y == 1].T, c="red", s=14, alpha=0.8)
        density(ax, xy[y == 0], "green")
        density(ax, xy[y == 1], "red")
        for lab, col in ((0, "darkgreen"), (1, "darkred")):
            c = xy[y == lab].mean(0)
            ax.scatter(*c, marker="X", s=130, c=col, edgecolors="white", linewidths=1, zorder=5)
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel(f"{how.split()[0]}-1")
        ax.set_ylabel(f"{how.split()[0]}-2")
        ax.text(0.97, 0.03, f"poor n={n1} | good n={n0}\np = {pv:.3f}{'*' if pv < 0.05 else ''}\nCV AUC = {auc:.2f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
                bbox=dict(boxstyle="round", fc="white", ec="gray"))
        L.append(f"| {name} | {n1} | {n0} | {pv:.3f} | {auc:.2f} |")
    fig.suptitle("Do raw modality vectors separate poor (red) from good (green) outcome?  (X = group centroid)", y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "embedding_umap.png", dpi=170)
    L += ["", "Reading: p < 0.05 and AUC clearly above 0.5 => the vector alone carries prognostic signal.",
          "A picture with two visible clusters but p >> 0.05 means the clusters are not related to outcome.",
          "Small groups (n < ~30) make p and AUC unstable; do not over-interpret one number."]
    (OUT / "embedding_umap.md").write_text("\n".join(L))
    print("\n".join(L))
    print(f"\nsaved {OUT/'embedding_umap.png'}")


if __name__ == "__main__":
    main()