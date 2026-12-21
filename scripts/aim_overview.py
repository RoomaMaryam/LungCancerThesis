"""Overview of the AIM (radiologist annotation) modality. READ-ONLY, no model.

  python scripts/aim_overview.py

Input : data/radiogenomics/aim_report.csv, aim_vocab.csv, text.npz (all made by prepare_aim.py), clinical.csv
Output: runs/eda/aim_overview.png  coverage by site (+ deaths), lesions per patient, most common concepts,
                                   patient x concept map, two example report texts
        runs/eda/aim_overview.md   the numbers
No survival comparison is made on purpose: with only a handful of deaths among AIM patients any p-value or C-index
would be meaningless (the figure says so).
"""
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = Path("data/radiogenomics")
OUT = Path("runs/eda")
OUT.mkdir(parents=True, exist_ok=True)


def site_of(pid):
    return str(pid).replace("_", "-").split("-")[0]


def main():
    clin = pd.read_csv(D / "clinical.csv")
    clin["patient_id"] = clin["patient_id"].astype(str)
    rep = pd.read_csv(D / "aim_report.csv")
    rep["patient_id"] = rep["patient_id"].astype(str)
    voc = pd.read_csv(D / "aim_vocab.csv")
    z = np.load(D / "text.npz", allow_pickle=False)
    ids = z["ids"].astype(str)
    vocab = sorted(voc.token)  # prepare_aim.py builds the vector in sorted-token order
    X = z["feats"][:, : len(vocab)]

    clin["site"] = clin.patient_id.map(site_of)
    clin["has_aim"] = clin.patient_id.isin(ids)
    n, n_aim = len(clin), int(clin.has_aim.sum())
    aim = clin[clin.has_aim]
    deaths = int(aim.os_event.sum())
    unmatched = sorted(set(ids) - set(clin.patient_id))

    fig = plt.figure(figsize=(17, 10.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.25])

    ax = fig.add_subplot(gs[0, 0])
    tab = clin.groupby(["site", "has_aim"]).size().unstack(fill_value=0).reindex(columns=[True, False], fill_value=0)
    tab.plot.bar(stacked=True, ax=ax, color=["#54A24B", "#CCCCCC"], rot=0)
    ax.legend(["has AIM", "no AIM"])
    ax.set_title(f"AIM coverage: {n_aim} of {n} patients")
    ax.set_ylabel("patients")
    for i, s in enumerate(tab.index):
        ax.text(i, tab.loc[s].sum() + 2, f"AIM {tab.loc[s, True]} / {tab.loc[s].sum()}", ha="center", fontsize=9)

    ax = fig.add_subplot(gs[0, 1])
    vc = rep.n_lesions.value_counts().sort_index()
    ax.bar(vc.index.astype(str), vc.values, color="#4C78A8")
    for i, v in enumerate(vc.values):
        ax.text(i, v + 0.2, str(v), ha="center")
    ax.set_title("Annotated lesions per patient")
    ax.set_xlabel("lesions")

    ax = fig.add_subplot(gs[0, 2])
    ax.axis("off")
    ax.text(0.0, 0.95, "Why AIM is not used for survival", fontweight="bold", fontsize=12, va="top")
    ax.text(0.0, 0.80, textwrap.fill(
        f"Only {n_aim} patients ({n_aim/n*100:.0f}%) have AIM, all from site(s) {sorted(aim.site.unique())}, "
        f"and only {deaths} of them died. A survival model or test with {deaths} events cannot be trusted, "
        f"so AIM is kept out of the final experiments.\n\nIt is still a real-world missing modality: "
        f"{n - n_aim} patients ({(n-n_aim)/n*100:.0f}%) have no report at all.", 52), va="top", fontsize=10)

    ax = fig.add_subplot(gs[1, 0])
    top = voc.sort_values("n_patients", ascending=False).head(25)
    ax.barh(top.token[::-1], top.n_patients[::-1], color="#B279A2")
    ax.tick_params(axis="y", labelsize=7)
    ax.set_title("Most common concepts (label=value), patients")

    ax = fig.add_subplot(gs[1, 1])
    order = voc.sort_values("n_patients", ascending=False).token.head(30).tolist()
    col = [vocab.index(t) for t in order]
    M = X[:, col]
    M = M[np.lexsort(M.T[::-1])]
    ax.imshow(M.T, aspect="auto", cmap="Greens", interpolation="nearest")
    ax.set_yticks(range(len(order)), order, fontsize=6)
    ax.set_xticks([])
    ax.set_xlabel(f"{len(ids)} patients")
    ax.set_title("Concept map: green = concept present")

    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    ax.set_title("Two example reports (as the text model would see them)", fontsize=10)
    y = 0.97
    for _, r in rep.sample(min(2, len(rep)), random_state=0).iterrows():
        t = textwrap.fill(f"{r.patient_id}: {r.report_text}", 62)
        t = "\n".join(t.split("\n")[:9]) + ("\n ..." if len(t.split("\n")) > 9 else "")
        ax.text(0.0, y, t, va="top", fontsize=7.5, family="monospace")
        y -= 0.5
    fig.suptitle("AIM modality overview (radiologist's semantic annotations of the baseline CT)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "aim_overview.png", dpi=150)

    L = [f"# AIM overview",
         f"- patients with AIM: {n_aim} of {n} ({n_aim/n*100:.0f}%); by site: {tab[True].to_dict()}",
         f"- deaths among AIM patients: {deaths} (so no survival analysis)",
         f"- lesions per patient: {rep.n_lesions.value_counts().sort_index().to_dict()}",
         f"- vocabulary: {len(vocab)} concepts seen in >= min-count patients; vector dim {z['feats'].shape[1]} (padded)",
         f"- AIM ids not in clinical table: {unmatched if unmatched else 'none'}"]
    (OUT / "aim_overview.md").write_text("\n".join(L))
    print("\n".join(L))
    print(f"\nsaved {OUT/'aim_overview.png'}")


if __name__ == "__main__":
    main()