"""Dataset profile for the thesis (what the data CAN and CANNOT support).  No model is trained.

  python scripts/eda_dataset.py            # reads data/radiogenomics/*, writes runs/eda/eda.md (+ eda.png)

Sections: 1 cohort/events/follow-up | 2 events-per-variable | 3 which modalities each patient has (overlap table,
by site) | 4 clinical missingness + univariate survival signal (no training: C-index for numerics, log-rank p for
categoricals) | 5 how much information the CT vector can hold | 6 how precisely this cohort can measure a C-index.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from lungmm.metrics import harrell_c  # noqa: E402

D = Path("data/radiogenomics")
OUT = Path("runs/eda")
OUT.mkdir(parents=True, exist_ok=True)
L: list[str] = []


def p(s=""):
    print(s)
    L.append(s)


def km(t, e):
    o = np.argsort(t)
    t, e = t[o], e[o]
    s, x, y, n = 1.0, [0.0], [1.0], len(t)
    for u in np.unique(t):
        d, c = ((t == u) & (e == 1)).sum(), (t == u).sum()
        s *= 1 - d / n
        n -= c
        x.append(u), y.append(s)
    return np.array(x), np.array(y)


def logrank(t, e, g):
    """k-group log-rank chi-square test."""
    g = np.asarray(g)
    groups = [k for k in pd.unique(g) if (g == k).sum() >= 3]
    if len(groups) < 2:
        return np.nan
    m = np.isin(g, groups)
    t, e, g = t[m], e[m], g[m]
    O, E, V = np.zeros(len(groups)), np.zeros(len(groups)), np.zeros((len(groups), len(groups)))
    for u in np.unique(t[e == 1]):
        at = t >= u
        n, d = at.sum(), ((t == u) & (e == 1)).sum()
        ng = np.array([(at & (g == k)).sum() for k in groups])
        dg = np.array([((t == u) & (e == 1) & (g == k)).sum() for k in groups])
        O += dg
        E += d * ng / n
        if n > 1:
            f = d * (n - d) / (n - 1) / n
            V += f * (np.diag(ng) - np.outer(ng, ng) / n)
    r = (O - E)[:-1]
    Vr = V[:-1, :-1]
    try:
        chi = float(r @ np.linalg.solve(Vr, r))
    except np.linalg.LinAlgError:
        return np.nan
    return float(stats.chi2.sf(chi, len(groups) - 1))


clin = pd.read_csv(D / "clinical.csv")
clin["patient_id"] = clin["patient_id"].astype(str)
t = clin.os_time.to_numpy(float)
e = clin.os_event.to_numpy(int)
N, E = len(clin), int(e.sum())

# ------------------------------------------------------------------ 1 cohort
p("## 1. Cohort")
xr, yr = km(t, 1 - e)  # reverse KM = median follow-up
fu = float(xr[np.searchsorted(-yr, -0.5)]) if (yr <= 0.5).any() else float("nan")
p(f"- patients {N} | deaths (events) {E} ({E/N*100:.0f} %) | censored {N-E} ({(N-E)/N*100:.0f} %)")
p(f"- survival time days: median {np.median(t):.0f}, IQR {np.percentile(t,25):.0f}-{np.percentile(t,75):.0f}, max {t.max():.0f}; "
  f"median follow-up (reverse KM) {fu:.0f} days = {fu/365.25:.1f} y")
p(f"- site (id prefix): " + ", ".join(f"{k} {v}" for k, v in clin.patient_id.str.extract(r'^([^-_]+)')[0].value_counts().items()))
for k in (365, 730, 1095):
    p(f"- known dead by {k/365:.0f} y: {int(((t <= k) & (e == 1)).sum())} | known alive at {k/365:.0f} y: {int((t > k).sum())} | censored before {k/365:.0f} y: {int(((t <= k) & (e == 0)).sum())}")

# ------------------------------------------------------------------ availability
avail = pd.DataFrame(index=clin.patient_id)
avail["clinical"] = True
for m, f in (("ct", "ct.npz"), ("pet", "pet.npz"), ("text(AIM)", "text.npz")):
    if (D / f).exists():
        z = np.load(D / f, allow_pickle=False)
        avail[m] = avail.index.isin(set(z["ids"].astype(str)))
        if m == "ct":
            ctx = z
ev = pd.Series(e, index=clin.patient_id)

p("\n## 2. Events per variable (rule of thumb: >= 10 events per predictor for a stable model)")
nclin = len([c for c in clin.columns if c not in ("patient_id", "os_time", "os_event")])
p(f"- {E} events vs {nclin} clinical columns -> {E/nclin:.1f} events per variable")
for m in [c for c in avail.columns if c != "clinical"]:
    z = np.load(D / {"ct": "ct.npz", "pet": "pet.npz", "text(AIM)": "text.npz"}[m], allow_pickle=False)
    d = z["feats"].shape[1]
    ee = int(ev[avail[m]].sum())
    p(f"- {m}: {int(avail[m].sum())} patients, {ee} events, {d} dimensions -> {ee/d:.3f} events per dimension"
      + ("  (a model fitted on this cannot be stable; it can only use a few directions)" if ee / d < 1 else ""))

p("\n## 3. Which modalities does each patient have?")
cols = list(avail.columns)
pat = avail.astype(int).astype(str).agg("".join, axis=1)
tab = pd.DataFrame({"n": pat.value_counts()})
tab["events"] = [int(ev[pat == k].sum()) for k in tab.index]
tab["pattern (" + ",".join(cols) + ")"] = tab.index
p(tab[["pattern (" + ",".join(cols) + ")", "n", "events"]].to_string(index=False))
p("\nAvailability by site:")
site = clin.patient_id.str.extract(r"^([^-_]+)")[0].set_axis(clin.patient_id)
p(avail.groupby(site).agg(["sum"]).droplevel(1, axis=1).assign(n=site.value_counts()).to_string())
if "text(AIM)" in avail:
    p(f"\nAIM site confound: AIM present in {int(avail['text(AIM)'].sum())} patients, all sites: "
      f"{avail['text(AIM)'].groupby(site).sum().to_dict()}")

# ------------------------------------------------------------------ clinical
p("\n## 4. Clinical features: missingness and UNIVARIATE survival signal (no model, no training)")
rows = []
for c in clin.columns:
    if c in ("patient_id", "os_time", "os_event"):
        continue
    x = clin[c]
    miss = x.isna().mean() * 100
    ok = x.notna().to_numpy()
    if ok.sum() < 20:
        continue
    if pd.api.types.is_numeric_dtype(x) and x.nunique() > 6:
        cc = harrell_c(t[ok], e[ok], x[ok].to_numpy(float))
        rows.append((c, "numeric", miss, ok.sum(), max(cc, 1 - cc), f"C={cc:.2f} ({'higher->worse' if cc>0.5 else 'higher->better'})", np.nan))
    else:
        pv = logrank(t[ok], e[ok], x[ok].astype(str).to_numpy())
        rows.append((c, f"categorical({x.nunique()})", miss, ok.sum(), np.nan, "", pv))
df = pd.DataFrame(rows, columns=["feature", "type", "missing %", "n", "|C|", "note", "log-rank p"]).round(3)
p(df.sort_values(["|C|", "log-rank p"], ascending=[False, True]).to_string(index=False))
p(f"\n(raw log-rank p; {int((df['log-rank p'] < 0.05).sum())} of {int(df['log-rank p'].notna().sum())} categoricals below 0.05; "
  f"with this many tests 1-2 are expected by chance, so only p < ~0.01 deserves attention)")

# ------------------------------------------------------------------ CT info
if "ct" in avail:
    p("\n## 5. How much does the CT vector contain?")
    X = ctx["feats"].astype(np.float64)
    Xc = X - X.mean(0)
    s = np.linalg.svd(Xc, compute_uv=False) ** 2
    cum = np.cumsum(s) / s.sum()
    p(f"- {X.shape[0]} patients x {X.shape[1]} dims; PCA components for 50/80/90 % variance: "
      f"{int(np.searchsorted(cum,.5))+1}/{int(np.searchsorted(cum,.8))+1}/{int(np.searchsorted(cum,.9))+1}")
    p("- read: the fewer components needed, the fewer 'real' numbers the vector holds; either way a model sees ~170 training patients, "
      "and the encoder was not trained on lung CT, so which directions relate to the tumour is unknown")

# ------------------------------------------------------------------ resolution
p("\n## 6. How precisely can THIS cohort measure a C-index?")
rng = np.random.default_rng(0)
risk = clin.select_dtypes("number").drop(columns=["os_time", "os_event"], errors="ignore")
best = None
for c in risk.columns:
    ok = risk[c].notna().to_numpy()
    if ok.sum() > 50 and risk[c].nunique() > 6:
        best = c
        break
if best:
    ok = risk[best].notna().to_numpy()
    tt, ee, xx = t[ok], e[ok], risk[best].to_numpy(float)[ok]
    bs = [harrell_c(tt[i], ee[i], xx[i]) for i in (rng.integers(0, len(tt), len(tt)) for _ in range(300))]
    se = float(np.std(bs))
    p(f"- bootstrap 95 % interval of a single C-index (example '{best}', n={len(tt)}): width {np.percentile(bs,97.5)-np.percentile(bs,2.5):.3f}, "
      f"standard error {se:.3f}")
    p(f"- model differences of 1-3 C-index points are {'smaller' if se > 0.03 else 'comparable'} than this standard error. "
      f"Repeated CV reduces split noise, NOT this sampling noise.")

# ------------------------------------------------------------------ figure
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    x1, y1 = km(t, e)
    ax[0].step(x1 / 365.25, y1, where="post")
    ax[0].set(title=f"Overall survival (n={N}, deaths={E})", xlabel="years", ylabel="S(t)")
    ax[1].bar(["clinical"] + [c for c in avail.columns if c != "clinical"], [N] + [int(avail[c].sum()) for c in avail.columns if c != "clinical"])
    ax[1].set(title="patients per modality", ylabel="n")
    ax[2].barh(tab["pattern (" + ",".join(cols) + ")"], tab["n"])
    ax[2].set(title="availability patterns (" + ",".join(cols) + ")", xlabel="patients")
    fig.tight_layout()
    fig.savefig(OUT / "eda.png", dpi=110)
    p(f"\nfigure: {OUT/'eda.png'}")
except Exception as ex:  # noqa: BLE001
    p(f"\n(no figure: {ex})")
(OUT / "eda.md").write_text("\n".join(L), encoding="utf-8")
print(f"\nsaved {OUT/'eda.md'}")