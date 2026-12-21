"""AIM semantic annotations (one XML per patient) -> report-like text + concept vector.

  python scripts/prepare_aim.py --aim-dir "C:\\TCIA\\aim\\AIM_files_updated-11-10-2020" --out data/radiogenomics

Per patient it reads every lesion (ImageAnnotation): anatomic location + all imaging-observation
characteristics (attenuation, margins, shape, calcification, pleura, emphysema, ...).
Writes into --out:
  aim_report.csv : patient_id, n_lesions, report_text    (report-like sentence(s); for later text embedding)
  aim_vocab.csv  : token, n_patients                     (token = "<label>=<value>", the 'concepts')
  text.npz       : ids, feats                            (multi-hot concept vector, zero-padded to a multiple of 16)
Patients WITHOUT an xml (or without any lesion annotation) are simply absent -> 'missing' report modality.
The annotations describe the baseline CT only (no outcome information), so they do not leak survival.
Vocabulary = tokens seen in >= --min-count patients (unsupervised, uses no labels).
"""
import argparse
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def loc(tag):
    return tag.split("}")[-1]


def kids(e, name):
    return [c for c in e if loc(c.tag) == name]


def val(e, name):
    k = kids(e, name)
    return (k[0].attrib.get("value") or "").strip() if k else ""


def codes(e):
    return [re.sub(r"\s+", " ", (t.attrib.get("codeSystem") or "")).strip() for t in kids(e, "typeCode")]


def parse(path: Path):
    """-> (patient_id, list of lesions); lesion = list of (label, value) pairs, order kept."""
    root = ET.parse(path).getroot()
    pid = path.stem
    for p in root.iter():
        if loc(p.tag) == "person":
            v = val(p, "id")
            pid = v or pid
            break
    lesions = []
    for ia in root.iter():
        if loc(ia.tag) != "ImageAnnotation":
            continue
        pairs = []
        for e in ia.iter():
            t = loc(e.tag)
            if t == "ImagingPhysicalEntity":
                lab = val(e, "label") or "Anatomic Location"
                pairs += [(lab, c) for c in codes(e) if c]
            elif t == "ImagingObservationCharacteristic":
                lab = val(e, "label")
                pairs += [(lab, c) for c in codes(e) if lab and c]
        if pairs:
            lesions.append(pairs)
    return pid, lesions


def report_text(lesions):
    out = []
    for i, pairs in enumerate(lesions, 1):
        grouped = {}
        for lab, v in pairs:
            grouped.setdefault(lab, [])
            if v not in grouped[lab]:
                grouped[lab].append(v)
        s = f"Lesion {i}. " + " ".join(f"{lab}: {', '.join(vs)}." for lab, vs in grouped.items())
        out.append(s)
    return " ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aim-dir", required=True)
    ap.add_argument("--out", default="data/radiogenomics")
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--clinical", default=None, help="clinical.csv (optional): report coverage of its patients")
    a = ap.parse_args()

    files = sorted(Path(a.aim_dir).rglob("*.xml"))
    rows, tokens = [], {}
    for f in files:
        try:
            pid, lesions = parse(f)
        except Exception as e:  # noqa: BLE001
            print(f"  could not parse {f.name}: {type(e).__name__}: {e}")
            continue
        if not lesions:
            continue
        toks = {f"{lab}={v}" for pairs in lesions for lab, v in pairs}
        n = len(lesions)
        toks.add(f"n_lesions={'3+' if n >= 3 else n}")
        rows.append(dict(patient_id=pid, n_lesions=n, report_text=report_text(lesions)))
        tokens[pid] = toks

    cnt = Counter(t for ts in tokens.values() for t in ts)
    vocab = sorted(t for t, c in cnt.items() if c >= a.min_count)
    D = len(vocab)
    Dpad = ((D + 15) // 16) * 16
    ids = np.array(sorted(tokens), dtype=str)
    feats = np.zeros((len(ids), Dpad), np.float32)
    idx = {t: i for i, t in enumerate(vocab)}
    for r, pid in enumerate(ids):
        for t in tokens[pid]:
            if t in idx:
                feats[r, idx[t]] = 1.0

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "aim_report.csv", index=False)
    pd.DataFrame({"token": vocab, "n_patients": [cnt[t] for t in vocab]}).sort_values("n_patients", ascending=False).to_csv(out / "aim_vocab.csv", index=False)
    np.savez(out / "text.npz", ids=ids, feats=feats)

    print(f"xml files: {len(files)} | patients with >=1 lesion annotation: {len(ids)}")
    print(f"lesions per patient: {dict(Counter(r['n_lesions'] for r in rows))}")
    print(f"tokens seen: {len(cnt)} | kept (>= {a.min_count} patients): {D} | vector dim (padded): {Dpad}")
    print("labels seen:", sorted({t.split('=')[0] for t in cnt}))
    print("\nmost common tokens:")
    for t, c in cnt.most_common(25):
        print(f"  {c:4d}  {t}")
    if a.clinical:
        cl = pd.read_csv(a.clinical)
        have = cl.patient_id.astype(str).isin(ids)
        print(f"\nclinical patients with report-text: {int(have.sum())} / {len(cl)}  (missing: {int((~have).sum())})")
        print("annotation ids not in clinical:", sorted(set(ids) - set(cl.patient_id.astype(str)))[:10])
    n_tok = next(n for n in (16, 8, 4, 2, 1) if Dpad % n == 0)
    print("\n--- paste into the config (under data: vectors:) and add `text` to modalities ---")
    print(f"    text: {{file: text.npz, dim: {Dpad}, n_tokens: {n_tok}}}")


if __name__ == "__main__":
    main()