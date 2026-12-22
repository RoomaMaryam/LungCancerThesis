import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lungmm.data import build_fold, load_records, make_folds  # noqa: E402
from lungmm.fusion import build_unimodal  # noqa: E402
from lungmm.losses import cox_ph_loss  # noqa: E402
from lungmm.metrics import harrell_c  # noqa: E402
from lungmm.odst import ODST, sparsemax  # noqa: E402
from lungmm.train import run  # noqa: E402
from make_synthetic import make  # noqa: E402


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    make(str(root / "data/synthetic"), n=90, ct_dim=256, wsi_dim=96)
    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    cfg["data"]["vectors"] = {"ct": {"file": "ct.npz", "dim": 256, "n_tokens": 8},
                              "wsi": {"file": "wsi.npz", "dim": 96, "n_tokens": 4}}
    cfg["model"].update(d_model=16, heads=2, layers=1)
    cfg["model"]["odst"] = cfg["model"]["fusion_odst"] = {"num_trees": 8, "depth": 3, "tree_dim": 1}
    cfg["train"].update(max_epochs=4, patience=3, n_folds=3, batch_size=32)
    return root, cfg


def test_sparsemax_is_distribution():
    p = sparsemax(torch.randn(7, 5, 3), dim=0)
    assert torch.allclose(p.sum(0), torch.ones(5, 3), atol=1e-5) and (p >= 0).all()


def test_odst_shape():
    assert ODST(10, 6, 3, 2)(torch.randn(4, 10)).shape == (4, 12)


def test_cox_loss_matches_manual():
    risk, time, event = torch.tensor([0.5, -0.2, 1.0]), torch.tensor([3.0, 1.0, 2.0]), torch.tensor([1.0, 1.0, 0.0])
    manual = -((0.5 - np.log(np.exp(0.5))) + (-0.2 - np.log(np.exp(-0.2) + np.exp(1.0) + np.exp(0.5)))) / 2
    assert cox_ph_loss(risk, time, event).item() == pytest.approx(manual, rel=1e-5)


def test_harrell_c_perfect_and_reversed():
    t, e = np.array([1.0, 2, 3, 4]), np.ones(4, int)
    assert harrell_c(t, e, np.array([4.0, 3, 2, 1])) == 1.0
    assert harrell_c(t, e, np.array([1.0, 2, 3, 4])) == 0.0


def test_missing_modality_is_ignored(setup):
    """Core NAIM property: values of MISSING tokens must not change the output."""
    root, cfg = setup
    rec = load_records(cfg["data"], root)
    tr, _, te, info = build_fold(rec, np.arange(60), np.arange(60, 90), cfg)
    for m in ("clinical", "ct"):
        net = build_unimodal(m, cfg, info).eval()
        batch = {k: v.clone() for k, v in te.t.items()}
        base = net(batch)
        # scramble the *values* that are flagged missing
        if m == "ct":
            miss = batch["ct_missing"]
            batch["ct"][miss] = torch.randn_like(batch["ct"][miss]) * 50
        else:
            batch["num"][batch["num_missing"]] = 99.0
        assert torch.allclose(net(batch), base, atol=1e-5), f"{m}: missing values leaked into output"


def test_whole_modality_missing_no_nan(setup):
    root, cfg = setup
    rec = load_records(cfg["data"], root)
    _, _, te, info = build_fold(rec, np.arange(60), np.arange(60, 90), cfg)
    masked = te.with_masked("ct", 1.0)
    assert masked.available("ct").sum() == 0
    net = build_unimodal("ct", cfg, info).eval()
    assert torch.isfinite(net({k: v for k, v in masked.t.items()})).all()


def test_masking_is_nested(setup):
    root, cfg = setup
    rec = load_records(cfg["data"], root)
    _, _, te, _ = build_fold(rec, np.arange(60), np.arange(60, 90), cfg)
    a, b = te.with_masked("ct", 0.5, 1), te.with_masked("ct", 0.75, 1)
    assert (~a.available("ct") <= ~b.available("ct")).all()


def test_folds_identical_across_calls(setup):
    root, cfg = setup
    rec = load_records(cfg["data"], root)
    p = root / "runs/folds.json"
    f1, f2 = make_folds(rec.event, 3, 0, p), make_folds(rec.event, 3, 99, p)  # 2nd call reads file
    assert all((a[1] == b[1]).all() for a, b in zip(f1, f2))


@pytest.mark.parametrize("mode", ["unimodal:clinical", "unimodal:wsi", "intermediate", "joint", "early", "frozen_odst", "late", "late_z"])
def test_every_mode_runs(setup, mode):
    root, cfg = setup
    res = run(cfg, mode, f"runs/{mode.replace(':', '_')}", masking=(mode == "intermediate"), root=root)
    assert np.isfinite(res["summary"]["c_index"]["mean"])
    if mode == "intermediate":
        assert set(res["masking"][0]) == {"clinical", "ct", "wsi"}


# ------------------------------------------------- missing-modality additions (thesis contribution)
from lungmm.missing import Imputer, batch_available, random_modality_dropout, resolve_vector_dims  # noqa: E402


def _test_batch(setup):
    root, cfg = setup
    rec = load_records(cfg["data"], root)
    _, _, te, info = build_fold(rec, np.arange(60), np.arange(60, 90), cfg)
    return te, {k: v.clone() for k, v in te.t.items()}


def test_modality_dropout_never_empties_a_patient_and_does_not_touch_input(setup):
    te, batch = _test_batch(setup)
    mods = ["clinical", "ct", "wsi"]
    before = {k: v.clone() for k, v in batch.items()}
    out = random_modality_dropout(batch, mods, 0.9, torch.Generator().manual_seed(0))
    assert all(torch.equal(batch[k], before[k]) for k in batch), "input batch was modified"
    had = torch.stack([batch_available(batch, m) for m in mods], 1)
    now = torch.stack([batch_available(out, m) for m in mods], 1)
    assert (now <= had).all(), "dropout must only remove, never add, modalities"
    assert (now.sum(1) >= 1).all() and (now.sum(1)[had.any(1)] >= 1).all(), "a patient lost every modality"
    assert (now.sum() < had.sum()), "p=0.9 should remove something"


def test_modality_dropout_zero_is_identity(setup):
    _, batch = _test_batch(setup)
    out = random_modality_dropout(batch, ["clinical", "ct", "wsi"], 0.0)
    assert all(torch.equal(out[k], batch[k]) for k in batch)


def test_imputer_removes_all_missing_flags(setup):
    te, _ = _test_batch(setup)
    imp = Imputer(te)
    ds = imp(te)
    for m in ("clinical", "ct", "wsi"):
        assert ds.available(m).all()
    assert not ds.t["num_missing"].any() and not ds.t["cat_missing"].any()
    assert torch.isfinite(ds.t["num"]).all()


def test_resolve_vector_dims_auto(setup):
    root, cfg = setup
    cfg2 = {**cfg, "data": {**cfg["data"], "vectors": {"ct": {"file": "ct.npz", "dim": "auto", "n_tokens": "auto"}}}}
    out = resolve_vector_dims(cfg2, root)
    assert out["data"]["vectors"]["ct"]["dim"] == 256 and 256 % out["data"]["vectors"]["ct"]["n_tokens"] == 0
    assert cfg2["data"]["vectors"]["ct"]["dim"] == "auto", "input config must not be modified"


def test_intermediate_with_modality_dropout_and_imputed_baseline_run(setup):
    root, cfg = setup
    cfg = {**cfg, "train": {**cfg["train"], "modality_dropout": {"clinical": 0.4, "ct": 0.3, "wsi": 0.3}}}
    r1 = run(cfg, "joint", "runs/inter_md", masking=True, root=root)
    r2 = run(cfg, "imputed", "runs/imputed", masking=True, root=root)
    for r in (r1, r2):
        assert np.isfinite(r["summary"]["c_index"]["mean"])
        assert set(r["masking"][0]) == {"clinical", "ct", "wsi"}


# ------------------------------------------- step 1: stats infrastructure + anti-dominance training
import json  # noqa: E402
import subprocess  # noqa: E402

from lungmm.fusion import MultimodalNet  # noqa: E402
from lungmm.masking_analysis import subset_scenarios  # noqa: E402


def test_forward_aux_matches_forward(setup):
    root, cfg = setup
    rec = load_records(cfg["data"], root)
    tr, _, te, info = build_fold(rec, np.arange(60), np.arange(60, 90), cfg)
    net = MultimodalNet({m: build_unimodal(m, cfg, info) for m in ("clinical", "ct")}, cfg["model"]["fusion_odst"]).eval()
    risk, aux = net.forward_aux(te.t)
    assert torch.allclose(risk, net(te.t), atol=1e-6) and set(aux) == {"clinical", "ct"}


def test_subset_scenarios_cover_all_subsets(setup):
    root, cfg = setup
    rec = load_records(cfg["data"], root)
    tr, _, te, info = build_fold(rec, np.arange(60), np.arange(60, 90), cfg)
    net = MultimodalNet({m: build_unimodal(m, cfg, info) for m in ("clinical", "ct")}, cfg["model"]["fusion_odst"]).eval()

    class P:
        def risk(self, ds):
            with torch.no_grad():
                return net(ds.t).numpy()

    out = subset_scenarios(P(), tr, te, ["clinical", "ct"])
    assert set(out["c"]) == {"clinical", "ct", "clinical+ct"} and out["n"] > 0


def test_repeats_aux_and_subsets_run_and_compare(setup):
    root, cfg = setup
    cfg = {**cfg, "modalities": ["clinical", "ct"],
           "train": {**cfg["train"], "aux_weight": 0.5, "modality_dropout": 0.3}}
    r1 = run(cfg, "joint", "runs/rep_aux", masking=True, root=root, repeats=2, subsets=True)
    assert len(r1["folds"]) == 2 * cfg["train"]["n_folds"] and len(r1["subsets"]) == len(r1["folds"])
    assert {f["rep"] for f in r1["folds"]} == {0, 1}
    cfg0 = {**cfg, "train": {**cfg["train"], "aux_weight": 0.0, "modality_dropout": 0.0}}
    run(cfg0, "joint", "runs/rep_plain", masking=True, root=root, repeats=2, subsets=True)
    script = ROOT / "scripts/compare_runs.py"
    out = subprocess.run([sys.executable, str(script), "--ref", "rep_plain", "--out", str(root / "cmp.md"),
                          str(root / "runs/rep_plain"), str(root / "runs/rep_aux")],
                         capture_output=True, text=True, check=True).stdout
    assert "rep_aux" in out and "Accuracy" in out and "Only these modalities" in out


def test_corrected_t_detects_a_large_consistent_difference():
    sys.path.insert(0, str(ROOT / "scripts"))
    from compare_runs import corrected_t
    a = np.array([0.70, 0.72, 0.71, 0.73, 0.70, 0.72])
    d, p = corrected_t(a, a - 0.10 + np.array([0.0, 0.01, -0.01, 0.0, 0.01, -0.01]),
                       np.full(6, 80), np.full(6, 20))
    assert d == pytest.approx(0.10, abs=1e-3) and p < 0.01
    _, p_same = corrected_t(a, a + np.array([0.02, -0.02, 0.01, -0.01, 0.03, -0.03]), np.full(6, 80), np.full(6, 20))
    assert p_same > 0.2


def test_classic_models_oracle_and_oracle_gap(setup, tmp_path):
    """ridge / rsf run on the same protocol (masking + subsets); '@' oracle trains on a modality subset; compare_runs adds the gap table."""
    import subprocess, sys
    root, cfg = setup
    for name, mode in (("ridge", "ridge"), ("rsf", "rsf"), ("ridge_wo_clinical", "ridge@ct+wsi")):
        r = run(cfg, mode, f"runs/{name}", masking=("@" not in mode), root=root, repeats=1, subsets=("@" not in mode))
        assert 0.3 < r["summary"]["c_index"]["mean"] < 1.0
        assert bool(r["masking"]) == ("@" not in mode)
    out = root / "runs/cmp.md"
    subprocess.run([sys.executable, str(ROOT / "scripts/compare_runs.py"), "--out", str(out),
                    str(root / "runs/ridge"), str(root / "runs/rsf"), str(root / "runs/ridge_wo_clinical")], check=True, cwd=root)
    assert "Oracle gap" in out.read_text()


def test_m3net2_trains_predicts_incomplete_patients_and_masking(setup):
    """M3Net2: combined path only on complete patients, per-path losses, incomplete patients scored by their own paths."""
    from lungmm.fusion import M3Net2Net
    root, cfg = setup
    cfg = {**cfg, "train": {**cfg["train"], "m3net_dim": 3, "max_epochs": 3}}
    r = run(cfg, "m3net2", "runs/m3net2", masking=True, root=root, repeats=1, subsets=True)
    assert 0.3 < r["summary"]["c_index"]["mean"] < 1.0
    assert r["masking"] and r["subsets"]
    from lungmm.missing import resolve_vector_dims
    c2 = resolve_vector_dims(cfg, root)
    rec = load_records(c2["data"], root)
    tr_idx, te_idx = make_folds(rec.event, 5, 42)[0]
    tr, va, te, info = build_fold(rec, tr_idx, te_idx, c2)
    mods = c2.get("modalities") or ["clinical", *c2["data"]["vectors"].keys()]
    net = M3Net2Net({m: build_unimodal(m, c2, info) for m in mods}, dim=3)
    b = next(iter(torch.utils.data.DataLoader(tr, batch_size=len(tr))))
    risk, paths, avail = net.parts(b)
    assert risk.shape == (len(tr),) and set(paths) == set(mods)
    assert torch.isfinite(net.loss(b)) and net.loss(b).requires_grad


# ------------------------------------------- fusion definitions as in the published paper
from lungmm.fusion import build_early  # noqa: E402
from lungmm.train import LateEnsemble  # noqa: E402


def _fold(setup):
    root, cfg = setup
    rec = load_records(cfg["data"], root)
    tr, _, te, info = build_fold(rec, np.arange(60), np.arange(60, 90), cfg)
    return cfg, tr, te, info


def test_early_fusion_is_one_encoder_over_all_tokens_and_respects_missingness(setup):
    cfg, tr, te, info = _fold(setup)
    mods = ["clinical", "ct", "wsi"]
    net = build_early(mods, cfg, info).eval()
    sizes = [build_unimodal(m, cfg, info).naim.tokenizer(te.t)[0].shape[1] for m in mods]
    assert net.naim.tokenizer(te.t)[0].shape[1] == sum(sizes)  # one joint token sequence
    b = {k: v.clone() for k, v in te.t.items()}
    b["ct_missing"][:] = True  # whole CT absent for everybody
    b2 = {k: v.clone() for k, v in b.items()}
    b2["ct"] = torch.randn_like(b2["ct"]) * 100  # garbage under the mask must not matter
    with torch.no_grad():
        r1, r2 = net(b), net(b2)
    assert torch.isfinite(r1).all() and torch.allclose(r1, r2, atol=1e-5)


def test_intermediate_is_frozen_encoders_plus_fc_third_head(setup):
    cfg, tr, te, info = _fold(setup)
    enc = {m: build_unimodal(m, cfg, info) for m in ("clinical", "ct", "wsi")}
    latent = sum(e.latent_dim for e in enc.values())
    net = MultimodalNet(enc, cfg["model"]["fusion_odst"], freeze_encoders=True, head="fc_odst")
    assert net.down.out_features == latent // 3 and net.fusion.in_features == latent // 3
    assert not any(p.requires_grad for p in net.encoders.parameters())
    assert all(p.requires_grad for p in list(net.down.parameters()) + list(net.fusion.parameters()))
    net.train()
    assert not net.encoders.training  # frozen encoders stay in eval mode
    assert torch.isfinite(net(te.t)).all()


def test_late_rank_scores_are_percentiles(setup):
    cfg, tr, te, info = _fold(setup)
    nets = {m: build_unimodal(m, cfg, info) for m in ("clinical", "ct")}
    out = LateEnsemble(nets, tr, "cpu", aggregate="rank").risk(te)
    assert ((out >= 0) & (out <= 1)).all()


def test_same_family_oracle_gap_section(setup):
    root, cfg = setup
    run(cfg, "intermediate", "runs/fam", masking=True, root=root)
    cfg_wo = {**cfg, "modalities": ["clinical", "ct"]}  # same architecture, trained without WSI
    run(cfg_wo, "intermediate", "runs/fam_wo_wsi", masking=False, root=root)
    out = subprocess.run([sys.executable, str(ROOT / "scripts/compare_runs.py"), "--ref", "fam", "--out", str(root / "cmp2.md"),
                          str(root / "runs/fam"), str(root / "runs/fam_wo_wsi")],
                         capture_output=True, text=True, check=True).stdout
    assert "2c. SAME-FAMILY" in out and "| fam | wsi |" in out