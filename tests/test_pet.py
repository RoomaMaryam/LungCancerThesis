"""Phantom test of scripts/extract_pet_features.py: synthetic PET/CT DICOM with a KNOWN tumour SUV and volume."""
import datetime as dt
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

pydicom = pytest.importorskip("pydicom")
pytest.importorskip("SimpleITK")
from pydicom.dataset import FileDataset, FileMetaDataset  # noqa: E402
from pydicom.uid import ExplicitVRLittleEndian, generate_uid  # noqa: E402

spec = importlib.util.spec_from_file_location("pet", Path(__file__).parents[1] / "scripts" / "extract_pet_features.py")
pet = importlib.util.module_from_spec(spec)
sys.modules["pet"] = pet
spec.loader.exec_module(pet)


def write_series(folder, arr, modality, spacing, origin_z, for_uid, rescale=(1.0, 0.0), extra=None, dz=None):
    folder.mkdir(parents=True)
    suid = generate_uid()
    for k in range(arr.shape[0]):
        m = FileMetaDataset()
        m.TransferSyntaxUID = ExplicitVRLittleEndian
        m.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.128"
        m.MediaStorageSOPInstanceUID = generate_uid()
        ds = FileDataset(str(folder / f"{k:04d}.dcm"), {}, file_meta=m, preamble=b"\0" * 128)
        ds.Modality, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = modality, suid, for_uid
        ds.SeriesDescription = "PET AC" if modality == "PT" else "CT chest"
        ds.Rows, ds.Columns = arr.shape[1:]
        ds.PixelSpacing = [spacing[1], spacing[0]]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [-100.0, -100.0, origin_z + k * dz]
        ds.SliceThickness = dz
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.RescaleSlope, ds.RescaleIntercept = rescale
        raw = np.round((arr[k] - rescale[1]) / rescale[0]).astype(np.int16)
        ds.PixelData = raw.tobytes()
        for kk, v in (extra or {}).items():
            setattr(ds, kk, v)
        ds.save_as(str(folder / f"{k:04d}.dcm"))


def phantom(tmp, tumour_suv=8.0, with_airway=False):
    zs, ny, nx = 60, 64, 64
    # CT grid 2x finer in-plane than PET; both cover the same space (x,y: -100..; z origin 0)
    cz, cy, cx = np.mgrid[0:zs, 0:128, 0:128]
    ct = np.full((zs, 128, 128), -1000.0)
    body = ((cy - 50) / 38.0) ** 2 + ((cx - 64) / 55.0) ** 2 <= 1
    ct[body] = 0.0
    lungs = (((cy - 50) / 28.0) ** 2 + ((cx - 40) / 20.0) ** 2 <= 1) | (((cy - 50) / 28.0) ** 2 + ((cx - 90) / 20.0) ** 2 <= 1)
    lungs &= (cz > 8) & (cz < 52)
    ct[lungs] = -800.0
    if with_airway:                      # body ends at slice 56 (neck); trachea (r = 5 px = 10 mm) runs from lungs to outside
        ct[56:] = -1000.0
        ct[(cz >= 40) & (cz < 56) & ((cy - 50) ** 2 + (cx - 65) ** 2 <= 25)] = -1000.0
    tum = (9 * (cz - 30) ** 2 + 4 * (cy - 50) ** 2 + 4 * (cx - 90) ** 2) <= 64   # solid 8 mm-radius nodule in the right lung
    ct[tum] = 30.0
    # CT table: closed shell (HU 300) filled with foam (HU -900) under the patient, as long as the whole scan, bigger than one lung
    tbl = (cy >= 92) & (cy <= 126) & (cx >= 30) & (cx <= 100)
    ct[tbl] = 300.0
    ct[(cy >= 93) & (cy <= 125) & (cx >= 31) & (cx <= 99)] = -900.0
    # PET: 4 mm grid (CT 2 mm in-plane) -> true SUV
    py, px = np.mgrid[0:ny, 0:nx]
    suv = np.zeros((zs, ny, nx), np.float32)
    ctm = ct[:, ::2, ::2]
    suv[body[:, ::2, ::2]] = 1.0       # uptake only inside the patient, none in the table
    lg = lungs[:, ::2, ::2]
    suv[lg] = 0.4
    t = tum[:, ::2, ::2]
    suv[t] = tumour_suv
    # convert SUV -> Bq/mL with known weight/dose/time
    w_kg, dose, half = 70.0, 370e6, 6588.0
    inj = dt.datetime(2010, 1, 1, 9, 0, 0)
    scan = inj + dt.timedelta(minutes=60)
    dose_scan = dose * 0.5 ** (3600 / half)
    bq = suv * dose_scan / (w_kg * 1000.0)
    extra = dict(Units="BQML", PatientWeight=w_kg, DecayCorrection="START", SeriesDate="20100101", SeriesTime="100000",
                 AcquisitionDate="20100101", AcquisitionTime=scan.strftime("%H%M%S"), StudyDate="20100101",
                 Manufacturer="TEST")
    rp = pydicom.Dataset()
    rp.RadionuclideTotalDose, rp.RadionuclideHalfLife, rp.RadiopharmaceuticalStartTime = dose, half, "090000"
    extra["RadiopharmaceuticalInformationSequence"] = [rp]
    uid = generate_uid()
    pet_dir, ct_dir = tmp / "p" / "s" / "pet", tmp / "p" / "s" / "ct"
    write_series(pet_dir, bq, "PT", (4.0, 4.0), 0.0, uid, rescale=(bq.max() / 20000, 0.0), extra=extra, dz=3.0)
    write_series(ct_dir, ct, "CT", (2.0, 2.0), 0.0, uid, rescale=(1.0, 0.0), dz=3.0)
    return pet_dir, ct_dir, int(t.sum())


def test_phantom_recovers_suv_and_volume(tmp_path):
    pet_dir, ct_dir, n_tum_vox = phantom(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    pid, f, err, _ = pet.process(("P1", str(pet_dir), None, out, 0.0, False))
    assert err is None, err
    assert f["suv_max"] == pytest.approx(8.0, rel=0.03)            # SUV calibration (weight/dose/decay) is right
    assert 0.3 < f["lung_suv_median"] < 0.5                        # lung background found
    vox_ml = 4 * 4 * 3 / 1000.0
    assert f["mtv_2_5_ml"] == pytest.approx(n_tum_vox * vox_ml, rel=0.35)
    assert f["n_hot_2_5"] == 1 and f["tbr"] > 15
    pet.assemble(out)
    z = np.load(out / "pet.npz")
    assert z["feats"].shape == (1, len(pet.FEATURES)) and np.isfinite(z["feats"]).all()


def test_no_ct_in_same_frame_fails_cleanly(tmp_path):
    pet_dir, ct_dir, _ = phantom(tmp_path)
    import shutil
    shutil.rmtree(ct_dir)
    pid, f, err, _ = pet.process(("P1", str(pet_dir), None, tmp_path, 0.0, False))
    assert f is None and "FrameOfReferenceUID" in err


def test_head_included_trachea_connects_lungs_to_outside(tmp_path):
    """Scan that includes the neck: an air tube joins the lungs to the outside air (old 3D rule lost the lungs)."""
    import SimpleITK  # noqa: F401
    pet_dir, ct_dir, n = phantom(tmp_path, with_airway=True)
    out = tmp_path / "out"
    out.mkdir()
    pid, f, err, _ = pet.process(("P1", str(pet_dir), None, out, 0.0, False))
    assert err is None, err
    assert f["suv_max"] == pytest.approx(8.0, rel=0.03) and 0.3 < f["lung_suv_median"] < 0.5


def test_hot_spot_at_volume_edge_does_not_crash():
    suv = np.full((12, 20, 20), 0.4, np.float32)
    suv[-1, -1, -1] = 9.0
    mask = np.ones(suv.shape, bool)
    f, les, imax = pet.features(suv, mask, (3.0, 4.0, 4.0), np.arange(12) * 3.0)
    assert f["suv_max"] == 9.0