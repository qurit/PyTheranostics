"""Unit tests for IBSI-SUV conversion in pytheranostics.dicomtools.suv.

Headers are built in memory; the one end-to-end test writes a small synthetic
series to a temporary folder. The full validation against the IBSI-SUV
reference objects is in ``test_suv_ibsi_validation.py``.
"""

import math
from datetime import datetime

import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from pytheranostics.dicomtools.suv import pet_to_suv, suv_scale_factor

F18_HALF_LIFE_S = 6586.2
DOSE_BQ = 370e6
WEIGHT_KG = 75.0
LAM = math.log(2) / F18_HALF_LIFE_S
PET_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.128"


def _make_ds(**overrides) -> Dataset:
    """Return a minimal PET slice header: F-18, 370 MBq at 10:00, scan at 11:00."""
    rp = Dataset()
    rp.RadionuclideTotalDose = str(DOSE_BQ)
    rp.RadionuclideHalfLife = str(F18_HALF_LIFE_S)
    rp.RadiopharmaceuticalStartDateTime = "20250101100000"

    ds = Dataset()
    ds.Modality = "PT"
    ds.Manufacturer = "SYNTHETIC"
    ds.SeriesDate = "20250101"
    ds.SeriesTime = "110000"
    ds.AcquisitionDate = "20250101"
    ds.AcquisitionTime = "110000"
    ds.FrameReferenceTime = "0"
    ds.ActualFrameDuration = "300000"
    ds.PatientWeight = str(WEIGHT_KG)
    ds.PatientSize = "1.75"
    ds.PatientSex = "M"
    ds.Units = "BQML"
    ds.DecayCorrection = "START"
    ds.RadiopharmaceuticalInformationSequence = Sequence([rp])

    for keyword, value in overrides.items():
        if value is None:
            if keyword in ds:
                delattr(ds, keyword)
            elif keyword in rp:
                delattr(rp, keyword)
        elif keyword in ("RadionuclideTotalDose", "RadionuclideHalfLife") or (
            keyword.startswith("Radiopharmaceutical")
            and keyword != "RadiopharmaceuticalInformationSequence"
        ):
            setattr(rp, keyword, value)
        else:
            setattr(ds, keyword, value)
    return ds


def _start_factor(uptake_s: float) -> float:
    """Expected SUVbw factor for DC=START with the given uptake time."""
    return WEIGHT_KG * 1000.0 / (DOSE_BQ * math.exp(-LAM * uptake_s))


@pytest.mark.smoke
def test_dc_admin_factor_is_weight_over_dose():
    factor, method = suv_scale_factor(_make_ds(DecayCorrection="ADMIN"))
    assert factor == pytest.approx(WEIGHT_KG * 1000.0 / DOSE_BQ)
    assert method == "BQML/DC=ADMIN"


def test_dc_start_uses_acquisition_time_when_frame_reference_time_is_zero():
    factor, method = suv_scale_factor(_make_ds())
    assert factor == pytest.approx(_start_factor(3600.0))
    assert method == "BQML/DC=START"


def test_dose_in_mbq_is_detected():
    factor, _ = suv_scale_factor(_make_ds(RadionuclideTotalDose="370"))
    assert factor == pytest.approx(_start_factor(3600.0))


def test_weight_in_grams_is_detected():
    factor, _ = suv_scale_factor(_make_ds(PatientWeight="75000"))
    assert factor == pytest.approx(_start_factor(3600.0))


def test_start_time_only_crossing_midnight():
    ds = _make_ds(
        RadiopharmaceuticalStartDateTime=None,
        RadiopharmaceuticalStartTime="233000",
        SeriesDate="20250102",
        SeriesTime="003000",
        AcquisitionDate="20250102",
        AcquisitionTime="003000",
    )
    factor, _ = suv_scale_factor(ds)
    assert factor == pytest.approx(_start_factor(3600.0))


def test_option4_back_computes_reference_time():
    # Acquisition at 11:10 with FrameReferenceTime 15 min: reference time is
    # AcquisitionTime + Tave - FRT.
    ds = _make_ds(
        Manufacturer="SIEMENS",
        SeriesTime="113000",
        AcquisitionTime="111000",
        FrameReferenceTime="900000",
        ActualFrameDuration="600000",
    )
    t = 600.0
    t_ave = math.log(LAM * t / (1 - math.exp(-LAM * t))) / LAM
    uptake = (
        (datetime(2025, 1, 1, 11, 10) - datetime(2025, 1, 1, 10, 0)).total_seconds()
        + t_ave
        - 900.0
    )
    factor, _ = suv_scale_factor(ds)
    assert factor == pytest.approx(_start_factor(uptake))


def test_ge_without_private_tag_does_not_need_frame_duration():
    ds = _make_ds(
        Manufacturer="GE MEDICAL SYSTEMS",
        AcquisitionTime="111000",
        FrameReferenceTime="600000",
        ActualFrameDuration=None,
    )
    factor, _ = suv_scale_factor(ds)
    assert factor == pytest.approx(_start_factor(3600.0))


def test_siemens_private_reference_time_takes_priority():
    ds = _make_ds(SeriesTime="120000", AcquisitionTime="120000")
    ds.add_new((0x0071, 0x1022), "DT", "20250101110000")
    factor, _ = suv_scale_factor(ds)
    assert factor == pytest.approx(_start_factor(3600.0))


def test_dc_none_applies_in_frame_and_uptake_decay():
    factor, method = suv_scale_factor(_make_ds(DecayCorrection="NONE"))
    t = 300.0
    expected = (
        WEIGHT_KG
        * 1000.0
        / DOSE_BQ
        * (LAM * t / (1 - math.exp(-LAM * t)))
        * math.exp(LAM * 3600.0)
    )
    assert factor == pytest.approx(expected)
    assert method == "BQML/DC=NONE"


def test_gml_bw_is_already_suv():
    factor, method = suv_scale_factor(_make_ds(Units="GML", SUVType="BW"))
    assert factor == 1.0
    assert method == "GML/BW"


def test_gml_ibw_is_converted_to_bw():
    factor, _ = suv_scale_factor(_make_ds(Units="GML", SUVType="IBW"))
    ibw_male_175cm = 48.0 + 1.06 * (175.0 - 152.0)
    assert factor == pytest.approx(WEIGHT_KG / ibw_male_175cm)


def test_gml_sex_o_uses_mean_of_male_and_female():
    factor, _ = suv_scale_factor(_make_ds(Units="GML", SUVType="IBW", PatientSex="O"))
    ibw = 0.5 * ((48.0 + 1.06 * 23.0) + (45.5 + 0.91 * 23.0))
    assert factor == pytest.approx(WEIGHT_KG / ibw)


def test_philips_suv_scale_factor():
    ds = _make_ds(Units="CNTS")
    ds.add_new((0x7053, 0x1000), "DS", "0.000123")
    factor, method = suv_scale_factor(ds)
    assert factor == pytest.approx(0.000123)
    assert method == "CNTS/SUV_SF"


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"PatientWeight": None}, "PatientWeight"),
        ({"PatientWeight": "0"}, "PatientWeight"),
        ({"RadionuclideTotalDose": None}, "RadionuclideTotalDose"),
        ({"RadionuclideTotalDose": "-370"}, "not positive"),
        ({"RadionuclideHalfLife": None}, "RadionuclideHalfLife"),
        ({"Units": "PROPCNTS"}, "not supported"),
        ({"Units": "CNTS"}, "Philips"),
        ({"RadiopharmaceuticalStartDateTime": None}, "Neither"),
        ({"RadiopharmaceuticalStartDateTime": "19600101100000"}, "anonymized"),
        ({"Units": "GML", "SUVType": "IBW", "PatientSex": None}, "PatientSex"),
        ({"Units": "GML", "SUVType": "IBW", "PatientSize": "0"}, "PatientSize"),
        ({"DecayCorrection": "NONE", "ActualFrameDuration": None}, "FrameDuration"),
        (
            {
                "Manufacturer": "SIEMENS",
                "FrameReferenceTime": "900000",
                "ActualFrameDuration": None,
            },
            "ActualFrameDuration",
        ),
    ],
)
def test_invalid_headers_raise_value_error(overrides, message):
    with pytest.raises(ValueError, match=message):
        suv_scale_factor(_make_ds(**overrides))


def test_long_half_life_with_start_time_only_raises():
    ds = _make_ds(
        RadiopharmaceuticalStartDateTime=None,
        RadiopharmaceuticalStartTime="100000",
        RadionuclideHalfLife="282276",  # Zr-89
    )
    with pytest.raises(ValueError, match="24 h"):
        suv_scale_factor(ds)


def _write_synthetic_series(folder, n_slices=3, pixel_value=1000, slope=0.5):
    """Write a tiny synthetic PET series (not patient data) to ``folder``."""
    series_uid = generate_uid()
    for k in range(n_slices):
        ds = _make_ds(DecayCorrection="ADMIN")
        ds.SOPClassUID = PET_SOP_CLASS_UID
        ds.SOPInstanceUID = generate_uid()
        ds.StudyInstanceUID = "1.2.3"
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = "1.2.3.4"
        ds.InstanceNumber = k + 1
        ds.ImagePositionPatient = [0.0, 0.0, 4.0 * k]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.PixelSpacing = [4.0, 4.0]
        ds.SliceThickness = "4.0"
        ds.Rows = ds.Columns = 4
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.RescaleSlope = str(slope)
        ds.RescaleIntercept = "0"
        ds.PixelData = np.full((4, 4), pixel_value, dtype=np.uint16).tobytes()

        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = ds.SOPClassUID
        meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.file_meta = meta
        pydicom.dcmwrite(folder / f"slice_{k:03d}.dcm", ds, enforce_file_format=True)


def test_pet_to_suv_end_to_end(tmp_path):
    series = tmp_path / "PT"
    series.mkdir()
    _write_synthetic_series(series)

    result = pet_to_suv(series, output_path=tmp_path / "out" / "suv.nii.gz")

    expected_suv = 1000 * 0.5 * WEIGHT_KG * 1000.0 / DOSE_BQ
    array = pytest.importorskip("SimpleITK").GetArrayFromImage(result.image)
    assert array.shape == (3, 4, 4)
    assert np.allclose(array, expected_suv, rtol=1e-5)
    assert result.image.GetSpacing() == pytest.approx((4.0, 4.0, 4.0))
    assert result.method == "BQML/DC=ADMIN"
    assert (tmp_path / "out" / "suv.nii.gz").is_file()
