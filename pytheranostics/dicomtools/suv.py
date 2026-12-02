"""Convert PET DICOM series to SUV following the IBSI-SUV manual.

This module computes body-weight SUV (SUVbw) images from PET DICOM data. It
implements the rules of the Image Biomarker Standardisation Initiative SUV
manual (Vácha et al.) and is validated against the IBSI-SUV digital reference
objects (DROs) published in the ``oncoray/suv_computation`` repository.

Supported input
---------------
* Classic PET Image Storage (one file per slice) and Enhanced PET Image
  Storage (single multi-frame file).
* Units ``BQML``, ``CNTS`` (Philips SUV or activity scale factor), ``GML``
  (SUVbw, SUVlbm, SUVlbmJames128, SUVlbmJanma, SUVibw) and ``CM2ML`` (SUVbsa).
  Images already stored in another SUV normalisation are converted back to
  SUVbw.
* Decay correction ``START``, ``ADMIN`` and ``NONE``.
* Reference time from the GE private tag ``(0009,100D)``, the Siemens private
  tag ``(0071,1022)``, back-computation from Frame Reference Time
  (QIBA Option 4), Acquisition Time, or Series Time.
* Administration time from Radiopharmaceutical Start DateTime ``(0018,1078)``
  or Radiopharmaceutical Start Time ``(0018,1072)``, including uptake periods
  that cross midnight, anonymised acquisition dates and multi-day uptake for
  long-lived tracers such as Zr-89.

Inputs that make SUV computation impossible raise ``ValueError`` with a
message naming the missing or invalid DICOM attribute.

Examples
--------
>>> from pytheranostics.dicomtools import pet_to_suv
>>> result = pet_to_suv("path/to/PT_series", output_path="suv.nii.gz")
>>> result.method
'BQML/DC=START'
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pydicom
import SimpleITK as sitk

ENHANCED_PET_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.130"

_SECONDS_PER_DAY = 86400.0

# DICOM tags used below, named for readability.
_TAG_GE_SCAN_DATETIME = (0x0009, 0x100D)
_TAG_SIEMENS_DECAY_CORR_DATETIME = (0x0071, 0x1022)
_TAG_PHILIPS_SUV_SCALE = (0x7053, 0x1000)
_TAG_PHILIPS_ACTIVITY_SCALE = (0x7053, 0x1009)
_TAG_RP_START_TIME = (0x0018, 0x1072)
_TAG_RP_START_DATETIME = (0x0018, 0x1078)
_TAG_TOTAL_DOSE = (0x0018, 0x1074)
_TAG_HALF_LIFE = (0x0018, 0x1075)
_TAG_ACTUAL_FRAME_DURATION = (0x0018, 0x1242)
_TAG_FRAME_REFERENCE_TIME = (0x0054, 0x1300)
_TAG_DECAY_CORRECTED = (0x0018, 0x9758)
_TAG_DECAY_CORRECTION_DATETIME = (0x0018, 0x9701)

PathLike = Union[str, Path]


@dataclass
class SUVResult:
    """Result of a PET to SUV conversion.

    Attributes
    ----------
    image : SimpleITK.Image
        Float32 SUVbw image with the geometry of the source PET series.
    method : str
        Short label of the conversion path taken, for example
        ``"BQML/DC=START"`` or ``"Enhanced PET"``.
    """

    image: sitk.Image
    method: str


# ---------------------------------------------------------------------------
# Date and time helpers
# ---------------------------------------------------------------------------


def _parse_dicom_datetime(date_str: str, time_str: str) -> datetime:
    """Combine a DICOM DA and TM value into a datetime (fractions dropped)."""
    date_str = str(date_str).strip()
    time_str = str(time_str).strip().split(".")[0]
    return datetime.strptime(date_str + time_str, "%Y%m%d%H%M%S")


def _parse_dicom_dt_string(dt_str: str) -> datetime:
    """Parse a DICOM DT value, ignoring fractions and UTC offset."""
    dt_str = str(dt_str).strip()
    for sep in ("+", "-"):
        if sep in dt_str[8:]:
            dt_str = dt_str[: dt_str.index(sep, 8)]
    dt_str = dt_str.split(".")[0]
    return datetime.strptime(dt_str, "%Y%m%d%H%M%S")


def _is_anonymized_date(dt: datetime) -> bool:
    """Return True for placeholder dates used by anonymisers (year < 1970)."""
    return dt.year < 1970


def _tag_value(ds: Any, tag: Tuple[int, int]) -> Any:
    """Return the value of ``tag`` in ``ds``, or None if absent or empty."""
    elem = ds.get(tag)
    if elem is None or elem.value is None or elem.value == "":
        return None
    return elem.value


def _get_administration_datetime(
    rp_item: Any, series_date_str: str, half_life_s: float
) -> datetime:
    """Return the administration datetime.

    Radiopharmaceutical Start DateTime ``(0018,1078)`` is preferred. If only
    Radiopharmaceutical Start Time ``(0018,1072)`` is present, it is combined
    with the series date.

    Raises
    ------
    ValueError
        If neither tag is present, if ``(0018,1078)`` holds an anonymised
        placeholder date, or if only the time is present for a tracer with a
        half-life above 24 h (the uptake period cannot be resolved).
    """
    raw = _tag_value(rp_item, _TAG_RP_START_DATETIME)
    if raw is not None and str(raw).strip():
        dt = _parse_dicom_dt_string(raw)
        if _is_anonymized_date(dt):
            raise ValueError(
                f"RadiopharmaceuticalStartDateTime (0018,1078) = '{raw}' appears "
                "to be an anonymized placeholder (year < 1970). Cannot compute SUV."
            )
        return dt

    start_time = _tag_value(rp_item, _TAG_RP_START_TIME)
    if start_time is None:
        raise ValueError(
            "Neither RadiopharmaceuticalStartDateTime (0018,1078) nor "
            "RadiopharmaceuticalStartTime (0018,1072) found. Cannot compute SUV."
        )

    if half_life_s > _SECONDS_PER_DAY:
        raise ValueError(
            f"RadionuclideHalfLife = {half_life_s:.0f} s (> 24 h). "
            "RadiopharmaceuticalStartDateTime (0018,1078) is required for tracers "
            "with half-life > 24 h to resolve multi-day uptake intervals, but only "
            "RadiopharmaceuticalStartTime (0018,1072) is present. Cannot compute SUV."
        )

    return _parse_dicom_datetime(series_date_str, start_time)


def _correct_admin_datetime(
    admin_dt: datetime, ref_dt: datetime, rp_item: Any
) -> datetime:
    """Move the administration datetime so that it precedes the reference time.

    * Less than 24 h after the reference: the uptake crossed midnight, so one
      day is subtracted.
    * 24 h or more after the reference: the dates disagree (anonymisation or
      multi-day uptake). The full Radiopharmaceutical Start DateTime is used
      when present, otherwise whole days are subtracted.
    """
    diff = (admin_dt - ref_dt).total_seconds()
    if diff <= 0:
        return admin_dt

    if diff < _SECONDS_PER_DAY:
        return admin_dt - timedelta(days=1)

    raw = _tag_value(rp_item, _TAG_RP_START_DATETIME)
    if raw is not None and str(raw).strip():
        return _parse_dicom_dt_string(raw)

    while admin_dt > ref_dt:
        admin_dt -= timedelta(days=1)
    return admin_dt


def _decay_constant(half_life_s: float) -> float:
    return math.log(2) / half_life_s


def _frame_decay_factor(lam: float, duration_s: float) -> float:
    """Return the in-frame decay factor lambda*T / (1 - exp(-lambda*T))."""
    return lam * duration_s / (1.0 - math.exp(-lam * duration_s))


def _average_decay_time(lam: float, duration_s: float) -> float:
    """Return Tave, the time within a frame at which the mean activity occurs."""
    if duration_s <= 0:
        return 0.0
    return (1.0 / lam) * math.log(_frame_decay_factor(lam, duration_s))


# ---------------------------------------------------------------------------
# Reference time for DC=START (classic PET)
# ---------------------------------------------------------------------------


def _compute_reference_time_option4(
    acq_date: str, acq_time: str, frt_ms: float, fd_ms: float, half_life_s: float
) -> datetime:
    """Back-compute the decay reference time (IBSI Option B / QIBA Option 4)."""
    lam = _decay_constant(half_life_s)
    t_ave = _average_decay_time(lam, fd_ms / 1000.0)
    tacq = _parse_dicom_datetime(acq_date, acq_time)
    return tacq + timedelta(seconds=(t_ave - frt_ms / 1000.0))


def _is_ge(ds: Any) -> bool:
    return "GE" in str(getattr(ds, "Manufacturer", "")).upper()


def _get_reference_time_start(first_ds: Any, half_life_s: float) -> datetime:
    """Return the decay-correction reference time for DC=START.

    Priority: GE private tag, Siemens private tag, Option 4 back-computation
    (Frame Reference Time > 0), Acquisition Time (Frame Reference Time = 0),
    Series Time.
    """
    raw = _tag_value(first_ds, _TAG_GE_SCAN_DATETIME)
    if raw is not None and str(raw).strip():
        return _parse_dicom_dt_string(raw)

    raw = _tag_value(first_ds, _TAG_SIEMENS_DECAY_CORR_DATETIME)
    if raw is not None and str(raw).strip():
        return _parse_dicom_dt_string(raw)

    frt_raw = _tag_value(first_ds, _TAG_FRAME_REFERENCE_TIME)
    fd_raw = _tag_value(first_ds, _TAG_ACTUAL_FRAME_DURATION)
    acq_date_raw = _tag_value(first_ds, (0x0008, 0x0022))
    acq_time_raw = _tag_value(first_ds, (0x0008, 0x0032))
    has_acq = acq_date_raw is not None and acq_time_raw is not None
    frt_ms = float(frt_raw) if frt_raw is not None else 0.0

    if frt_raw is not None and has_acq and frt_ms > 0.0:
        acq_date_str = str(acq_date_raw).strip()
        acq_time_str = str(acq_time_raw).strip().split(".")[0]

        # Anonymised AcquisitionDate (e.g. 19600101): take the date from
        # Radiopharmaceutical Start DateTime instead, to avoid a decades-long
        # decay interval.
        if _is_anonymized_date(_parse_dicom_datetime(acq_date_str, acq_time_str)):
            rp_seq = first_ds.get((0x0054, 0x0016))
            rp_item = rp_seq.value[0] if rp_seq is not None and rp_seq.value else None
            rp_raw = _tag_value(rp_item, _TAG_RP_START_DATETIME) if rp_item else None
            if rp_raw and not _is_anonymized_date(_parse_dicom_dt_string(rp_raw)):
                acq_date_str = str(rp_raw).strip()[:8]

        # GE without its private tag: tref = AcquisitionTime - FRT (no Tave
        # term). This does not need the frame duration.
        if _is_ge(first_ds):
            tacq = _parse_dicom_datetime(acq_date_str, acq_time_str)
            return tacq - timedelta(seconds=frt_ms / 1000.0)

        if fd_raw is None:
            raise ValueError(
                "ActualFrameDuration (0018,1242) is absent or empty, but it is "
                "required to back-compute the decay reference time from "
                "FrameReferenceTime (0054,1300) for a non-GE scanner. "
                "Cannot compute SUV."
            )

        return _compute_reference_time_option4(
            acq_date_str, acq_time_str, frt_ms, float(fd_raw), half_life_s
        )

    if has_acq and frt_raw is not None and frt_ms == 0.0:
        return _parse_dicom_datetime(acq_date_raw, acq_time_raw)

    warnings.warn(
        "No vendor reference time, FrameReferenceTime or AcquisitionTime "
        "available; using SeriesDate/SeriesTime as the decay reference time.",
        stacklevel=3,
    )
    return _parse_dicom_datetime(
        first_ds[0x0008, 0x0021].value, first_ds[0x0008, 0x0031].value
    )


# ---------------------------------------------------------------------------
# Patient and dose information
# ---------------------------------------------------------------------------


def _get_weight_kg(ds: Any) -> float:
    raw = _tag_value(ds, (0x0010, 0x1030))
    if raw is None:
        raise ValueError("PatientWeight (0010,1030) is absent. Cannot compute SUV.")
    w_kg = float(raw)
    if w_kg <= 0.0:
        raise ValueError(f"PatientWeight (0010,1030) is {w_kg}. Cannot compute SUV.")
    if w_kg > 1000:  # stored in grams
        w_kg /= 1000.0
    return w_kg


def _get_half_life_s(rp_item: Any) -> float:
    raw = _tag_value(rp_item, _TAG_HALF_LIFE)
    if raw is None:
        raise ValueError(
            "RadionuclideHalfLife (0018,1075) is absent or empty. Cannot compute SUV."
        )
    half_life_s = float(raw)
    if half_life_s <= 0.0:
        raise ValueError(
            f"RadionuclideHalfLife (0018,1075) is {half_life_s}. Cannot compute SUV."
        )
    return half_life_s


def _get_dose_bq(rp_item: Any) -> float:
    raw = _tag_value(rp_item, _TAG_TOTAL_DOSE)
    if raw is None:
        raise ValueError(
            "RadionuclideTotalDose (0018,1074) is absent. Cannot compute SUV."
        )
    dose = float(raw)
    if dose <= 0:
        raise ValueError(
            f"RadionuclideTotalDose = {dose} is not positive. Cannot compute SUV."
        )
    # Values below 1e4 can only be MBq for a clinical PET dose.
    return dose * 1e6 if dose < 1e4 else dose


def _get_rp_item(ds: Any) -> Any:
    seq = ds.get((0x0054, 0x0016))
    if seq is None or not seq.value:
        raise ValueError(
            "RadiopharmaceuticalInformationSequence (0054,0016) is absent or "
            "empty. Cannot compute SUV."
        )
    return seq.value[0]


def _get_height_cm(ds: Any) -> float:
    raw = _tag_value(ds, (0x0010, 0x1020))
    if raw is None:
        raise ValueError(
            "PatientSize (0010,1020) is absent. Cannot compute "
            "height-dependent normalisation."
        )
    size_m = float(raw)
    if size_m <= 0.0:
        raise ValueError(
            f"PatientSize (0010,1020) is {size_m}. Cannot compute "
            "height-dependent normalisation."
        )
    return size_m * 100.0


def _get_sex(ds: Any) -> str:
    raw = _tag_value(ds, (0x0010, 0x0040))
    if raw is None:
        raise ValueError(
            "PatientSex (0010,0040) is absent. Cannot compute LBM/IBW normalisation."
        )
    sex = str(raw).strip().upper()
    if sex not in ("M", "F", "O"):
        raise ValueError(
            f"PatientSex (0010,0040) = '{sex}' is not a recognised value (M/F/O). "
            "Cannot compute LBM/IBW normalisation."
        )
    return sex


# Body-size formulas. Sex "O" uses the mean of the male and female values.


def _lbm_james128(w_kg: float, h_cm: float, sex: str) -> float:
    if sex == "M":
        return 1.10 * w_kg - 128.0 * (w_kg / h_cm) ** 2
    if sex == "F":
        return 1.07 * w_kg - 148.0 * (w_kg / h_cm) ** 2
    return 0.5 * (_lbm_james128(w_kg, h_cm, "M") + _lbm_james128(w_kg, h_cm, "F"))


def _lbm_morgan(w_kg: float, h_cm: float, sex: str) -> float:
    if sex == "M":
        return 1.10 * w_kg - 120.0 * (w_kg / h_cm) ** 2
    if sex == "F":
        return 1.07 * w_kg - 148.0 * (w_kg / h_cm) ** 2
    return 0.5 * (_lbm_morgan(w_kg, h_cm, "M") + _lbm_morgan(w_kg, h_cm, "F"))


def _lbm_janmahasatian(w_kg: float, h_cm: float, sex: str) -> float:
    bmi = w_kg / (h_cm / 100.0) ** 2
    if sex == "M":
        return 9270.0 * w_kg / (6680.0 + 216.0 * bmi)
    if sex == "F":
        return 9270.0 * w_kg / (8780.0 + 244.0 * bmi)
    return 0.5 * (
        _lbm_janmahasatian(w_kg, h_cm, "M") + _lbm_janmahasatian(w_kg, h_cm, "F")
    )


def _ibw(h_cm: float, sex: str) -> float:
    if sex == "M":
        return 48.0 + 1.06 * (h_cm - 152.0)
    if sex == "F":
        return 45.5 + 0.91 * (h_cm - 152.0)
    return 0.5 * (_ibw(h_cm, "M") + _ibw(h_cm, "F"))


def _bsa_dubois_cm2(w_kg: float, h_cm: float) -> float:
    return 0.007184 * (h_cm**0.725) * (w_kg**0.425) * 10000.0


# ---------------------------------------------------------------------------
# SUV factor for one classic PET slice
# ---------------------------------------------------------------------------


def _dc_none_factor(
    ds: Any, admin_dt: datetime, rp_item: Any, lam: float, w_g: float, dose_bq: float
) -> float:
    """SUV factor for images that are not decay corrected (per-slice timing)."""
    fd_raw = _tag_value(ds, _TAG_ACTUAL_FRAME_DURATION)
    if fd_raw is None:
        raise ValueError(
            "ActualFrameDuration (0018,1242) is absent and DecayCorrection is "
            "NONE. Cannot compute SUV."
        )
    tacq = _parse_dicom_datetime(ds[0x0008, 0x0022].value, ds[0x0008, 0x0032].value)
    adm = _correct_admin_datetime(admin_dt, tacq, rp_item)
    dt_s = (tacq - adm).total_seconds()
    ff = _frame_decay_factor(lam, float(fd_raw) / 1000.0) * math.exp(lam * dt_s)
    return (w_g / dose_bq) * ff


def _dc_start_factor(
    first_ds: Any,
    admin_dt: datetime,
    rp_item: Any,
    half_life_s: float,
    w_g: float,
    dose_bq: float,
) -> float:
    """SUV factor for images decay corrected to the series start."""
    lam = _decay_constant(half_life_s)
    ref_dt = _get_reference_time_start(first_ds, half_life_s)
    adm = _correct_admin_datetime(admin_dt, ref_dt, rp_item)
    delta = (ref_dt - adm).total_seconds()
    return w_g / (dose_bq * math.exp(-lam * delta))


def suv_scale_factor(ds: Any, first_ds: Optional[Any] = None) -> Tuple[float, str]:
    """Compute the SUVbw scale factor for one classic PET slice.

    Multiply the rescaled pixel values (``RescaleSlope * pixel +
    RescaleIntercept``) by the returned factor to obtain SUVbw.

    Parameters
    ----------
    ds : pydicom.Dataset
        Header of the slice to convert.
    first_ds : pydicom.Dataset, optional
        Header of the first slice of the series. Series-level timing (the
        decay reference time) is taken from this slice. Defaults to ``ds``.

    Returns
    -------
    factor : float
        Multiplicative factor converting rescaled pixel values to SUVbw.
    method : str
        Label of the conversion path taken, e.g. ``"BQML/DC=START"``.

    Raises
    ------
    ValueError
        If a DICOM attribute required for SUV computation is missing or
        invalid, or if the image units cannot be converted to SUV.
    """
    if first_ds is None:
        first_ds = ds

    rp_item = _get_rp_item(ds)
    w_kg = _get_weight_kg(ds)
    w_g = w_kg * 1000.0
    half_life_s = _get_half_life_s(rp_item)
    lam = _decay_constant(half_life_s)
    dose_bq = _get_dose_bq(rp_item)
    admin_dt = _get_administration_datetime(
        rp_item, ds[0x0008, 0x0021].value, half_life_s
    )

    units_raw = _tag_value(ds, (0x0054, 0x1001))
    units = str(units_raw).strip().upper() if units_raw is not None else "BQML"
    if units in ("PROPCNTS", "PROPCPS", "1CM"):
        raise ValueError(
            f"Units = '{units}' is not supported and cannot be converted to SUV."
        )

    dc_raw = _tag_value(ds, (0x0054, 0x1102))
    dc_mode = str(dc_raw).strip().upper() if dc_raw is not None else "START"

    # GML: image is already in SUV units. Convert other normalisations to BW.
    if units == "GML":
        suv_type_raw = _tag_value(ds, (0x0054, 0x1006))
        suv_type = str(suv_type_raw).strip().upper() if suv_type_raw else ""
        if suv_type in ("", "BW"):
            return 1.0, "GML/BW"
        h_cm = _get_height_cm(ds)
        sex = _get_sex(ds)
        if suv_type == "LBM":
            return w_kg / _lbm_morgan(w_kg, h_cm, sex), "GML/LBM->BW"
        if suv_type == "LBMJAMES128":
            return w_kg / _lbm_james128(w_kg, h_cm, sex), "GML/LBMJAMES128->BW"
        if suv_type == "LBMJANMA":
            return w_kg / _lbm_janmahasatian(w_kg, h_cm, sex), "GML/LBMJANMA->BW"
        if suv_type == "IBW":
            return w_kg / _ibw(h_cm, sex), "GML/IBW->BW"
        warnings.warn(
            f"Unknown SUVType '{suv_type}' with Units=GML; assuming SUVbw.",
            stacklevel=2,
        )
        return 1.0, f"GML/{suv_type}(unknown, assumed BW)"

    # CM2ML: SUVbsa.
    if units == "CM2ML":
        return w_g / _bsa_dubois_cm2(w_kg, _get_height_cm(ds)), "CM2ML/BSA->BW"

    # CNTS: Philips private scale factors.
    if units == "CNTS":
        suv_sf = _tag_value(ds, _TAG_PHILIPS_SUV_SCALE)
        if suv_sf is not None and float(suv_sf) != 0.0:
            return float(suv_sf), "CNTS/SUV_SF"
        ac_sf = _tag_value(ds, _TAG_PHILIPS_ACTIVITY_SCALE)
        if ac_sf is not None and float(ac_sf) != 0.0:
            ac_sf = float(ac_sf)
            if dc_mode == "ADMIN":
                return (w_g / dose_bq) * ac_sf, "CNTS/AC_SF+DC=ADMIN"
            if dc_mode == "NONE":
                factor = _dc_none_factor(ds, admin_dt, rp_item, lam, w_g, dose_bq)
                return factor * ac_sf, "CNTS/AC_SF+DC=NONE"
            factor = _dc_start_factor(
                first_ds, admin_dt, rp_item, half_life_s, w_g, dose_bq
            )
            return factor * ac_sf, "CNTS/AC_SF+DC=START"
        raise ValueError(
            "Units=CNTS but no Philips SUV Scale Factor (7053,1000) or "
            "Activity Concentration Scale Factor (7053,1009) found."
        )

    # BQML.
    if dc_mode == "ADMIN":
        return w_g / dose_bq, "BQML/DC=ADMIN"
    if dc_mode == "NONE":
        return (
            _dc_none_factor(ds, admin_dt, rp_item, lam, w_g, dose_bq),
            "BQML/DC=NONE",
        )
    return (
        _dc_start_factor(first_ds, admin_dt, rp_item, half_life_s, w_g, dose_bq),
        "BQML/DC=START",
    )


# ---------------------------------------------------------------------------
# Enhanced PET (multi-frame)
# ---------------------------------------------------------------------------


def _enhanced_pet_to_suv_array(ds: Any) -> np.ndarray:
    """Convert an Enhanced PET multi-frame dataset to a SUVbw array (Z, Y, X)."""
    rp_item = _get_rp_item(ds)
    w_g = _get_weight_kg(ds) * 1000.0
    half_life_s = _get_half_life_s(rp_item)
    lam = _decay_constant(half_life_s)
    dose_bq = _get_dose_bq(rp_item)
    series_date = ds[0x0008, 0x0021].value
    admin_dt = _get_administration_datetime(rp_item, series_date, half_life_s)

    pixel_array = ds.pixel_array.astype(np.float32)
    if pixel_array.ndim == 2:
        pixel_array = pixel_array[np.newaxis, ...]
    per_frame = ds[0x5200, 0x9230].value
    shared = ds[0x5200, 0x9229].value[0] if (0x5200, 0x9229) in ds else None

    # Decay Corrected (0018,9758) is a top-level attribute of the Enhanced PET
    # Image module; check the shared functional groups as a fallback.
    decay_corrected = True
    for container in (ds, shared):
        if container is None:
            continue
        flag = _tag_value(container, _TAG_DECAY_CORRECTED)
        if flag is not None:
            decay_corrected = str(flag).strip().upper() == "YES"
            break

    # Series-level reference time for decay-corrected images.
    dc_raw = _tag_value(ds, _TAG_DECAY_CORRECTION_DATETIME)
    if dc_raw is not None and str(dc_raw).strip():
        series_tref = _parse_dicom_dt_string(dc_raw)
    else:
        series_dt = _parse_dicom_datetime(series_date, ds[0x0008, 0x0031].value)
        min_acq_dt: Optional[datetime] = None
        frame_tave = 0.0
        for frame in per_frame:
            fc = frame[0x0020, 0x9111].value[0]
            fadt = _tag_value(fc, (0x0018, 0x9074))
            fd_ms = _tag_value(fc, (0x0018, 0x9220))
            if fadt is None:
                continue
            tacq = _parse_dicom_dt_string(fadt)
            if min_acq_dt is None or tacq < min_acq_dt:
                min_acq_dt = tacq
                frame_tave = _average_decay_time(
                    lam, float(fd_ms) / 1000.0 if fd_ms else 0.0
                )
        if min_acq_dt is None:
            series_tref = series_dt
        elif series_dt <= min_acq_dt:
            series_tref = min_acq_dt
        else:
            series_tref = min_acq_dt - timedelta(seconds=frame_tave)

    adm_start = _correct_admin_datetime(admin_dt, series_tref, rp_item)
    start_factor = w_g / (
        dose_bq * math.exp(-lam * (series_tref - adm_start).total_seconds())
    )

    suv_frames: List[np.ndarray] = []
    for i, frame in enumerate(per_frame):
        slope, intercept = 1.0, 0.0
        if (0x0028, 0x9145) in frame:
            pvt = frame[0x0028, 0x9145].value[0]
            slope = float(_tag_value(pvt, (0x0028, 0x1053)) or 1.0)
            intercept = float(_tag_value(pvt, (0x0028, 0x1052)) or 0.0)
        physical = slope * pixel_array[i] + intercept

        units = "Bq/ml"
        if (0x0040, 0x9096) in frame:
            rwvm = frame[0x0040, 0x9096].value[0]
            if (0x0040, 0x08EA) in rwvm:
                code = rwvm[0x0040, 0x08EA].value[0]
                units = str(_tag_value(code, (0x0008, 0x0100)) or "Bq/ml").strip()

        if units in ("g/ml{SUVbw}", "g/ml"):
            suv_frames.append(physical)
            continue

        if decay_corrected:
            suv_frames.append(physical * start_factor)
            continue

        fc = frame[0x0020, 0x9111].value[0]
        fadt = _tag_value(fc, (0x0018, 0x9074))
        fd_ms = _tag_value(fc, (0x0018, 0x9220))
        if fadt is None or not fd_ms or float(fd_ms) <= 0:
            raise ValueError(
                f"Frame {i + 1}: FrameAcquisitionDateTime (0018,9074) or "
                "FrameAcquisitionDuration (0018,9220) is missing, and the image "
                "is not decay corrected. Cannot compute SUV."
            )
        tacq = _parse_dicom_dt_string(fadt)
        adm = _correct_admin_datetime(admin_dt, tacq, rp_item)
        dt_s = (tacq - adm).total_seconds()
        ff = _frame_decay_factor(lam, float(fd_ms) / 1000.0) * math.exp(lam * dt_s)
        suv_frames.append(physical * (w_g / dose_bq) * ff)

    return np.stack(suv_frames, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _find_pet_files(series_dir: Path, series_uid: Optional[str]) -> List[str]:
    """Return the files of the PET series in ``series_dir``, spatially sorted."""
    reader = sitk.ImageSeriesReader()
    if series_uid is not None:
        files = list(reader.GetGDCMSeriesFileNames(str(series_dir), series_uid))
        if not files:
            raise FileNotFoundError(f"Series {series_uid} not found in {series_dir}.")
        return files

    for uid in reader.GetGDCMSeriesIDs(str(series_dir)):
        files = list(reader.GetGDCMSeriesFileNames(str(series_dir), uid))
        if not files:
            continue
        header = pydicom.dcmread(files[0], stop_before_pixels=True)
        if str(getattr(header, "Modality", "")).upper() == "PT":
            return files

    raise FileNotFoundError(f"No PET (Modality = PT) DICOM series in {series_dir}.")


def _is_enhanced_pet(header: Any, n_files: int) -> bool:
    sop = str(getattr(header, "SOPClassUID", "")).strip()
    return sop == ENHANCED_PET_SOP_CLASS_UID or (
        n_files == 1 and (0x5200, 0x9230) in header
    )


def pet_to_suv(
    series_dir: PathLike,
    output_path: Optional[PathLike] = None,
    series_uid: Optional[str] = None,
) -> SUVResult:
    """Convert a PET DICOM series to an SUVbw image.

    Parameters
    ----------
    series_dir : str or Path
        Folder containing the PET DICOM files. Other series (for example CT)
        may be present; the first PET series found is used unless
        ``series_uid`` is given.
    output_path : str or Path, optional
        If given, the SUV image is also written here in any format SimpleITK
        supports (e.g. ``.nii.gz`` or ``.nrrd``). Parent folders are created.
    series_uid : str, optional
        SeriesInstanceUID of the PET series to convert, for folders holding
        more than one PET series.

    Returns
    -------
    SUVResult
        The float32 SUVbw image with the source geometry, and a label of the
        conversion path taken.

    Raises
    ------
    FileNotFoundError
        If no PET series is found.
    ValueError
        If a DICOM attribute required for SUV computation is missing or
        invalid.

    Notes
    -----
    Output is always body-weight SUV. Images stored with another SUV
    normalisation (Units ``GML`` with SUVType LBM, IBW and so on, or
    ``CM2ML``) are converted back to SUVbw.
    """
    series_dir = Path(series_dir)
    files = _find_pet_files(series_dir, series_uid)
    header = pydicom.dcmread(files[0], stop_before_pixels=True)

    if _is_enhanced_pet(header, len(files)):
        ds = pydicom.dcmread(files[0])
        volume = _enhanced_pet_to_suv_array(ds)
        ref_img = sitk.ReadImage(files[0])
        method = "Enhanced PET"
    else:
        first_ds = pydicom.dcmread(files[0], stop_before_pixels=True)
        slices = []
        method = ""
        for fname in files:
            ds = pydicom.dcmread(fname)
            slope = float(getattr(ds, "RescaleSlope", 1.0))
            intercept = float(getattr(ds, "RescaleIntercept", 0.0))
            physical = slope * ds.pixel_array.astype(np.float32) + intercept
            factor, label = suv_scale_factor(ds, first_ds)
            method = method or label
            slices.append(physical * factor)
        volume = np.stack(slices, axis=0).astype(np.float32)
        geo_reader = sitk.ImageSeriesReader()
        geo_reader.SetFileNames(files)
        ref_img = geo_reader.Execute()

    suv_img = sitk.GetImageFromArray(volume)
    suv_img.CopyInformation(ref_img)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(suv_img, str(output_path))

    return SUVResult(image=suv_img, method=method)


def suv_statistics(suv_image: sitk.Image, mask_image: sitk.Image) -> Dict[str, float]:
    """Summarise SUV values inside a mask.

    Parameters
    ----------
    suv_image : SimpleITK.Image
        SUV image, for example ``pet_to_suv(...).image``.
    mask_image : SimpleITK.Image
        Binary mask. It is resampled onto the SUV grid with nearest-neighbour
        interpolation, so it may come from a different file or format as long
        as it covers the same physical space.

    Returns
    -------
    dict
        ``mean``, ``max``, ``min``, ``median``, ``std`` (NaN for an empty
        mask) and ``n_voxels``.
    """
    mask_on_suv = sitk.Resample(
        mask_image, suv_image, sitk.Transform(), sitk.sitkNearestNeighbor, 0
    )
    suv = sitk.GetArrayFromImage(suv_image)
    mask = sitk.GetArrayFromImage(mask_on_suv) >= 0.5
    vox = suv[mask]
    if vox.size == 0:
        nan = float("nan")
        return {
            "mean": nan,
            "max": nan,
            "min": nan,
            "median": nan,
            "std": nan,
            "n_voxels": 0,
        }
    return {
        "mean": float(np.mean(vox)),
        "max": float(np.max(vox)),
        "min": float(np.min(vox)),
        "median": float(np.median(vox)),
        "std": float(np.std(vox)),
        "n_voxels": int(vox.size),
    }
