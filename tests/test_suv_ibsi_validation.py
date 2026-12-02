"""Validate SUV conversion against the IBSI-SUV digital reference objects.

The DROs are downloaded from the oncoray/suv_computation repository (CC BY
4.0) at a pinned commit and cached under the pytheranostics data directory.
No DICOM data is stored in this repository.

To use an existing local clone instead of downloading, set the environment
variable ``IBSI_SUV_DRO_DIR`` to the clone's ``DRO`` folder.
"""

import csv
import os
import shutil
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import pytest
import SimpleITK as sitk

from pytheranostics.data_fetchers.fetchers import get_data_dir
from pytheranostics.dicomtools.suv import pet_to_suv, suv_statistics

DRO_COMMIT = "db3be81847f40a8484921a069ec99a39d0855aba"
DRO_ZIP_URL = f"https://codeload.github.com/oncoray/suv_computation/zip/{DRO_COMMIT}"
TOLERANCE = 0.01  # absolute SUV tolerance used by the IBSI-SUV validation


def _download_dro_repo() -> Path:
    """Download and unpack the DRO repository once; return its DRO folder."""
    local = os.environ.get("IBSI_SUV_DRO_DIR")
    if local:
        return Path(local)

    cache = get_data_dir() / f"ibsi_suv_dro_{DRO_COMMIT[:12]}"
    dro_dir = cache / f"suv_computation-{DRO_COMMIT}" / "DRO"
    if (dro_dir / "DRO_list.csv").is_file():
        return dro_dir

    cache.mkdir(parents=True, exist_ok=True)
    zip_path = cache / "suv_computation.zip"
    request = Request(DRO_ZIP_URL, headers={"User-Agent": "pytheranostics-tests"})
    with urlopen(request, timeout=300) as response, open(zip_path, "wb") as out:
        shutil.copyfileobj(response, out)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(cache)
    zip_path.unlink()
    return dro_dir


@pytest.fixture(scope="module")
def dro_dir() -> Path:
    try:
        return _download_dro_repo()
    except OSError as exc:
        message = f"Could not download IBSI-SUV DROs: {exc}"
        if os.environ.get("GITHUB_ACTIONS") == "true":
            pytest.skip(message)
        pytest.fail(message)


def _check_dro(case_dir: Path, row: dict) -> str:
    """Return an empty string if the DRO passes, otherwise a failure message."""
    if row["SUVmin_expected"] == "ERROR":
        try:
            pet_to_suv(case_dir / "PT")
        except ValueError:
            return ""
        return "expected ValueError, but conversion succeeded"

    try:
        result = pet_to_suv(case_dir / "PT")
    except Exception as exc:  # report every DRO, do not stop at the first
        return f"raised {type(exc).__name__}: {exc}"

    mask = sitk.ReadImage(str(case_dir / "mask" / "DRO_mask.nii.gz"))
    stats = suv_statistics(result.image, mask)
    problems = []
    for stat, column in (
        ("min", "SUVmin_expected"),
        ("median", "SUVmed_expected"),
        ("max", "SUVmax_expected"),
    ):
        expected = float(row[column])
        if abs(stats[stat] - expected) > TOLERANCE:
            problems.append(f"SUV{stat} {stats[stat]:.4f} != {expected:.2f}")
    if problems:
        return f"{'; '.join(problems)} (method {result.method})"
    return ""


@pytest.mark.integration
@pytest.mark.slow
def test_all_ibsi_suv_dros(dro_dir: Path) -> None:
    with open(dro_dir / "DRO_list.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 58

    failures = []
    for row in rows:
        message = _check_dro(dro_dir / "data" / row["ID"], row)
        if message:
            failures.append(f"{row['ID']} ({row['Description'].strip()}): {message}")

    assert not failures, "IBSI-SUV DRO failures:\n" + "\n".join(failures)
