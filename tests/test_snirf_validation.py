# =============================================================================
# AutoBIDSify - Automated BIDS Standardization with an LLM-First Framework
#
# Authors:   Yiyi Liu <liu.yiyi3 at northeastern.edu>
#            Qianqian Fang <q.fang at neu.edu>
# Copyright: Yiyi Liu, Qianqian Fang, 2025-2026
# License:   MIT, see LICENSE for details
# Website:   https://neurojson.org/Page/autobidsify
#
# Reference:
#   Y. Liu and Q. Fang, "Auto-BIDSify: An LLM-First Automated Neuroimaging Data
#   Standardization Framework," Optica Biophotonics Congress 2026, paper BW2A.1.
#   https://doi.org/10.1364/BRAIN.2026.BW2A.1
# =============================================================================
# tests/test_snirf_validation.py
# Unit tests for the h5py SNIRF structure check in
# autobidsify/converters/nirs_convert.py (check_snirf_structure and the
# validate_snirf_file fallback used when the optional snirf package is absent).
# Each test writes a small SNIRF file to tmp_path.

import sys

import h5py
import numpy as np
import pytest

from autobidsify.converters.nirs_convert import check_snirf_structure, validate_snirf_file

N_TIME, N_CHANNELS = 50, 4


def write_snirf(path, edit=None, nirs_name="nirs"):
    """Write a minimal valid SNIRF v1.1 file, then apply edit(file, nirs_group)."""
    with h5py.File(path, "w") as f:
        f.create_dataset("formatVersion", data="1.1")
        nirs = f.create_group(nirs_name)
        meta = nirs.create_group("metaDataTags")
        for tag, value in [("SubjectID", "s1"), ("MeasurementDate", "2020-01-01"),
                           ("MeasurementTime", "00:00:00"), ("LengthUnit", "mm"),
                           ("TimeUnit", "s"), ("FrequencyUnit", "Hz")]:
            meta.create_dataset(tag, data=value)
        data = nirs.create_group("data1")
        data.create_dataset("dataTimeSeries", data=np.random.rand(N_TIME, N_CHANNELS), dtype="f")
        data.create_dataset("time", data=np.arange(N_TIME) / 10.0, dtype="f")
        for ch in range(N_CHANNELS):
            ml = data.create_group(f"measurementList{ch + 1}")
            for field, value in [("sourceIndex", 1), ("detectorIndex", ch + 1),
                                 ("wavelengthIndex", 1), ("dataType", 1),
                                 ("dataTypeIndex", 1)]:
                ml.create_dataset(field, data=value)
            ml.create_dataset("dataTypeLabel", data="Intensity")
        probe = nirs.create_group("probe")
        probe.create_dataset("wavelengths", data=np.array([760.0, 850.0]))
        probe.create_dataset("sourcePos2D", data=np.zeros((1, 2)))
        probe.create_dataset("detectorPos2D", data=np.zeros((N_CHANNELS, 2)))
        if edit:
            edit(f, nirs)
    return path


def replace(f, path, value):
    del f[path]
    f.create_dataset(path, data=value)


# ============================================================================
# Files that must pass
# ============================================================================

class TestValidFiles:

    def test_minimal_file_passes(self, tmp_path):
        assert check_snirf_structure(write_snirf(tmp_path / "ok.snirf")) == []

    def test_indexed_nirs_group_passes(self, tmp_path):
        path = write_snirf(tmp_path / "ok.snirf", nirs_name="nirs1")
        assert check_snirf_structure(path) == []

    def test_two_element_time_passes(self, tmp_path):
        # time may be [start, spacing] for evenly sampled data
        path = write_snirf(tmp_path / "ok.snirf",
                           lambda f, g: replace(f, "nirs/data1/time", np.array([0.0, 0.1])))
        assert check_snirf_structure(path) == []

    def test_3d_positions_pass(self, tmp_path):
        def edit(f, g):
            del g["probe/sourcePos2D"], g["probe/detectorPos2D"]
            g["probe"].create_dataset("sourcePos3D", data=np.zeros((1, 3)))
            g["probe"].create_dataset("detectorPos3D", data=np.zeros((N_CHANNELS, 3)))
        assert check_snirf_structure(write_snirf(tmp_path / "ok.snirf", edit)) == []

    def test_complete_stim_and_aux_pass(self, tmp_path):
        def edit(f, g):
            stim = g.create_group("stim1")
            stim.create_dataset("name", data="tap")
            stim.create_dataset("data", data=np.array([[1.0, 5.0, 1.0]]))
            aux = g.create_group("aux1")
            aux.create_dataset("name", data="accel")
            aux.create_dataset("dataTimeSeries", data=np.zeros((N_TIME, 1)))
            aux.create_dataset("time", data=np.arange(N_TIME) / 10.0)
        assert check_snirf_structure(write_snirf(tmp_path / "ok.snirf", edit)) == []


# ============================================================================
# Files that must fail, one defect at a time
# ============================================================================

DEFECTS = {
    "formatVersion missing": lambda f, g: f.__delitem__("formatVersion"),
    "metaDataTags missing": lambda f, g: g.__delitem__("metaDataTags"),
    "SubjectID missing": lambda f, g: g.__delitem__("metaDataTags/SubjectID"),
    "FrequencyUnit missing": lambda f, g: g.__delitem__("metaDataTags/FrequencyUnit"),
    "probe missing": lambda f, g: g.__delitem__("probe"),
    "wavelengths missing": lambda f, g: g.__delitem__("probe/wavelengths"),
    "detector positions missing": lambda f, g: g.__delitem__("probe/detectorPos2D"),
    "data group missing": lambda f, g: g.__delitem__("data1"),
    "dataTimeSeries missing": lambda f, g: g.__delitem__("data1/dataTimeSeries"),
    "dataTimeSeries 1-D": lambda f, g: replace(f, "nirs/data1/dataTimeSeries",
                                               np.random.rand(N_TIME).astype("f")),
    "dataTimeSeries integer": lambda f, g: replace(f, "nirs/data1/dataTimeSeries",
                                                   np.ones((N_TIME, N_CHANNELS), dtype="i4")),
    "time missing": lambda f, g: g.__delitem__("data1/time"),
    "time wrong length": lambda f, g: replace(f, "nirs/data1/time", np.arange(N_TIME - 5) / 10.0),
    "time 2-D column": lambda f, g: replace(f, "nirs/data1/time",
                                            (np.arange(N_TIME) / 10.0).reshape(-1, 1)),
    "measurementList count": lambda f, g: g.__delitem__(f"data1/measurementList{N_CHANNELS}"),
    "sourceIndex missing": lambda f, g: g.__delitem__("data1/measurementList1/sourceIndex"),
    "dataTypeIndex missing": lambda f, g: g.__delitem__("data1/measurementList1/dataTypeIndex"),
    "index of zero": lambda f, g: replace(f, "nirs/data1/measurementList1/sourceIndex", 0),
    "dataTypeIndex of zero": lambda f, g: replace(f, "nirs/data1/measurementList1/dataTypeIndex", 0),
    "index stored as array": lambda f, g: replace(f, "nirs/data1/measurementList1/sourceIndex",
                                                  np.array([1.0])),
    "processed without label": lambda f, g: (
        replace(f, "nirs/data1/measurementList1/dataType", 99999),
        g.__delitem__("data1/measurementList1/dataTypeLabel")),
    "stim without name": lambda f, g: g.create_group("stim1").create_dataset(
        "data", data=np.array([[1.0, 5.0, 1.0]])),
    "aux dataTimeSeries 1-D": lambda f, g: (
        g.create_group("aux1"), g["aux1"].create_dataset("name", data="a"),
        g["aux1"].create_dataset("dataTimeSeries", data=np.zeros(N_TIME)),
        g["aux1"].create_dataset("time", data=np.arange(N_TIME) / 10.0)),
}


@pytest.mark.parametrize("defect", sorted(DEFECTS))
def test_defect_is_reported(tmp_path, defect):
    path = write_snirf(tmp_path / "bad.snirf", DEFECTS[defect])
    assert check_snirf_structure(path), f"no problem reported for: {defect}"


def test_not_hdf5_is_reported(tmp_path):
    path = tmp_path / "bad.snirf"
    path.write_text("not an HDF5 file")
    assert check_snirf_structure(path)


# ============================================================================
# validate_snirf_file without the optional snirf package
# ============================================================================

class TestValidateWithoutSnirfPackage:

    @pytest.fixture(autouse=True)
    def no_snirf_package(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "snirf", None)  # import snirf -> ImportError

    def test_valid_file_accepted(self, tmp_path):
        assert validate_snirf_file(write_snirf(tmp_path / "ok.snirf")) is True

    def test_invalid_file_rejected(self, tmp_path):
        path = write_snirf(tmp_path / "bad.snirf", DEFECTS["measurementList count"])
        assert validate_snirf_file(path) is False
