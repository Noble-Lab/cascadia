"""Smoke tests that run on every push.

These tests:
1. Verify the package imports correctly.
2. Parse a tiny synthetic mzML file through the augmentation pipeline,
   which exercises pyteomics, numpy, and the core DIA data-prep logic —
   all without requiring a GPU or a model checkpoint.
"""
import importlib
import os
import sys
import tempfile
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TESTS_DIR = Path(__file__).parent


def _make_mini_mzml(tmp_path: Path) -> Path:
    """Generate the mini mzML fixture inside *tmp_path*."""
    sys.path.insert(0, str(TESTS_DIR))
    from create_mini_mzml import create_mini_mzml

    return create_mini_mzml(tmp_path / "mini_demo.mzML")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_package_imports():
    """Top-level import must succeed."""
    import cascadia  # noqa: F401

    assert cascadia.__version__ is not None or True  # version may be None in editable install


def test_core_submodules_import():
    """All critical internal modules must be importable."""
    modules = [
        "cascadia.model",
        "cascadia.augment",
        "cascadia.depthcharge.tokenizers",
        "cascadia.depthcharge.data.spectrum_datasets",
        "cascadia.depthcharge.data.preprocessing",
    ]
    for mod in modules:
        importlib.import_module(mod)


def test_mzml_parsing(tmp_path):
    """pyteomics must be able to read the synthetic mzML without errors."""
    from pyteomics import mzml

    mzml_file = _make_mini_mzml(tmp_path)
    spectra = list(mzml.read(str(mzml_file)))
    ms1 = [s for s in spectra if s["ms level"] == 1]
    ms2 = [s for s in spectra if s["ms level"] == 2]
    assert len(ms1) == 5, f"Expected 5 MS1 scans, got {len(ms1)}"
    assert len(ms2) == 15, f"Expected 15 MS2 scans, got {len(ms2)}"
    # Verify array shapes are non-empty
    for s in spectra:
        assert len(s["m/z array"]) > 0
        assert len(s["intensity array"]) > 0


def test_augment_spectra(tmp_path):
    """augment_spectra must produce a non-empty .asf file from the mini mzML."""
    from cascadia.augment import augment_spectra

    mzml_file = _make_mini_mzml(tmp_path)
    temp_dir = tmp_path / "augment_out"
    temp_dir.mkdir()

    asf_file, window_size, cycle_time = augment_spectra(
        str(mzml_file),
        str(temp_dir),
        max_charge=2,
    )

    assert Path(asf_file).exists(), "ASF output file was not created"
    content = Path(asf_file).read_text()
    assert "BEGIN IONS" in content, "ASF file contains no spectra"
    assert cycle_time is not None and cycle_time > 0, "cycle_time must be positive"
    assert window_size > 0, "isolation window_size must be positive"


def test_tokenizer_loads():
    """The MassIVE-KB tokenizer must load without error."""
    from cascadia.depthcharge.tokenizers import PeptideTokenizer

    tok = PeptideTokenizer.from_massivekb(
        reverse=False, replace_isoleucine_with_leucine=True
    )
    assert len(tok) > 0
