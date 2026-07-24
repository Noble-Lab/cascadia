"""End-to-end test: run ``cascadia sequence`` with a dummy checkpoint.

Requires the dummy checkpoint to exist at the path given by the
CASCADIA_DUMMY_CKPT environment variable (set by the CI workflow).
Skipped automatically when the variable is absent (e.g. local dev without
the checkpoint).
"""
import os
import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).parent
CKPT_PATH = str(Path(os.environ["CASCADIA_DUMMY_CKPT"]).expanduser()) if os.environ.get("CASCADIA_DUMMY_CKPT") else ""


@pytest.mark.skipif(not CKPT_PATH, reason="CASCADIA_DUMMY_CKPT not set")
def test_sequence_command(tmp_path):
    """Full ``cascadia sequence`` pipeline on the mini mzML with a dummy checkpoint."""
    sys.path.insert(0, str(TESTS_DIR))
    from create_mini_mzml import create_mini_mzml

    mzml_file = create_mini_mzml(tmp_path / "mini_demo.mzML")
    out_prefix = str(tmp_path / "ci_results")

    # Drive the CLI entry-point directly so we test the real code path.
    sys.argv = [
        "cascadia",
        "sequence",
        str(mzml_file),
        CKPT_PATH,
        "--out", out_prefix,
        "--batch_size", "4",
        "--max_charge", "2",
    ]

    from cascadia.cascadia import sequence
    sequence()

    ssl_file = Path(out_prefix + ".ssl")
    assert ssl_file.exists(), f"Expected output file {ssl_file} was not created"
    content = ssl_file.read_text()
    assert len(content) > 0, "Output SSL file is empty"
