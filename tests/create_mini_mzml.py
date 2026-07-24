"""Generate a minimal synthetic DIA mzML file for CI testing.

The file contains 5 DIA cycles (5 MS1 + 15 MS2 = 20 spectra total) with
realistic isolation windows and small random peak arrays.
"""
import base64
import struct
from pathlib import Path

import numpy as np

RNG = np.random.default_rng(42)

# DIA isolation windows (center, half-width) in m/z
WINDOWS = [(412.5, 12.5), (437.5, 12.5), (462.5, 12.5)]
N_CYCLES = 5
CYCLE_INTERVAL_MIN = 0.5  # 30 s per cycle
N_MS1_PEAKS = 60
N_MS2_PEAKS = 40


def _encode_float32(arr: np.ndarray) -> str:
    data = struct.pack(f"{len(arr)}f", *arr.astype(np.float64))
    return base64.b64encode(data).decode("ascii")


def _binary_array(arr: np.ndarray, accession: str, name: str) -> str:
    encoded = _encode_float32(arr)
    return (
        f'          <binaryDataArray encodedLength="{len(encoded)}">\n'
        f'            <cvParam cvRef="MS" accession="{accession}" name="{name}"/>\n'
        f'            <cvParam cvRef="MS" accession="MS:1000521" name="32-bit float"/>\n'
        f'            <cvParam cvRef="MS" accession="MS:1000576" name="no compression"/>\n'
        f"            <binary>{encoded}</binary>\n"
        f"          </binaryDataArray>"
    )


def _ms1_spectrum(idx: int, rt_min: float) -> str:
    mz = np.sort(RNG.uniform(300, 1200, N_MS1_PEAKS)).astype(np.float32)
    intensity = RNG.exponential(1e6, N_MS1_PEAKS).astype(np.float32)
    mz_block = _binary_array(mz, "MS:1000514", "m/z array")
    int_block = _binary_array(intensity, "MS:1000515", "intensity array")
    return f"""\
      <spectrum index="{idx}" id="scan={idx + 1}" defaultArrayLength="{N_MS1_PEAKS}">
        <cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="1"/>
        <scanList count="1">
          <scan>
            <cvParam cvRef="MS" accession="MS:1000016" name="scan start time"
                     value="{rt_min:.4f}" unitCvRef="UO" unitAccession="UO:0000031" unitName="minute"/>
          </scan>
        </scanList>
        <binaryDataArrayList count="2">
{mz_block}
{int_block}
        </binaryDataArrayList>
      </spectrum>"""


def _ms2_spectrum(
    idx: int, rt_min: float, center: float, lower: float, upper: float
) -> str:
    mz = np.sort(RNG.uniform(100, 1500, N_MS2_PEAKS)).astype(np.float32)
    intensity = RNG.exponential(1e5, N_MS2_PEAKS).astype(np.float32)
    mz_block = _binary_array(mz, "MS:1000514", "m/z array")
    int_block = _binary_array(intensity, "MS:1000515", "intensity array")
    return f"""\
      <spectrum index="{idx}" id="scan={idx + 1}" defaultArrayLength="{N_MS2_PEAKS}">
        <cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="2"/>
        <scanList count="1">
          <scan>
            <cvParam cvRef="MS" accession="MS:1000016" name="scan start time"
                     value="{rt_min:.4f}" unitCvRef="UO" unitAccession="UO:0000031" unitName="minute"/>
          </scan>
        </scanList>
        <precursorList count="1">
          <precursor>
            <isolationWindow>
              <cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="{center}"/>
              <cvParam cvRef="MS" accession="MS:1000828" name="isolation window lower offset" value="{lower}"/>
              <cvParam cvRef="MS" accession="MS:1000829" name="isolation window upper offset" value="{upper}"/>
            </isolationWindow>
          </precursor>
        </precursorList>
        <binaryDataArrayList count="2">
{mz_block}
{int_block}
        </binaryDataArrayList>
      </spectrum>"""


def create_mini_mzml(output_path: str | Path) -> Path:
    """Write a minimal DIA mzML to *output_path* and return the path."""
    output_path = Path(output_path)
    spectra = []
    idx = 0
    for cycle in range(N_CYCLES):
        rt_ms1 = (cycle + 1) * CYCLE_INTERVAL_MIN
        spectra.append(_ms1_spectrum(idx, rt_ms1))
        idx += 1
        for win_idx, (center, hw) in enumerate(WINDOWS):
            rt_ms2 = rt_ms1 + (win_idx + 1) * 0.005
            spectra.append(_ms2_spectrum(idx, rt_ms2, center, hw, hw))
            idx += 1

    n_total = len(spectra)
    spectrum_block = "\n".join(spectra)

    xml = f"""\
<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml"
      xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
      xsi:schemaLocation="http://psi.hupo.org/ms/mzml http://psidev.info/files/ms/mzML/xsd/mzML1.1.0.xsd">
  <cvList count="2">
    <cv id="MS" fullName="Proteomics Standards Initiative Mass Spectrometry Ontology"
        URI="https://raw.githubusercontent.com/HUPO-PSI/psi-ms-CV/master/psi-ms.obo"/>
    <cv id="UO" fullName="Unit Ontology"
        URI="https://raw.githubusercontent.com/bio-ontology-research-group/unit-ontology/master/unit.obo"/>
  </cvList>
  <fileDescription>
    <fileContent>
      <cvParam cvRef="MS" accession="MS:1000580" name="MSn spectrum" value=""/>
    </fileContent>
  </fileDescription>
  <softwareList count="1">
    <software id="test_gen" version="1.0">
      <cvParam cvRef="MS" accession="MS:1000799" name="custom unreleased software tool" value=""/>
    </software>
  </softwareList>
  <dataProcessingList count="1">
    <dataProcessing id="dp">
      <processingMethod order="0" softwareRef="test_gen">
        <cvParam cvRef="MS" accession="MS:1000544" name="Conversion to mzML" value=""/>
      </processingMethod>
    </dataProcessing>
  </dataProcessingList>
  <run>
    <spectrumList count="{n_total}" defaultDataProcessingRef="dp">
{spectrum_block}
    </spectrumList>
  </run>
</mzML>
"""
    output_path.write_text(xml, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    import sys

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("mini_demo.mzML")
    p = create_mini_mzml(out)
    print(f"Wrote {p} ({p.stat().st_size} bytes)")
