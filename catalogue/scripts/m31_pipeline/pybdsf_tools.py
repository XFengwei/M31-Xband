"""PyBDSF wrapper shared by detection, sub-band photometry and completeness."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def run_pybdsf(
    measurement_path: Path,
    detection_path: Path,
    detection: Any,
    outdir: Path,
    *,
    quiet: bool = False,
) -> Any:
    """Run PyBDSF with the configured detection controls and return the image.

    ``detection`` is a SourceDetectionConfig.  Every PyBDSF run in the
    pipeline goes through here, so all use the same call and compatibility
    patches.
    """
    import bdsf
    from bdsf import multi_proc as bdsf_multi_proc

    # PyBDSF's parallel_map always creates a multiprocessing Manager, even for
    # one worker.  Manager sockets are unavailable in some sandboxed and batch
    # environments.  Serial mapping is numerically equivalent and also makes
    # catalogue reproduction deterministic across machines.
    def serial_parallel_map(function, sequence, numcores=None, bar=None, weights=None):
        del numcores, weights
        result = list(map(function, sequence))
        if bar is not None:
            bar.stop()
        return result

    original_parallel_map = bdsf_multi_proc.parallel_map
    bdsf_multi_proc.parallel_map = serial_parallel_map

    # PyBDSF 1.14.1 still calls numpy.cross on two-component vectors.  NumPy
    # 2.x removed that long-deprecated case; reproduce the NumPy 1.x scalar
    # cross product while leaving all other dimensionalities untouched.
    numpy_cross = np.cross

    def numpy_1x_compatible_cross(vector_a, vector_b, *args, **kwargs):
        array_a = np.asanyarray(vector_a)
        array_b = np.asanyarray(vector_b)
        if array_a.shape[-1:] == (2,) and array_b.shape[-1:] == (2,):
            return array_a[..., 0] * array_b[..., 1] - array_a[..., 1] * array_b[..., 0]
        return numpy_cross(vector_a, vector_b, *args, **kwargs)

    np.cross = numpy_1x_compatible_cross

    try:
        image = bdsf.process_image(
            str(measurement_path),
            detection_image=str(detection_path),
            thresh_pix=detection.thresh_pix,
            thresh_isl=detection.thresh_isl,
            rms_box=detection.rms_box,
            rms_box_bright=detection.rms_box_bright,
            adaptive_rms_box=detection.adaptive_rms_box,
            group_by_isl=detection.group_by_isl,
            atrous_do=detection.atrous_do,
            output_all=False,
            outdir=str(outdir),
            quiet=quiet,
        )
    finally:
        np.cross = numpy_cross
        bdsf_multi_proc.parallel_map = original_parallel_map

    return image


def write_pybdsf_catalog(image: Any, catalog_type: str, path: Path) -> None:
    """Write a PyBDSF ``srl`` or ``gaul`` catalogue as FITS."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image.write_catalog(format="fits", catalog_type=catalog_type, outfile=str(path), clobber=True)
