"""Convolution of Jy/beam images to a common Gaussian restoring beam."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
import astropy.units as u
from radio_beam import Beam
from scipy.signal import oaconvolve

from .common import elliptical_gaussian, gaussian_moments


def kernel_for(header: fits.Header, target: Beam) -> tuple[np.ndarray, Beam, Beam]:
    """Normalised convolution kernel taking the native beam to ``target``."""
    native = Beam.from_fits_header(header)
    same_axes = (
        abs((native.major - target.major).to_value(u.arcsec)) < 1e-3
        and abs((native.minor - target.minor).to_value(u.arcsec)) < 1e-3
    )
    same_pa = (
        abs(((native.pa - target.pa).to_value(u.deg) + 90.0) % 180.0 - 90.0) < 0.1
        or abs((target.major - target.minor).to_value(u.arcsec)) < 1e-3
    )
    if same_axes and same_pa:
        # Already at the target beam (e.g. imaging v2 sub-bands restored with
        # a common round beam): the identity kernel leaves the image unchanged.
        identity = np.zeros((3, 3))
        identity[1, 1] = 1.0
        return identity, native, Beam(major=0 * u.arcsec, minor=0 * u.arcsec, pa=0 * u.deg)
    try:
        kernel_beam = target.deconvolve(native)
    except Exception as exc:  # radio_beam raises BeamError

        raise ValueError(
            f"Target beam {target} cannot be reached from native beam {native}: {exc}"
        ) from exc
    pixel_arcsec = abs(header["CDELT2"]) * 3600.0
    east_sign = -1.0 if header["CDELT1"] < 0 else 1.0
    major_pix = kernel_beam.major.to_value(u.arcsec) / pixel_arcsec
    minor_pix = kernel_beam.minor.to_value(u.arcsec) / pixel_arcsec
    half_size = max(3, int(math.ceil(3 * max(major_pix, 1.0))))
    kernel = elliptical_gaussian(
        major_pix,
        max(minor_pix, 1e-3),
        kernel_beam.pa.to_value(u.deg),
        half_size,
        east_sign=east_sign,
        oversample=1,
    )
    return kernel / kernel.sum(), native, kernel_beam


def verify_kernel(header: fits.Header, kernel: np.ndarray, target: Beam) -> dict[str, float]:
    """Convolve the native restoring beam with the kernel and measure it."""
    pixel_arcsec = abs(header["CDELT2"]) * 3600.0
    east_sign = -1.0 if header["CDELT1"] < 0 else 1.0
    half_size = int(math.ceil(4 * target.major.to_value(u.arcsec) / pixel_arcsec))
    native = elliptical_gaussian(
        header["BMAJ"] * 3600.0 / pixel_arcsec,
        header["BMIN"] * 3600.0 / pixel_arcsec,
        header["BPA"],
        half_size,
        east_sign=east_sign,
        oversample=1,
    )
    result = oaconvolve(native, kernel, mode="same")
    major, minor, pa = gaussian_moments(result, east_sign=east_sign)
    return {
        "major_arcsec": major * pixel_arcsec,
        "minor_arcsec": minor * pixel_arcsec,
        "pa_deg": pa,
    }


def convolve_image(
    source: Path,
    destination: Path,
    target: Beam,
    *,
    min_kernel_weight: float = 0.99,
    history: str = "M31 pipeline",
) -> dict[str, Any]:
    """Write ``source`` convolved to the target beam; return QA metadata."""
    with fits.open(source, memmap=False) as hdul:
        header = hdul[0].header.copy()
        data = np.array(hdul[0].data, dtype=np.float64)
    shape = data.shape
    image = data.reshape(shape[-2:])
    kernel, native, kernel_beam = kernel_for(header, target)

    finite = np.isfinite(image)
    filled = np.where(finite, image, 0.0)
    convolved = oaconvolve(filled, kernel, mode="same")
    weight = oaconvolve(finite.astype(np.float64), kernel, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        convolved = convolved / weight
    convolved[(weight < min_kernel_weight) | ~finite] = np.nan
    # Jy/beam: the same flux spread over a larger beam has a higher
    # per-beam brightness by the ratio of beam solid angles.
    area_ratio = float((target.sr / native.sr).decompose())
    convolved *= area_ratio

    header["BMAJ"] = target.major.to_value(u.deg)
    header["BMIN"] = target.minor.to_value(u.deg)
    header["BPA"] = target.pa.to_value(u.deg)
    header["HISTORY"] = (
        f"{history}: convolved from "
        f"{native.major.to_value(u.arcsec):.3f}x{native.minor.to_value(u.arcsec):.3f} arcsec "
        f"PA {native.pa.to_value(u.deg):.1f} to the target beam; Jy/beam scaled by {area_ratio:.5f}"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    fits.writeto(
        destination,
        convolved.reshape(shape).astype(np.float32),
        header,
        overwrite=True,
    )
    check = verify_kernel(header_with_native(header, native), kernel, target)
    check_ok = (
        abs(check["major_arcsec"] - target.major.to_value(u.arcsec)) < 0.02
        and abs(check["minor_arcsec"] - target.minor.to_value(u.arcsec)) < 0.02
    )
    if not check_ok:
        destination.unlink(missing_ok=True)
        raise RuntimeError(f"Convolution check failed for {source.name}: {check}")
    return {
        "source": source.name,
        "output": destination.name,
        "native_beam_arcsec_deg": [
            native.major.to_value(u.arcsec),
            native.minor.to_value(u.arcsec),
            native.pa.to_value(u.deg),
        ],
        "kernel_arcsec_deg": [
            kernel_beam.major.to_value(u.arcsec),
            kernel_beam.minor.to_value(u.arcsec),
            kernel_beam.pa.to_value(u.deg),
        ],
        "jybeam_scale_factor": area_ratio,
        "native_convolved_with_kernel": check,
        "blanked_pixel_fraction_added": float(
            np.mean(~np.isfinite(convolved) & finite)
        ),
    }


def header_with_native(header: fits.Header, native: Beam) -> fits.Header:
    copy = header.copy()
    copy["BMAJ"] = native.major.to_value(u.deg)
    copy["BMIN"] = native.minor.to_value(u.deg)
    copy["BPA"] = native.pa.to_value(u.deg)
    return copy
