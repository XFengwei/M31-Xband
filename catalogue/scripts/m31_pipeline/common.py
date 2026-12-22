"""Array, Gaussian, layout and provenance helpers shared by the pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def as_float_array(column: Any) -> np.ndarray:
    """Return an Astropy or NumPy column as floats with masked values as NaN."""
    if hasattr(column, "filled"):
        return np.asarray(column.filled(np.nan), dtype=float)
    return np.asarray(column, dtype=float)


def as_clean_strings(column: Iterable[Any]) -> np.ndarray:
    """Normalize a text column, decoding byte strings and trimming whitespace."""
    values: list[str] = []
    for value in column:
        if isinstance(value, bytes):
            values.append(value.decode(errors="replace").strip())
        else:
            values.append(str(value).strip())
    return np.asarray(values)


def scalar_or_nan(value: Any) -> float:
    """Convert a scalar or masked scalar to a float suitable for plotting."""
    return np.nan if np.ma.is_masked(value) else float(value)


def finite_statistics(values: np.ndarray) -> dict[str, float | int]:
    """Summarize finite values with robust percentiles and simple moments."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return {"count": 0}
    return {
        "count": int(len(finite)),
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "std": float(np.std(finite, ddof=1)) if len(finite) > 1 else np.nan,
        "q16": float(np.percentile(finite, 16)),
        "q84": float(np.percentile(finite, 84)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
    }


GAUSSIAN_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def elliptical_gaussian(
    fwhm_major_pix: float,
    fwhm_minor_pix: float,
    pa_deg: float,
    half_size: int,
    *,
    east_sign: float = -1.0,
    x_offset: float = 0.0,
    y_offset: float = 0.0,
    oversample: int = 1,
) -> np.ndarray:
    """Unit-peak elliptical Gaussian sampled on a (2*half_size+1)^2 pixel grid.

    The position angle follows the radio convention (north through east).
    With north along +y and east along ``east_sign`` * x (east_sign = -1 for
    the usual CDELT1 < 0), the major axis points along (east_sign*sin PA,
    cos PA) in pixel coordinates.  ``oversample`` > 1 averages sub-pixel
    samples, which matters for kernels narrower than about one pixel.
    """
    sigma_major = fwhm_major_pix * GAUSSIAN_FWHM_TO_SIGMA
    sigma_minor = fwhm_minor_pix * GAUSSIAN_FWHM_TO_SIGMA
    pa = np.radians(pa_deg)
    step = 1.0 / oversample
    sub = (np.arange(oversample) + 0.5) * step - 0.5
    grid = (np.arange(-half_size, half_size + 1)[:, None] + sub[None, :]).ravel()
    dy, dx = np.meshgrid(grid - y_offset, grid - x_offset, indexing="ij")
    along_major = east_sign * dx * np.sin(pa) + dy * np.cos(pa)
    along_minor = -east_sign * dx * np.cos(pa) + dy * np.sin(pa)
    values = np.exp(
        -0.5 * ((along_major / sigma_major) ** 2 + (along_minor / sigma_minor) ** 2)
    )
    size = 2 * half_size + 1
    return values.reshape(size, oversample, size, oversample).mean(axis=(1, 3))


def gaussian_moments(
    image: np.ndarray, *, east_sign: float = -1.0
) -> tuple[float, float, float]:
    """FWHM major, minor (pixels) and PA (deg, north through east) from moments."""
    ny, nx = image.shape
    y, x = np.mgrid[0:ny, 0:nx].astype(float)
    total = image.sum()
    xc = (image * x).sum() / total
    yc = (image * y).sum() / total
    # Sky-oriented axes: e = east offset, n = north offset.
    e = east_sign * (x - xc)
    n = y - yc
    cee = (image * e * e).sum() / total
    cnn = (image * n * n).sum() / total
    cen = (image * e * n).sum() / total
    eigenvalues, eigenvectors = np.linalg.eigh(np.array([[cee, cen], [cen, cnn]]))
    major_vector = eigenvectors[:, 1]
    pa = np.degrees(np.arctan2(major_vector[0], major_vector[1])) % 180.0
    to_fwhm = 1.0 / GAUSSIAN_FWHM_TO_SIGMA
    return (
        float(np.sqrt(eigenvalues[1]) * to_fwhm),
        float(np.sqrt(eigenvalues[0]) * to_fwhm),
        float(pa),
    )


# ---------------------------------------------------------------------------
# Stage layout and provenance
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StagePaths:
    """Standard product folders of one stage's results directory."""

    root: Path
    catalogs: Path
    figures: Path
    maps: Path
    logs: Path
    metadata: Path

    @classmethod
    def from_root(cls, root: Path, *, create: bool = True) -> "StagePaths":
        layout = cls(
            root=root,
            catalogs=root / "catalogs",
            figures=root / "figures",
            maps=root / "maps",
            logs=root / "logs",
            metadata=root / "metadata",
        )
        if create:
            for directory in (layout.catalogs, layout.figures, layout.maps, layout.logs, layout.metadata):
                directory.mkdir(parents=True, exist_ok=True)
        return layout


def write_json(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=_json_default) + "\n")
    return path


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Not JSON serializable: {type(value)}")


def software_versions() -> dict[str, str]:
    """Versions of the packages that can change catalogue values."""
    import importlib.metadata as metadata
    import platform

    versions = {"python": platform.python_version()}
    for package in ("numpy", "scipy", "astropy", "photutils", "bdsf", "radio-beam", "matplotlib"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def _relative_or_absolute(path: Path, root: Path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def file_fingerprints(paths: Iterable[Path], relative_to: Path) -> dict[str, dict[str, float]]:
    """Size and modification time of each input, keyed by project-relative path."""
    out = {}
    for path in paths:
        stat = Path(path).stat()
        out[_relative_or_absolute(path, relative_to)] = {"size": stat.st_size, "mtime": round(stat.st_mtime, 3)}
    return out


def code_fingerprint(modules: Iterable[str]) -> dict[str, str]:
    """sha256 of the source of the given pipeline modules.

    Stage signatures include it, so a change to the code a stage runs marks
    that stage stale, like a change of settings or input images.
    """
    package = Path(__file__).resolve().parent
    return {name: hashlib.sha256((package / f"{name}.py").read_bytes()).hexdigest() for name in sorted(modules)}


STAGE01_CODE = ("common", "config", "pybdsf_tools", "stage_01_detection")
STAGE02_CODE = STAGE01_CODE + ("crowded", "imaging", "photometry_injection", "spectral", "stage_02_photometry")
STAGE03_CODE = STAGE01_CODE + ("stage_03_completeness",)


def signature_of(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_json_default)
    return hashlib.sha256(canonical.encode()).hexdigest()


def is_current(provenance_path: Path, signature: str, outputs: Iterable[Path]) -> bool:
    """True when the recorded run used the same configuration and inputs, and
    every product still exists."""
    if not provenance_path.is_file() or not all(Path(p).is_file() for p in outputs):
        return False
    try:
        record = json.loads(provenance_path.read_text())
    except json.JSONDecodeError:
        return False
    return record.get("signature") == signature


def write_provenance(
    provenance_path: Path,
    *,
    stage: str,
    payload: Any,
    signature: str,
    outputs: Iterable[Path],
    relative_to: Path,
    started_utc: str,
) -> None:
    from datetime import datetime, timezone

    write_json(
        provenance_path,
        {
            "stage": stage,
            "started_utc": started_utc,
            "completed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "signature": signature,
            "configuration_and_inputs": payload,
            "software": software_versions(),
            "outputs": sorted(_relative_or_absolute(p, relative_to) for p in outputs),
        },
    )
