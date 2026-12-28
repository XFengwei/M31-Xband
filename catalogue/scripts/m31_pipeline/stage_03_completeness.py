#!/usr/bin/env python3
"""Stage 03: completeness and reliability of the full-band catalogue.

Completeness is measured by injection and recovery.  Each realization adds
Gaussian sources at random, well-separated positions to both the
primary-beam-corrected measurement image and the uncorrected (flat-noise)
detection image, where the source is multiplied by the primary-beam
response, then reruns PyBDSF with exactly the Stage 01 controls.  Sources
have an intrinsic circular FWHM from a configured list (0 = point source),
convolved with the restoring beam; their peak brightness is drawn
log-uniformly, so all sizes sample the same peak S/N range.

An injected source is *recovered* when a PyBDSF source lies within the match
radius, and *catalogued* when that source also passes the Stage 03
PB and scaled peak S/N cuts.  Morphology review follows these cuts,
so the completeness describes the automatic selection.

Reliability is estimated from a PyBDSF run on the sign-inverted images with
the same selection: every source found there is a false detection made by
noise or imaging artefacts.  Both are also reported separately for positions
within a set distance of the bright sources (``near_bright_source``), where
the v2 inverted image showed false detections, and for the rest of the map.

The injection is done in the image plane.  It therefore samples the noise,
the PyBDSF background estimate, island growth and fitting, but not the
deconvolution of faint emission in tclean.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import hashlib
import inspect
import json
import math
import multiprocessing
from pathlib import Path
import shutil
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table, vstack
from astropy.wcs import WCS

from .common import STAGE03_CODE, StagePaths, as_float_array, code_fingerprint
from .config import PipelineConfig, load_pipeline_config
from .pybdsf_tools import run_pybdsf
from .stage_01_detection import (
    scaled_noise, source_noise, passes_cuts,
    catalog_paths,
    edge_fractions,
    input_paths,
    stage_status as stage01_status,
)


STAGE_ID = "stage_03_completeness"
FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
REGIONS = ("all", "near_bright", "elsewhere")


@dataclass(frozen=True)
class InjectionConfig:
    n_realizations: int
    sources_per_realization: int
    peak_min_ujy_beam: float
    peak_max_ujy_beam: float
    intrinsic_fwhm_arcsec: tuple[float, ...]
    min_primary_beam: float
    edge_margin_arcsec: float
    min_separation_real_arcsec: float
    real_separation_major_axis_scale: float
    min_separation_injected_arcsec: float
    seed: int


@dataclass(frozen=True)
class CompletenessConfig:
    base: PipelineConfig
    results_dir: Path
    primary_beam_path: Path
    injection: InjectionConfig
    match_radius_arcsec: float
    match_radius_fwhm_fraction: float
    bright_peak_mjy: float
    near_bright_radius_arcmin: float
    flux_bin_edges_ujy: tuple[float, ...]
    snr_thresholds: tuple[float, ...]
    snr_bin_edges: tuple[float, ...]
    area_flux_grid_ujy: tuple[float, ...]
    run_inverted_image: bool
    workers: int
    source_path: Path

    def realization_payload(self) -> dict[str, Any]:
        """What the cached realizations depend on: images, the real detections
        they avoid, PyBDSF settings, injection settings and injection code."""
        return {
            "inputs": {
                "data_dir": self.base.portable_path(self.base.data_dir),
                "full_detection": self.base.full_detection_filename,
                "full_measurement": self.base.full_measurement_filename,
                "primary_beam": self.base.portable_path(self.primary_beam_path),
            },
            "stage01_detections": _stage01_fingerprint(self),
            "source_detection": asdict(self.base.source_detection),
            "injection": asdict(self.injection),
            "code": _injection_code_fingerprint(),
        }

    def analysis_payload(self) -> dict[str, Any]:
        """What the matching, statistics and figures depend on in addition."""
        settings = json.loads(self.source_path.read_text())
        for key in ("workers", "results_dir"):
            settings.pop(key, None)
        selection = self.base.catalog_selection
        return {
            "realizations": _signature(self.realization_payload()),
            "settings": settings,
            "selection": {
                "peak_snr_min": selection.peak_snr_min,
                "edge_radius_beams": selection.edge_radius_beams,
            },
            "stage01_catalogue": _table_fingerprint(
                catalog_paths(_stage01_layout(self), self.base)["catalogue_fits"], ("RA", "DEC", "Peak_flux")
            ),
            "code": code_fingerprint(STAGE03_CODE),
        }


def _signature(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _table_fingerprint(path: Path, columns: tuple[str, ...]) -> str | None:
    """sha256 of the values of some table columns (not of the file, whose header has dates)."""
    if not path.is_file():
        return None
    table = Table.read(path)
    digest = hashlib.sha256()
    for column in columns:
        digest.update(np.ascontiguousarray(as_float_array(table[column])).tobytes())
    return digest.hexdigest()


def _stage01_fingerprint(config: "CompletenessConfig") -> dict[str, str | None]:
    """Track the original detections and all three mosaic files."""
    stage01 = _stage01_layout(config)
    paths = input_paths(config.base)
    images = [paths["full_detection"], paths["full_measurement"], config.primary_beam_path]
    return {
        "srl": _table_fingerprint(catalog_paths(stage01, config.base)["srl_fits"], ("RA", "DEC", "Maj")),
        **{path.name: str((path.stat().st_size, path.stat().st_mtime_ns)) if path.is_file() else None for path in images},
    }


def _injection_code_fingerprint() -> dict[str, Any]:
    """sha256 of the functions that make a realization, and of the modules they call."""
    functions = (
        read_image, convolved_shape, gaussian_stamp, draw_injection_positions,
        _real_exclusion, run_realization, injection_mask, run_inverted, scaled_noise, source_noise,
    )
    source = "\n".join(inspect.getsource(function) for function in functions)
    return {
        "functions": hashlib.sha256(source.encode()).hexdigest(),
        "modules": code_fingerprint(("config", "pybdsf_tools")),
    }


def _increasing(values: Any, name: str) -> tuple[float, ...]:
    edges = tuple(float(value) for value in values)
    if len(edges) < 2 or any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError(f"{name} must contain at least two increasing values")
    return edges


def _without_comments(values: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if not key.startswith("_")}


def load_completeness_config(
    path: Path,
    *,
    project_root: Path,
    results_dir: Path | None = None,
) -> CompletenessConfig:
    """Load the Stage 03 JSON and the Stage 01 configuration it builds on."""
    path = Path(path).resolve()
    values = json.loads(path.read_text())
    base = load_pipeline_config(
        project_root / values["base_config"], project_root=project_root
    )
    injection = InjectionConfig(**_without_comments(values["injection"]))
    injection = replace(
        injection,
        intrinsic_fwhm_arcsec=tuple(float(s) for s in injection.intrinsic_fwhm_arcsec),
    )
    if injection.n_realizations < 1 or injection.sources_per_realization < 1:
        raise ValueError("injection counts must be positive")
    if not 0 < injection.peak_min_ujy_beam < injection.peak_max_ujy_beam:
        raise ValueError("injection peak range must satisfy 0 < min < max")
    if not injection.intrinsic_fwhm_arcsec or min(injection.intrinsic_fwhm_arcsec) < 0:
        raise ValueError("injection.intrinsic_fwhm_arcsec must list sizes >= 0")
    if injection.min_primary_beam != base.catalog_selection.min_primary_beam:
        raise ValueError("injection.min_primary_beam must match Stage 01")
    matching = values["matching"]
    bright_sources = values["bright_sources"]
    analysis = values["analysis"]
    cuts = _increasing(analysis["snr_thresholds"], "analysis.snr_thresholds")
    if not all(math.isfinite(c) and c > 0 for c in cuts) or base.catalog_selection.peak_snr_min not in cuts:
        raise ValueError("S/N thresholds must be finite, positive and include the reference cut")
    resolved_results = results_dir or project_root / values["results_dir"]
    return CompletenessConfig(
        base=base,
        results_dir=Path(resolved_results).resolve(),
        primary_beam_path=base.data_dir / base.full_primary_beam_filename,
        injection=injection,
        match_radius_arcsec=float(matching["match_radius_arcsec"]),
        match_radius_fwhm_fraction=float(matching.get("match_radius_fwhm_fraction", 0.0)),
        bright_peak_mjy=float(bright_sources["bright_peak_mjy"]),
        near_bright_radius_arcmin=float(bright_sources["near_bright_radius_arcmin"]),
        flux_bin_edges_ujy=_increasing(analysis["flux_bin_edges_ujy"], "analysis.flux_bin_edges_ujy"),
        snr_thresholds=cuts,
        snr_bin_edges=_increasing(analysis["snr_bin_edges"], "analysis.snr_bin_edges"),
        area_flux_grid_ujy=_increasing(analysis["area_flux_grid_ujy"], "analysis.area_flux_grid_ujy"),
        run_inverted_image=bool(values.get("run_inverted_image", True)),
        workers=max(1, int(values.get("workers", 1))),
        source_path=path,
    )


# ---------------------------------------------------------------------------
# Injection
# ---------------------------------------------------------------------------


def read_image(path: Path) -> tuple[np.ndarray, fits.Header]:
    """Read the primary HDU, keeping the original (possibly 4D) data shape."""
    with fits.open(path, memmap=False) as hdul:
        return np.array(hdul[0].data, dtype=np.float32), hdul[0].header.copy()


def convolved_shape(header: fits.Header, intrinsic_fwhm_arcsec: float) -> tuple[float, float, float]:
    """Convolved major and minor FWHM (arcsec) of a circular source, and its peak/total ratio.

    A circular Gaussian of FWHM θ convolved with the beam keeps the beam
    position angle and has axes sqrt(B² + θ²).  Its peak in Jy/beam is the
    total flux times (beam area / convolved area).
    """
    bmaj = header["BMAJ"] * 3600.0
    bmin = header["BMIN"] * 3600.0
    major = math.hypot(bmaj, intrinsic_fwhm_arcsec)
    minor = math.hypot(bmin, intrinsic_fwhm_arcsec)
    return major, minor, (bmaj * bmin) / (major * minor)


def gaussian_stamp(
    header: fits.Header,
    x_offset: float,
    y_offset: float,
    half_size: int,
    major_arcsec: float,
    minor_arcsec: float,
) -> np.ndarray:
    """Unit-peak elliptical Gaussian at the beam position angle on a pixel stamp.

    The position angle is measured from north through east.  With north
    along +y and east along -x (CDELT1 < 0), the major-axis direction in
    pixel coordinates is (-sin PA, cos PA).
    """
    pixel_arcsec = abs(header["CDELT2"]) * 3600.0
    sigma_major = major_arcsec / pixel_arcsec * FWHM_TO_SIGMA
    sigma_minor = minor_arcsec / pixel_arcsec * FWHM_TO_SIGMA
    pa = math.radians(header["BPA"])
    east_sign = -1.0 if header["CDELT1"] < 0 else 1.0
    grid = np.arange(-half_size, half_size + 1, dtype=float)
    dy, dx = np.meshgrid(grid - y_offset, grid - x_offset, indexing="ij")
    along_major = east_sign * dx * math.sin(pa) + dy * math.cos(pa)
    along_minor = -east_sign * dx * math.cos(pa) + dy * math.sin(pa)
    return np.exp(
        -0.5 * ((along_major / sigma_major) ** 2 + (along_minor / sigma_minor) ** 2)
    )


def draw_injection_positions(
    config: CompletenessConfig,
    realization: int,
    valid_mask: np.ndarray,
    wcs: WCS,
    real_coords: SkyCoord,
    real_exclusion_arcsec: np.ndarray,
    pixel_arcsec: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Separated pixel positions, log-uniform peaks (Jy/beam) and intrinsic sizes."""
    injection = config.injection
    rng = np.random.default_rng([injection.seed, realization])
    valid_y, valid_x = np.nonzero(valid_mask)
    min_injected_pix = injection.min_separation_injected_arcsec / pixel_arcsec

    xs: list[float] = []
    ys: list[float] = []
    attempts = 0
    while len(xs) < injection.sources_per_realization:
        attempts += 1
        if attempts > 200 * injection.sources_per_realization:
            raise RuntimeError("Could not place the requested number of sources")
        index = rng.integers(valid_x.size)
        x = valid_x[index] + rng.uniform(-0.5, 0.5)
        y = valid_y[index] + rng.uniform(-0.5, 0.5)
        if xs and np.min(np.hypot(np.asarray(xs) - x, np.asarray(ys) - y)) < min_injected_pix:
            continue
        coord = wcs.pixel_to_world(x, y)
        separation = coord.separation(real_coords).arcsec
        if np.any(separation < real_exclusion_arcsec):
            continue
        xs.append(x)
        ys.append(y)

    count = len(xs)
    log_peak = rng.uniform(
        math.log10(injection.peak_min_ujy_beam),
        math.log10(injection.peak_max_ujy_beam),
        size=count,
    )
    sizes = np.asarray(injection.intrinsic_fwhm_arcsec)
    # Equal numbers per size (up to the remainder), in random order.
    size_index = rng.permutation(np.arange(count) % sizes.size)
    return np.asarray(xs), np.asarray(ys), 10**log_peak * 1e-6, sizes[size_index]


def _realization_paths(layout: StagePaths, realization: int) -> dict[str, Path]:
    tag = f"r{realization:03d}"
    return {
        "injected": layout.catalogs / "realizations" / f"injected_{tag}.fits",
        "srl": layout.catalogs / "realizations" / f"srl_{tag}.fits",
        "work": layout.root / "work" / tag,
    }


def _real_exclusion(config: CompletenessConfig, real: Table) -> np.ndarray:
    return np.maximum(
        config.injection.min_separation_real_arcsec,
        config.injection.real_separation_major_axis_scale * as_float_array(real["Maj"]) * 3600.0,
    )


def run_realization(
    config: CompletenessConfig,
    layout: StagePaths,
    realization: int,
) -> int:
    """Inject, rerun PyBDSF and store the injected and recovered tables."""
    paths = _realization_paths(layout, realization)
    if paths["injected"].exists() and paths["srl"].exists():
        return realization

    inputs = input_paths(config.base)
    measurement, measurement_header = read_image(inputs["full_measurement"])
    detection, detection_header = read_image(inputs["full_detection"])
    primary_beam = np.squeeze(read_image(config.primary_beam_path)[0])
    wcs = WCS(measurement_header).celestial
    pixel_arcsec = abs(measurement_header["CDELT2"]) * 3600.0

    real = Table.read(catalog_paths(_stage01_layout(config), config.base)["srl_fits"])
    real_coords = SkyCoord(real["RA"], real["DEC"], unit="deg")

    valid_mask = injection_mask(config, np.squeeze(measurement), primary_beam, pixel_arcsec)
    valid_mask &= np.isfinite(np.squeeze(detection))
    xs, ys, peaks, sizes = draw_injection_positions(
        config, realization, valid_mask, wcs, real_coords, _real_exclusion(config, real), pixel_arcsec
    )

    measurement_2d = measurement.reshape(measurement.shape[-2:])
    detection_2d = detection.reshape(detection.shape[-2:])
    count = len(xs)
    pb_values, local_rms = scaled_noise(detection_2d, primary_beam, xs, ys)
    majors = np.empty(count)
    minors = np.empty(count)
    totals = np.empty(count)
    for index, (x, y, peak, size) in enumerate(zip(xs, ys, peaks, sizes)):
        major, minor, peak_per_flux = convolved_shape(measurement_header, float(size))
        majors[index], minors[index] = major, minor
        totals[index] = peak / peak_per_flux
        half_size = int(math.ceil(4 * major / pixel_arcsec))
        xc, yc = int(round(x)), int(round(y))
        stamp = gaussian_stamp(measurement_header, x - xc, y - yc, half_size, major, minor).astype(np.float32)
        # Clip both slices when a valid PB pixel lies near the FITS boundary.
        height, width = detection_2d.shape
        y0, x0 = yc - half_size, xc - half_size
        y1, x1 = min(height, yc + half_size + 1), min(width, xc + half_size + 1)
        window = np.s_[max(0, y0):y1, max(0, x0):x1]
        stamp = stamp[max(0, -y0):y1-y0, max(0, -x0):x1-x0]
        # NaN pixels (outside the mosaic) stay NaN because NaN + value = NaN.
        measurement_2d[window] += np.float32(peak) * stamp
        detection_2d[window] += np.float32(peak * pb_values[index]) * stamp

    coords = wcs.pixel_to_world(xs, ys)

    injected = Table()
    injected["realization"] = np.full(count, realization, dtype=np.int32)
    injected["inj_id"] = np.arange(count, dtype=np.int32)
    injected["x_pix"] = xs
    injected["y_pix"] = ys
    injected["RA"] = coords.ra.deg
    injected["DEC"] = coords.dec.deg
    injected["fwhm_intrinsic_arcsec"] = sizes
    injected["maj_conv_arcsec"] = majors
    injected["min_conv_arcsec"] = minors
    injected["S_inj_Jy"] = totals
    injected["peak_inj_Jybeam"] = peaks
    injected["pb"] = pb_values
    injected["local_rms_Jybeam"] = local_rms
    injected["snr_inj"] = peaks / local_rms

    work = paths["work"]
    work.mkdir(parents=True, exist_ok=True)
    measurement_file = work / "measurement_injected.fits"
    detection_file = work / "detection_injected.fits"
    fits.writeto(measurement_file, measurement, measurement_header, overwrite=True)
    fits.writeto(detection_file, detection, detection_header, overwrite=True)
    try:
        image = run_pybdsf(
            measurement_file,
            detection_file,
            config.base.source_detection,
            work,
            quiet=True,
        )
        srl_tmp = work / "srl.fits"
        image.write_catalog(
            format="fits", catalog_type="srl", outfile=str(srl_tmp), clobber=True
        )
        paths["srl"].parent.mkdir(parents=True, exist_ok=True)
        # Write the injected table last so its presence marks completion.
        rows = Table.read(srl_tmp)
        rows["PB_rec"], rows["scaled_rms"] = source_noise(rows, detection_2d, primary_beam, wcs)
        rows.write(paths["srl"], overwrite=True)
        injected.write(paths["injected"], overwrite=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return realization


def injection_mask(
    config: CompletenessConfig,
    measurement: np.ndarray,
    primary_beam: np.ndarray,
    pixel_arcsec: float,
) -> np.ndarray:
    """Pixels where a source can be injected without touching the mosaic edge."""
    from scipy.ndimage import distance_transform_edt

    finite = np.isfinite(measurement) & np.isfinite(primary_beam)
    margin = config.injection.edge_margin_arcsec / pixel_arcsec
    if margin:
        finite = distance_transform_edt(finite) > margin
    return finite & (primary_beam >= config.injection.min_primary_beam)


def run_inverted(config: CompletenessConfig, layout: StagePaths) -> Path:
    """Run PyBDSF on the sign-inverted images for the false-detection count."""
    output = layout.catalogs / "inverted_srl.fits"
    if output.exists():
        return output
    inputs = input_paths(config.base)
    work = layout.root / "work" / "inverted"
    work.mkdir(parents=True, exist_ok=True)
    try:
        for role, name in (
            ("full_measurement", "measurement_inverted.fits"),
            ("full_detection", "detection_inverted.fits"),
        ):
            data, header = read_image(inputs[role])
            fits.writeto(work / name, -data, header, overwrite=True)
        image = run_pybdsf(
            work / "measurement_inverted.fits",
            work / "detection_inverted.fits",
            config.base.source_detection,
            work,
            quiet=True,
        )
        tmp = work / "srl.fits"
        image.write_catalog(format="fits", catalog_type="srl", outfile=str(tmp), clobber=True)
        layout.catalogs.mkdir(parents=True, exist_ok=True)
        shutil.copy(tmp, output)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return output


def _stage01_layout(config: CompletenessConfig) -> StagePaths:
    return StagePaths.from_root(config.base.results_dir, create=False)


# ---------------------------------------------------------------------------
# Selection, matching and distance to bright sources
# ---------------------------------------------------------------------------


def automatic_selection(config: CompletenessConfig, srl: Table) -> dict[str, np.ndarray]:
    """Use the realization's F2 noise for recoveries. MAD is invariant under sign reversal."""
    selection = config.base.catalog_selection
    if not len(srl):
        empty = np.array([])
        return dict(snr=empty, pb=empty, edge_fraction=empty, selected=empty.astype(bool))
    if "scaled_rms" in srl.colnames:
        pb, rms = as_float_array(srl["PB_rec"]), as_float_array(srl["scaled_rms"])
    else:
        path = input_paths(config.base)["full_detection"]
        pb, rms = source_noise(srl, fits.getdata(path).squeeze(),
                               fits.getdata(config.primary_beam_path).squeeze(), WCS(fits.getheader(path)).celestial)
    snr = as_float_array(srl["Peak_flux"]) / rms
    edge = edge_fractions(config.base, srl)
    return {
        "snr": snr,
        "pb": pb,
        "edge_fraction": edge,
        "selected": passes_cuts(selection, snr, pb),
    }


def bright_coords(config: CompletenessConfig) -> SkyCoord:
    """Stage 01 catalogue sources brighter than the bright-source peak."""
    catalogue = Table.read(catalog_paths(_stage01_layout(config), config.base)["catalogue_fits"])
    bright = as_float_array(catalogue["Peak_flux"]) * 1e3 > config.bright_peak_mjy
    return SkyCoord(catalogue["RA"][bright], catalogue["DEC"][bright], unit="deg")


def bright_separation(ra: Any, dec: Any, bright: SkyCoord) -> np.ndarray:
    """Distance (arcmin) to the nearest bright source other than the position itself."""
    if len(ra) == 0 or len(bright) == 0:
        return np.full(len(ra), np.inf)
    coords = SkyCoord(ra, dec, unit="deg")
    arcmin = np.stack([coords.separation(b).arcmin for b in bright])
    arcmin[arcmin < 1e-3] = np.inf
    return arcmin.min(axis=0)


def near_bright_source(config: CompletenessConfig, ra: Any, dec: Any, bright: SkyCoord) -> np.ndarray:
    """True within near_bright_radius_arcmin of a bright source (the source itself excluded)."""
    return bright_separation(ra, dec, bright) < config.near_bright_radius_arcmin


def match_realization(config: CompletenessConfig, injected: Table, srl: Table) -> Table:
    """Attach the nearest recovered PyBDSF source to each injected source."""
    out = injected.copy()
    count = len(out)
    out["match_radius_arcsec"] = np.maximum(
        config.match_radius_arcsec,
        config.match_radius_fwhm_fraction * np.asarray(out["maj_conv_arcsec"]),
    )
    out["recovered"] = np.zeros(count, dtype=bool)
    out["in_catalog"] = np.zeros(count, dtype=bool)
    for column in (
        "sep_arcsec", "dra_arcsec", "ddec_arcsec", "S_total_Jy", "S_peak_Jybeam",
        "E_peak_Jybeam", "snr_rec", "pb_rec", "maj_rec_arcsec", "edge_fraction",
    ):
        out[column] = np.full(count, np.nan)
    out["S_Code"] = np.full(count, " ", dtype="U1")
    if len(srl) == 0:
        return out
    injected_coords = SkyCoord(out["RA"], out["DEC"], unit="deg")
    srl_coords = SkyCoord(srl["RA"], srl["DEC"], unit="deg")
    index, separation, _ = injected_coords.match_to_catalog_sky(srl_coords)
    matched = separation.arcsec <= np.asarray(out["match_radius_arcsec"])
    rows = srl[index]
    choice = automatic_selection(config, rows)
    dra, ddec = injected_coords.spherical_offsets_to(srl_coords[index])
    out["recovered"] = matched
    out["in_catalog"] = matched & choice["selected"]

    def keep(values: np.ndarray) -> np.ndarray:
        return np.where(matched, values, np.nan)

    out["sep_arcsec"] = keep(separation.arcsec)
    out["dra_arcsec"] = keep(dra.arcsec)
    out["ddec_arcsec"] = keep(ddec.arcsec)
    out["S_total_Jy"] = keep(as_float_array(rows["Total_flux"]))
    out["S_peak_Jybeam"] = keep(as_float_array(rows["Peak_flux"]))
    out["E_peak_Jybeam"] = keep(as_float_array(rows["E_Peak_flux"]))
    out["snr_rec"] = keep(choice["snr"])
    out["maj_rec_arcsec"] = keep(as_float_array(rows["Maj"]) * 3600.0)
    out["pb_rec"] = keep(choice["pb"])
    out["edge_fraction"] = keep(choice["edge_fraction"])
    out["S_Code"] = np.where(matched, np.char.strip(np.asarray(rows["S_Code"], dtype=str)), " ")
    return out


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def wilson_interval(successes: np.ndarray, trials: np.ndarray, z: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score interval (z=1 gives the 68% interval) for a binomial fraction."""
    trials = np.asarray(trials, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = successes / trials
        denominator = 1 + z**2 / trials
        centre = (p + z**2 / (2 * trials)) / denominator
        half = z * np.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denominator
    return centre - half, centre + half


def binned_fraction(values: np.ndarray, flags: dict[str, np.ndarray], edges: tuple[float, ...]) -> Table:
    """Fraction of sources with each flag set, per bin of ``values``."""
    edges_array = np.asarray(edges)
    bin_index = np.digitize(values, edges_array) - 1
    nbins = len(edges_array) - 1
    table = Table()
    table["bin_lo"] = edges_array[:-1]
    table["bin_hi"] = edges_array[1:]
    table["bin_centre"] = np.sqrt(edges_array[:-1] * edges_array[1:])
    n = np.array([np.sum(bin_index == i) for i in range(nbins)])
    table["n_injected"] = n
    for name, flag in flags.items():
        k = np.array([np.sum(flag[bin_index == i]) for i in range(nbins)])
        lo, hi = wilson_interval(k, n)
        table[f"n_{name}"] = k
        with np.errstate(invalid="ignore", divide="ignore"):
            table[f"f_{name}"] = k / n
        table[f"f_{name}_lo"] = lo
        table[f"f_{name}_hi"] = hi
    return table


def interpolate_threshold(table: Table, column: str, level: float, min_count: int = 10) -> float:
    """Bin centre (log-interpolated) where a fraction first reaches ``level``."""
    x = np.log10(np.asarray(table["bin_centre"], dtype=float))
    y = np.asarray(table[column], dtype=float)
    good = np.isfinite(y) & (np.asarray(table["n_injected"]) >= min_count)
    x, y = x[good], y[good]
    above = np.nonzero(y >= level)[0]
    if above.size == 0:
        return float("nan")
    i = above[0]
    if i == 0:
        return float(10 ** x[0])
    fraction = (level - y[i - 1]) / (y[i] - y[i - 1])
    return float(10 ** (x[i - 1] + fraction * (x[i] - x[i - 1])))


def _size_label(size: float) -> str:
    return "point" if size == 0 else f"{size:g}arcsec"


def completeness_tables(config: CompletenessConfig, matched: Table) -> tuple[Table, Table]:
    """Completeness vs total flux (per size and region) and vs injected peak S/N (per size)."""
    flags_all = {
        "recovered": np.asarray(matched["recovered"]),
        "in_catalog": np.asarray(matched["in_catalog"]),
    }
    flux = np.asarray(matched["S_inj_Jy"]) * 1e6
    snr = np.asarray(matched["snr_inj"])
    size = np.asarray(matched["fwhm_intrinsic_arcsec"])
    near = np.asarray(matched["near_bright_source"])
    flux_parts, snr_parts = [], []
    for s in config.injection.intrinsic_fwhm_arcsec:
        for region in REGIONS:
            sel = size == s
            if region == "near_bright":
                sel = sel & near
            elif region == "elsewhere":
                sel = sel & ~near
            part = binned_fraction(flux[sel], {k: v[sel] for k, v in flags_all.items()}, config.flux_bin_edges_ujy)
            part.add_column(_size_label(s), name="size", index=0)
            part.add_column(region, name="region", index=1)
            flux_parts.append(part)
    for s in (*config.injection.intrinsic_fwhm_arcsec, None):
        sel = np.ones(len(matched), dtype=bool) if s is None else size == s
        part = binned_fraction(snr[sel], {k: v[sel] for k, v in flags_all.items()}, config.snr_bin_edges)
        part.add_column("all sizes" if s is None else _size_label(s), name="size", index=0)
        snr_parts.append(part)
    return vstack(flux_parts), vstack(snr_parts)


def recovery_table(config: CompletenessConfig, matched: Table) -> Table:
    """Flux and position recovery of matched sources per size and injected S/N bin."""
    rows = []
    rec = matched[np.asarray(matched["recovered"])]
    edges = np.asarray(config.snr_bin_edges)
    for s in config.injection.intrinsic_fwhm_arcsec:
        part = rec[np.asarray(rec["fwhm_intrinsic_arcsec"]) == s]
        index = np.digitize(np.asarray(part["snr_inj"]), edges) - 1
        for i in range(len(edges) - 1):
            sel = part[index == i]
            row: dict[str, Any] = {
                "size": _size_label(s),
                "snr_lo": edges[i],
                "snr_hi": edges[i + 1],
                "n_recovered": len(sel),
            }
            ratios = {
                "total_ratio": np.asarray(sel["S_total_Jy"]) / np.asarray(sel["S_inj_Jy"]),
                "peak_ratio": np.asarray(sel["S_peak_Jybeam"]) / np.asarray(sel["peak_inj_Jybeam"]),
            }
            for name, values in ratios.items():
                for label, q in (("p16", 16), ("median", 50), ("p84", 84)):
                    row[f"{name}_{label}"] = float(np.percentile(values, q)) if len(sel) else np.nan
            for name in ("sep_arcsec", "dra_arcsec", "ddec_arcsec"):
                row[f"median_{name}"] = float(np.median(sel[name])) if len(sel) else np.nan
            row["rms_dra_arcsec"] = float(np.sqrt(np.mean(np.square(sel["dra_arcsec"])))) if len(sel) else np.nan
            row["rms_ddec_arcsec"] = float(np.sqrt(np.mean(np.square(sel["ddec_arcsec"])))) if len(sel) else np.nan
            rows.append(row)
    return Table(rows=rows)


def threshold_completeness(config, matched):
    """Reuse identical trials for every final cut, leaving reference flags intact."""
    flux_parts, snr_parts, limits = [], [], []
    trials = matched.copy()
    eligible = trials["recovered"] & (trials["pb_rec"] >= config.injection.min_primary_beam)
    for cut in config.snr_thresholds:
        trials["in_catalog"] = eligible & np.isfinite(trials["snr_rec"]) & (trials["snr_rec"] > cut)
        flux, snr = completeness_tables(config, trials)
        flux["cut"] = snr["cut"] = cut
        flux_parts.append(flux)
        snr_parts.append(snr)
        for group in flux.group_by(["size", "region"]).groups:
            limits.append((cut, group["size"][0], group["region"][0],
                           interpolate_threshold(group, "f_in_catalog", 0.5),
                           interpolate_threshold(group, "f_in_catalog", 0.9)))
    return vstack(flux_parts), vstack(snr_parts), Table(rows=limits, names=(
        "cut", "size", "region", "C50_ujy", "C90_ujy"))


def reliability_table(config: CompletenessConfig, real: Table, inverted: Table, bright: SkyCoord) -> tuple[Table, Table]:
    """Selected real and inverted-image detections per S/N bin, overall and per region.

    Both lists pass the automatic selection apart from the S/N cut, so the
    bins below the cut show what a lower cut would let in.
    """
    edges = np.asarray(config.snr_bin_edges)
    parts = []
    cumulative = []
    lists = {}
    for name, table in (("real", real), ("inverted", inverted)):
        choice = automatic_selection(config, table)
        valid = (choice["pb"] >= config.injection.min_primary_beam) & np.isfinite(choice["snr"])
        near = near_bright_source(config, table["RA"], table["DEC"], bright)
        lists[name] = (choice["snr"][valid], near[valid])
    for region in REGIONS:
        counts = {}
        above = {}
        for name, (snr, near) in lists.items():
            sel = np.ones(snr.size, dtype=bool) if region == "all" else (near if region == "near_bright" else ~near)
            counts[name], _ = np.histogram(snr[sel], bins=edges)
            above[name] = [np.count_nonzero(snr[sel] > c) for c in config.snr_thresholds]
        for cut, pos, neg in zip(config.snr_thresholds, above["real"], above["inverted"]):
            false = neg / pos if pos else np.nan
            cumulative.append((region, cut, pos, neg, false, np.clip(1 - false, 0, 1)))
        part = Table()
        part["region"] = np.full(len(edges) - 1, region)
        part["snr_lo"] = edges[:-1]
        part["snr_hi"] = edges[1:]
        part["n_real"] = counts["real"]
        part["n_inverted"] = counts["inverted"]
        with np.errstate(invalid="ignore", divide="ignore"):
            part["false_fraction"] = counts["inverted"] / counts["real"]
            part["reliability"] = np.clip(1 - counts["inverted"] / counts["real"], 0, 1)
        parts.append(part)
    return vstack(parts), Table(rows=cumulative, names=(
        "region", "cut", "n_real", "n_inverted", "false_fraction", "reliability"))


def effective_area(config: CompletenessConfig, bright: SkyCoord) -> tuple[Table, dict[str, float]]:
    """Exact footprint area, with sensitivity and bright regions sampled on a grid."""
    inputs = input_paths(config.base)
    path = inputs["full_measurement"]
    header = fits.getheader(path)
    flat = fits.getdata(inputs["full_detection"]).squeeze()
    pb = fits.getdata(config.primary_beam_path).squeeze()
    footprint = np.isfinite(flat) & np.isfinite(fits.getdata(path).squeeze())
    footprint &= np.isfinite(pb) & (pb >= config.injection.min_primary_beam)
    pixel_deg2 = abs(header["CDELT1"] * header["CDELT2"])
    area_deg2 = np.count_nonzero(footprint) * pixel_deg2
    cut = config.base.catalog_selection.peak_snr_min
    wcs = WCS(header).celestial
    step = 24
    yy, xx = np.mgrid[0:flat.shape[0]:step, 0:flat.shape[1]:step]
    coarse_foot = footprint[yy, xx]
    _, coarse_rms = scaled_noise(flat, pb, xx[coarse_foot], yy[coarse_foot])
    values = coarse_rms[np.isfinite(coarse_rms)]
    world = wcs.pixel_to_world(xx[coarse_foot], yy[coarse_foot])
    near = near_bright_source(config, world.ra.deg, world.dec.deg, bright)
    coarse_deg2 = area_deg2 / coarse_rms.size

    table = Table()
    grid = np.asarray(config.area_flux_grid_ujy)
    table["S_ujy"] = grid
    table["area_deg2"] = [np.sum(values * cut < s * 1e-6) * coarse_deg2 for s in grid]
    table["area_fraction"] = np.asarray(table["area_deg2"]) / area_deg2
    table["area_near_bright_deg2"] = [np.sum((coarse_rms * cut < s * 1e-6) & near) * coarse_deg2 for s in grid]
    table["area_elsewhere_deg2"] = [np.sum((coarse_rms * cut < s * 1e-6) & ~near) * coarse_deg2 for s in grid]
    info = {
        "footprint_deg2": float(area_deg2),
        "near_bright_deg2": float(np.sum(near) * coarse_deg2),
        "median_rms_ujy": float(np.median(values) * 1e6),
        "rms_p10_ujy": float(np.percentile(values, 10) * 1e6),
        "rms_p90_ujy": float(np.percentile(values, 90) * 1e6),
    }
    return table, info


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _errorbar(axis, table: Table, flag: str, **kwargs) -> None:
    x = np.asarray(table["bin_centre"])
    y = np.asarray(table[f"f_{flag}"])
    lo = np.asarray(table[f"f_{flag}_lo"])
    hi = np.asarray(table[f"f_{flag}_hi"])
    good = np.asarray(table["n_injected"]) > 0
    # Wilson bounds can differ from y by -1e-17 at f = 0 or 1.
    yerr = np.nan_to_num(np.clip([y - lo, hi - y], 0, None))[:, good]
    kwargs.setdefault("ls", "-")
    axis.errorbar(x[good], y[good], yerr=yerr, fmt="o", ms=3.5, lw=1.2, capsize=0, **kwargs)


def _plain_log_ticks(axis) -> None:
    """Log x axis labelled with plain numbers at 1, 2, 5 x 10^n, no minor labels."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    axis.set_xscale("log")
    axis.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.xaxis.set_minor_formatter(NullFormatter())


def _finish_fraction_axis(axis, xlabel: str) -> None:
    _plain_log_ticks(axis)
    axis.set_ylim(-0.03, 1.05)
    for level in (0.5, 0.9):
        axis.axhline(level, ls=":", color="0.6", lw=0.8)
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Completeness")


def _save(fig, figures: Path, stem: str) -> list[Path]:
    outputs = []
    for suffix in ("png", "pdf"):
        path = figures / f"{stem}.{suffix}"
        fig.savefig(path, dpi=200)
        outputs.append(path)
    plt.close(fig)
    return outputs


def plot_completeness(
    config: CompletenessConfig,
    flux_table: Table,
    snr_table: Table,
    reliability: Table | None,
    figures: Path,
) -> list[Path]:
    """Completeness by size, near and away from bright sources, and the false-detection fraction."""
    snr_cut = config.base.catalog_selection.peak_snr_min
    sizes = [_size_label(s) for s in config.injection.intrinsic_fwhm_arcsec]
    colours = {label: f"C{i}" for i, label in enumerate(sizes)}
    names = {label: ("point source" if label == "point" else f"FWHM {label.replace('arcsec', '')}″") for label in sizes}

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
    ax = axes[0, 0]
    for label in sizes:
        part = flux_table[(flux_table["size"] == label) & (flux_table["region"] == "all")]
        _errorbar(ax, part, "in_catalog", color=colours[label], label=names[label])
    _finish_fraction_axis(ax, r"Injected total flux density [$\mu$Jy]")
    ax.set_title("Catalogue completeness by intrinsic size", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[0, 1]
    for label in sizes:
        part = snr_table[snr_table["size"] == label]
        _errorbar(ax, part, "in_catalog", color=colours[label], label=names[label])
    ax.axvline(snr_cut, ls="--", color="0.4", lw=0.8)
    _finish_fraction_axis(ax, "Injected peak S/N (peak / local rms)")
    ax.set_title("Catalogue completeness vs injected peak S/N", fontsize=10)

    ax = axes[1, 0]
    point = sizes[0]
    radius = f"{config.near_bright_radius_arcmin:g}′"
    for region, style, where in (("elsewhere", "-", f"> {radius} from bright sources"), ("near_bright", "--", f"< {radius} from bright sources")):
        part = flux_table[(flux_table["size"] == point) & (flux_table["region"] == region)]
        _errorbar(ax, part, "recovered", color="C7", ls=style, label=f"PyBDSF detection, {where}")
        _errorbar(ax, part, "in_catalog", color="C3", ls=style, label=f"catalogued, {where}")
    _finish_fraction_axis(ax, r"Injected flux density [$\mu$Jy]")
    ax.set_title(f"{names[point].capitalize()}s near and away from bright sources", fontsize=10)
    ax.legend(fontsize=7, loc="lower right")

    ax = axes[1, 1]
    if reliability is not None:
        labels = {"all": "all", "elsewhere": f"> {radius} from bright sources", "near_bright": f"< {radius} from bright sources"}
        for region, colour in (("all", "k"), ("elsewhere", "C0"), ("near_bright", "C3")):
            part = reliability[reliability["region"] == region]
            centre = np.sqrt(np.asarray(part["snr_lo"]) * np.asarray(part["snr_hi"]))
            n_real = np.asarray(part["n_real"])
            frac = np.asarray(part["false_fraction"], dtype=float)
            good = n_real > 0
            ax.plot(centre[good], frac[good], "o-", ms=3.5, color=colour, label=labels[region])
        ax.axvline(snr_cut, ls="--", color="0.4", lw=0.8)
        ax.axhline(1, ls=":", color="0.6", lw=0.8)
        _plain_log_ticks(ax)
        ax.set_yscale("symlog", linthresh=0.01)
        ax.set_ylim(0, 3)
        ax.set_xlabel("Fitted peak S/N")
        ax.set_ylabel("Inverted / real detections")
        ax.set_title("False-detection fraction (inverted image)", fontsize=10)
        ax.legend(fontsize=8)
    else:
        ax.axis("off")
    fig.tight_layout()
    return _save(fig, figures, "completeness")


def plot_recovery(config: CompletenessConfig, matched: Table, recovery: Table, figures: Path) -> list[Path]:
    """Flux boosting and position accuracy of recovered sources."""
    snr_cut = config.base.catalog_selection.peak_snr_min
    sizes = [_size_label(s) for s in config.injection.intrinsic_fwhm_arcsec]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for i, label in enumerate(sizes):
        part = recovery[(recovery["size"] == label) & (recovery["n_recovered"] >= 10)]
        centre = np.sqrt(np.asarray(part["snr_lo"]) * np.asarray(part["snr_hi"]))
        name = "point source" if label == "point" else f"FWHM {label.replace('arcsec', '')}″"
        for ax, column in ((axes[0], "total_ratio"), (axes[1], "peak_ratio")):
            ax.plot(centre, part[f"{column}_median"], "o-", ms=3.5, color=f"C{i}", label=name)
            ax.fill_between(centre, part[f"{column}_p16"], part[f"{column}_p84"], color=f"C{i}", alpha=0.12)
        axes[2].plot(centre, np.hypot(part["rms_dra_arcsec"], part["rms_ddec_arcsec"]), "o-", ms=3.5, color=f"C{i}", label=name)
    for ax, ylabel in (
        (axes[0], r"S$_{\rm total}$ (PyBDSF) / S$_{\rm inj}$"),
        (axes[1], r"S$_{\rm peak}$ (PyBDSF) / peak$_{\rm inj}$"),
    ):
        ax.axhline(1, color="k", lw=0.8)
        ax.set_ylim(0.3, 2.5)
        ax.set_ylabel(ylabel)
    axes[2].set_ylabel("rms position offset [arcsec]")
    axes[2].set_yscale("log")
    for ax in axes:
        _plain_log_ticks(ax)
        ax.axvline(snr_cut, ls="--", color="0.4", lw=0.8)
        ax.set_xlabel("Injected peak S/N")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Total flux recovery (median, 16–84%)", fontsize=10)
    axes[1].set_title("Peak recovery (median, 16–84%)", fontsize=10)
    axes[2].set_title("Positional accuracy", fontsize=10)
    fig.tight_layout()
    return _save(fig, figures, "flux_recovery")


def plot_area(area: Table, figures: Path, snr_cut: float, radius_arcmin: float) -> list[Path]:
    fig, ax = plt.subplots(figsize=(5, 3.8))
    ax.plot(area["S_ujy"], area["area_deg2"] * 3600, "k-o", ms=3.5, label="all")
    ax.plot(area["S_ujy"], area["area_elsewhere_deg2"] * 3600, "C0--", label=f"> {radius_arcmin:g}′ from bright sources")
    ax.plot(area["S_ujy"], area["area_near_bright_deg2"] * 3600, "C3--", label=f"< {radius_arcmin:g}′ from bright sources")
    _plain_log_ticks(ax)
    ax.set_xlabel(r"Point-source flux density S [$\mu$Jy]")
    ax.set_ylabel(f"Area with {snr_cut:g} × rms < S [arcmin²]")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, figures, "effective_area")


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def analyse(config: CompletenessConfig, layout: StagePaths) -> dict[str, Any]:
    """Combine all realizations into completeness and reliability products."""
    snr_cut = config.base.catalog_selection.peak_snr_min
    bright = bright_coords(config)
    tables = []
    for realization in range(config.injection.n_realizations):
        paths = _realization_paths(layout, realization)
        tables.append(match_realization(config, Table.read(paths["injected"]), Table.read(paths["srl"])))
    matched = vstack(tables)
    sep_bright = bright_separation(matched["RA"], matched["DEC"], bright)
    matched["sep_bright_arcmin"] = np.where(np.isfinite(sep_bright), sep_bright, np.nan)
    matched["near_bright_source"] = sep_bright < config.near_bright_radius_arcmin
    matched.write(layout.catalogs / "injected_recovered.fits", overwrite=True)

    flux_table, snr_table = completeness_tables(config, matched)
    flux_table.write(layout.catalogs / "completeness_vs_flux.csv", overwrite=True)
    snr_table.write(layout.catalogs / "completeness_vs_snr.csv", overwrite=True)
    for suffix, table in zip(("flux", "snr", "limits"), threshold_completeness(config, matched)):
        table.write(layout.catalogs / f"threshold_{suffix}.csv", overwrite=True)
    recovery = recovery_table(config, matched)
    recovery.write(layout.catalogs / "recovery_vs_snr.csv", overwrite=True)
    area, area_info = effective_area(config, bright)
    area.write(layout.catalogs / "effective_area.csv", overwrite=True)

    reliability = None
    inverted_path = layout.catalogs / "inverted_srl.fits"
    real = Table.read(catalog_paths(_stage01_layout(config), config.base)["srl_fits"])
    if config.run_inverted_image and inverted_path.exists():
        inverted = Table.read(inverted_path)
        reliability, cumulative = reliability_table(config, real, inverted, bright)
        cumulative.write(layout.catalogs / "threshold_reliability.csv", overwrite=True)
        reliability.write(layout.catalogs / "reliability_vs_snr.csv", overwrite=True)

    plot_completeness(config, flux_table, snr_table, reliability, layout.figures)
    plot_recovery(config, matched, recovery, layout.figures)
    plot_area(area, layout.figures, snr_cut, config.near_bright_radius_arcmin)

    summary: dict[str, Any] = {
        "stage_id": STAGE_ID,
        "n_injected": len(matched),
        "n_recovered": int(np.sum(matched["recovered"])),
        "n_in_catalog": int(np.sum(matched["in_catalog"])),
        "n_near_bright_source": int(np.sum(matched["near_bright_source"])),
        "n_bright_sources": len(bright),
        "catalog_snr_cut": snr_cut,
        "min_primary_beam": config.injection.min_primary_beam,
        "match_radius": {
            "arcsec": config.match_radius_arcsec,
            "fwhm_fraction": config.match_radius_fwhm_fraction,
        },
        "thresholds": {},
        "flux_recovery": {},
        "area": area_info,
    }
    for s in config.injection.intrinsic_fwhm_arcsec:
        label = _size_label(s)
        entry: dict[str, Any] = {}
        for region in REGIONS:
            part = flux_table[(flux_table["size"] == label) & (flux_table["region"] == region)]
            for name in ("recovered", "in_catalog"):
                for level in (0.5, 0.9):
                    entry[f"flux_ujy_{name}_{int(level * 100)}pct_{region}"] = interpolate_threshold(part, f"f_{name}", level)
        part = snr_table[snr_table["size"] == label]
        for level in (0.5, 0.9):
            entry[f"snr_in_catalog_{int(level * 100)}pct"] = interpolate_threshold(part, "f_in_catalog", level)
        summary["thresholds"][label] = entry

        rec = matched[np.asarray(matched["recovered"]) & (np.asarray(matched["fwhm_intrinsic_arcsec"]) == s)]
        snr_inj = np.asarray(rec["snr_inj"])
        fr: dict[str, Any] = {}
        for name, lo, hi in (("snr_5_7", 5, 7), ("snr_7_10", 7, 10), ("snr_ge_10", 10, np.inf)):
            sel = rec[(snr_inj >= lo) & (snr_inj < hi)]
            fr[name] = {
                "n": len(sel),
                "median_total_over_injected": float(np.median(sel["S_total_Jy"] / sel["S_inj_Jy"])) if len(sel) else None,
                "median_peak_over_injected": float(np.median(sel["S_peak_Jybeam"] / sel["peak_inj_Jybeam"])) if len(sel) else None,
                "rms_offset_arcsec": float(np.sqrt(np.mean(sel["dra_arcsec"] ** 2 + sel["ddec_arcsec"] ** 2))) if len(sel) else None,
            }
        summary["flux_recovery"][label] = fr

    if reliability is not None:
        inv = {}
        for region in REGIONS:
            part = cumulative[cumulative["region"] == region]
            above = np.asarray(part["cut"]) == snr_cut
            inv[region] = {
                "n_real_above_cut": int(np.sum(part["n_real"][above])),
                "n_inverted_above_cut": int(np.sum(part["n_inverted"][above])),
            }
        inverted = Table.read(inverted_path)
        choice = automatic_selection(config, inverted)
        inv["n_inverted_detections"] = len(inverted)
        valid = np.isfinite(choice["snr"]) & (choice["pb"] >= config.injection.min_primary_beam)
        inv["max_inverted_snr"] = float(np.max(choice["snr"][valid])) if valid.any() else None
        inv["inverted_selected"] = [
            {
                "ra": float(row["RA"]),
                "dec": float(row["DEC"]),
                "snr": float(s),
                "near_bright_source": bool(z),
            }
            for row, s, z in zip(
                inverted[choice["selected"]],
                choice["snr"][choice["selected"]],
                near_bright_source(config, inverted["RA"][choice["selected"]], inverted["DEC"][choice["selected"]], bright),
            )
        ]
        summary["inverted_image"] = inv
    write_summary(config, summary, flux_table, layout)
    return summary


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    return f"{value:.{digits}f}"


def write_summary(config: CompletenessConfig, summary: dict[str, Any], flux_table: Table, layout: StagePaths) -> None:
    (layout.root / "completeness_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    cut = summary["catalog_snr_cut"]
    area = summary["area"]
    lines = [
        "# Stage 03: completeness and reliability",
        "",
        f"- Injected sources: {summary['n_injected']} "
        f"({config.injection.n_realizations} realizations × {config.injection.sources_per_realization}), "
        f"intrinsic FWHM {', '.join(f'{s:g}' for s in config.injection.intrinsic_fwhm_arcsec)}″ in equal numbers; "
        f"injected peak {config.injection.peak_min_ujy_beam:g}–{config.injection.peak_max_ujy_beam:g} µJy/beam, log-uniform.",
        f"- Recovered by PyBDSF: {summary['n_recovered']}; catalogued (peak S/N > {cut:g} and PB ≥ "
        f"{summary['min_primary_beam']:g}): {summary['n_in_catalog']}.",
        f"- Within {config.near_bright_radius_arcmin:g}′ of the {summary['n_bright_sources']} bright sources "
        f"(peak > {config.bright_peak_mjy:g} mJy/beam; `near_bright_source`): {summary['n_near_bright_source']} injected sources.",
        f"- Footprint {area['footprint_deg2'] * 3600:.1f} arcmin², of which {area['near_bright_deg2'] * 3600:.1f} arcmin² near bright sources; "
        f"rms (PB-corrected) median {area['median_rms_ujy']:.1f} µJy/beam, 10–90% {area['rms_p10_ujy']:.1f}–{area['rms_p90_ujy']:.1f}.",
        "",
        "## Flux density at 50% and 90% catalogue completeness [µJy]",
        "",
        "| Intrinsic FWHM | all 50% | all 90% | elsewhere 50% | elsewhere 90% | near bright 50% | near bright 90% | peak S/N 50% | peak S/N 90% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, entry in summary["thresholds"].items():
        lines.append(
            f"| {label} | {_fmt(entry['flux_ujy_in_catalog_50pct_all'])} | {_fmt(entry['flux_ujy_in_catalog_90pct_all'])} | "
            f"{_fmt(entry['flux_ujy_in_catalog_50pct_elsewhere'])} | {_fmt(entry['flux_ujy_in_catalog_90pct_elsewhere'])} | "
            f"{_fmt(entry['flux_ujy_in_catalog_50pct_near_bright'])} | {_fmt(entry['flux_ujy_in_catalog_90pct_near_bright'])} | "
            f"{_fmt(entry['snr_in_catalog_50pct'], 2)} | {_fmt(entry['snr_in_catalog_90pct'], 2)} |"
        )
    lines += [
        "",
        "## Flux and position recovery of matched sources (PyBDSF)",
        "",
        "| Intrinsic FWHM | injected S/N | n | S_total/S_inj | S_peak/peak_inj | rms offset [″] |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for label, fr in summary["flux_recovery"].items():
        for name, title in (("snr_5_7", "5–7"), ("snr_7_10", "7–10"), ("snr_ge_10", "≥ 10")):
            e = fr[name]
            lines.append(
                f"| {label} | {title} | {e['n']} | {_fmt(e['median_total_over_injected'], 3)} | "
                f"{_fmt(e['median_peak_over_injected'], 3)} | {_fmt(e['rms_offset_arcsec'], 2)} |"
            )
    if "inverted_image" in summary:
        inv = summary["inverted_image"]
        lines += [
            "",
            "## False detections (sign-inverted image, same selection)",
            "",
            "| Region | real above cut | inverted above cut |",
            "|---|---:|---:|",
        ]
        for region in REGIONS:
            lines.append(f"| {region} | {inv[region]['n_real_above_cut']} | {inv[region]['n_inverted_above_cut']} |")
        lines += [
            "",
            f"PyBDSF finds {inv['n_inverted_detections']} sources in the inverted image; maximum S/N {_fmt(inv['max_inverted_snr'], 2)}.",
        ]
        for row in inv["inverted_selected"]:
            lines.append(
                f"- inverted source above the cut at RA {row['ra']:.5f}, Dec {row['dec']:.5f}: S/N {row['snr']:.1f}"
                f"{' (near bright source)' if row['near_bright_source'] else ''}"
            )
        lines.append("See `catalogs/reliability_vs_snr.csv` for counts per S/N bin and region.")
    lines += [
        "",
        "Injected S/N uses the original F2 noise (1.4826 × MAD in a 197-pixel square) divided by PB at the",
        "position. Completeness versus flux is averaged over the injection area (PB ≥ "
        f"{config.injection.min_primary_beam:g}, ≥ {config.injection.edge_margin_arcsec:g}″ from the mosaic edge,",
        "away from real detections). Visual additions are not simulated: the numbers describe the",
        "automatic selection.",
        "",
        "The threshold scan keeps Stage 01 detection fixed. See threshold_flux.csv and",
        "threshold_snr.csv for completeness, threshold_limits.csv for C50/C90 in total µJy,",
        "and threshold_reliability.csv for cumulative positive and inverted counts when enabled.",
        "Reliability assumes sign-symmetric artefacts. Sparse bins can give unstable limits.",
        "Sensitivity areas use a 24-pixel sampling grid within the full-resolution footprint.",
        "",
        "## Point-source completeness versus flux density (whole footprint)",
        "",
        "| S range [µJy] | N | detected | catalogued |",
        "|---|---:|---:|---:|",
    ]
    point = flux_table[(flux_table["size"] == "point") & (flux_table["region"] == "all")]
    for row in point:
        if row["n_injected"] == 0:
            continue
        lines.append(
            f"| {row['bin_lo']:g}–{row['bin_hi']:g} | {row['n_injected']} | "
            f"{row['f_recovered']:.3f} | {row['f_in_catalog']:.3f} |"
        )
    (layout.root / "completeness_summary.md").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_completeness(
    config: CompletenessConfig, *, project_root: Path, force: bool = False, discard_stale: bool = False
) -> int:
    """Run (or resume) all realizations, the inverted image, and the analysis.

    Stored realizations made for other images, detections, settings or code
    stop the run unless ``force`` or ``discard_stale`` is set; ``--stage all``
    sets ``discard_stale`` so a new image delivery reruns without a stop.
    """
    status = stage01_status(config.base)
    if status != "current":
        raise RuntimeError(f"Stage 01 is {status}; run --stage detection first.")
    layout = StagePaths.from_root(config.results_dir)
    stage01 = _stage01_layout(config)
    required = [
        catalog_paths(stage01, config.base)["srl_fits"],
        catalog_paths(stage01, config.base)["catalogue_fits"],
        input_paths(config.base)["full_detection"],
        input_paths(config.base)["full_measurement"],
        config.primary_beam_path,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Stage 03 needs the Stage 01 catalogue and full-band images: " + ", ".join(missing)
        )

    signature_path = layout.metadata / "completeness_signature.json"
    realization_signature = _signature(config.realization_payload())
    stored = json.loads(signature_path.read_text()) if signature_path.exists() else {}
    stale = stored.get("realizations") not in (None, realization_signature)
    if stale and discard_stale and not force:
        print("Stored realizations are stale (new images, detections, settings or code): discarding them.")
    elif stale and not force:
        raise RuntimeError(
            "The images, Stage 01 detections, PyBDSF or injection settings, or the injection code "
            "changed since the stored realizations were made. Use --force to discard them, "
            "or set a different results_dir."
        )
    if force or stored.get("realizations") != realization_signature:
        shutil.rmtree(layout.catalogs / "realizations", ignore_errors=True)
        (layout.catalogs / "inverted_srl.fits").unlink(missing_ok=True)
    # The analysis signature is written after the analysis, so an interrupted
    # run is reported as stale.
    signature_path.write_text(
        json.dumps({"realizations": realization_signature, "realization_payload": config.realization_payload()}, indent=2) + "\n"
    )

    pending = [
        realization
        for realization in range(config.injection.n_realizations)
        if not all(
            path.exists()
            for key, path in _realization_paths(layout, realization).items()
            if key != "work"
        )
    ]
    print(f"Stage 03 results: {layout.root}")
    print(f"Realizations pending: {len(pending)}/{config.injection.n_realizations}", flush=True)
    jobs = [(config.source_path, project_root, config.results_dir, r) for r in pending]
    if config.run_inverted_image and not (layout.catalogs / "inverted_srl.fits").exists():
        jobs.insert(0, (config.source_path, project_root, config.results_dir, -1))
    if jobs:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=config.workers, mp_context=context) as pool:
            for done in pool.map(_dispatch, jobs):
                label = "inverted image" if done < 0 else f"realization {done:03d}"
                print(f"  finished {label}", flush=True)

    summary = analyse(config, layout)
    signature_path.write_text(
        json.dumps(
            {
                "realizations": realization_signature,
                "analysis": _signature(config.analysis_payload()),
                "realization_payload": config.realization_payload(),
                "analysis_payload": config.analysis_payload(),
            },
            indent=2,
        ) + "\n"
    )
    print(f"Injected {summary['n_injected']}, recovered {summary['n_recovered']}, catalogued {summary['n_in_catalog']}")
    print(f"Summary: {layout.root / 'completeness_summary.md'}")
    return 0


def _dispatch(args: tuple[Path, Path, Path, int]) -> int:
    source_path, project_root, results_dir, realization = args
    config = load_completeness_config(source_path, project_root=project_root, results_dir=results_dir)
    layout = StagePaths.from_root(config.results_dir)
    if realization >= 0:
        return run_realization(config, layout, realization)
    run_inverted(config, layout)
    return -1


def stage_status(config: CompletenessConfig) -> str:
    layout = StagePaths.from_root(config.results_dir, create=False)
    signature_path = layout.metadata / "completeness_signature.json"
    if not (layout.root / "completeness_summary.json").exists() or not signature_path.exists():
        return "not run"
    if stage01_status(config.base) != "current":
        return "stale (Stage 01 changed)"
    stored = json.loads(signature_path.read_text())
    if stored.get("realizations") != _signature(config.realization_payload()):
        return "stale (injections: --stage all, or --force)"
    if stored.get("analysis") != _signature(config.analysis_payload()):
        return "stale (analysis settings or code changed)"
    return "current"
