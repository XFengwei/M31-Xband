"""Stage 02: flux densities, sizes and spectral indices with crowding control.

For every Stage 01 catalogue source this stage measures

* in the full band at native resolution (method A): a joint elliptical
  Gaussian fit of all PyBDSF components of the source's *group*, with
  Monte Carlo errors from beam-correlated noise; this gives the position,
  flux density, and convolved and deconvolved sizes;
* in the full band at native resolution (method B): aperture photometry with
  re-centring, a ramped edge, a masked 1.4-2.2 R background annulus, a growth
  curve and a model-based aperture correction;
* in the full band and the four sub-bands at the common beam: three flux
  densities per band,
    - ``tmpl``: amplitudes of fixed-shape templates (method A intrinsic
      shapes convolved with the common beam), all templates of a group fitted
      together with a plane;
    - ``ap``: the aperture of method B at a fixed centre, after subtracting
      the template models of the other group members;
    - ``bdsf``: PyBDSF on each band with islands from the common-beam
      full-band image, matched by position;
  Native Gaussian flux is primary at full band. Signed template amplitudes
  are primary in sub-bands. Other measurements are quality checks.

Groups: sources closer than ``group_separation_beams`` common beams, or inside
each other's background annulus, are always measured together. Every other
catalogue source, every PyBDSF detection below the catalogue cut, and the
bright sources (peak above ``bright_peak_mjy``) are masked. Spectral indices use
S_nu proportional to nu**alpha.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import math
import multiprocessing
from pathlib import Path
from typing import Any
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS, FITSFixedWarning
import astropy.units as u
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, Ellipse
from radio_beam import Beam

from . import crowded as cr
from .common import (
    STAGE02_CODE,
    code_fingerprint,
    StagePaths,
    as_float_array,
    file_fingerprints,
    finite_statistics,
    is_current,
    signature_of,
    write_json,
    write_provenance,
)
from .config import CandidateConfig, PipelineConfig, SourceDetectionConfig, _integer_pair, _reviewed_for, load_pipeline_config
from .imaging import convolve_image
from .pybdsf_tools import run_pybdsf, write_pybdsf_catalog
from .spectral import spectral_index_columns
from . import stage_01_detection as stage01

warnings.filterwarnings("ignore", category=FITSFixedWarning)
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 180, "axes.grid": True, "grid.alpha": 0.25})

STAGE = "stage_02_photometry"
METHODS = {"tmpl": "template fit", "ap": "aperture", "bdsf": "PyBDSF", "adopt": "adopted"}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CrowdingConfig:
    group_separation_beams: float
    group_shared_annulus: bool
    neighbour_mask_beams: float
    bright_peak_mjy: float
    bright_mask_factor: float
    near_bright_radius_arcmin: float


@dataclass(frozen=True)
class GaussianFitConfig:
    fit_margin_beams: float
    min_fwhm_beam_minor_fraction: float
    centroid_bound_fwhm_fraction: float
    centroid_bound_min_beams: float
    max_fwhm_pybdsf_factor: float
    max_fwhm_min_beams: float
    peak_capture_sigma: float
    peak_search_radius_beams: float
    compact_max_fwhm_beams: float
    diffuse_snr_min: float
    n_monte_carlo: int
    seed: int


@dataclass(frozen=True)
class SourceOverride:
    """A per-source choice made after inspecting the QA pages, matched to
    the catalogue by position."""

    name: str
    ra_deg: float
    dec_deg: float
    single_component: bool
    source_class: str  # "compact" or "extended"
    note: str
    components: tuple = ()  # explicit (ra_deg, dec_deg) starting positions, replacing PyBDSF's Gaussians
    fixed_beam_peak: tuple = ()
    combine_components: bool = False
    reviewed_for: tuple = ()  # image versions on which the choice was checked by eye


@dataclass(frozen=True)
class ExtendedConfig:
    """S/N masks of extended sources, drawn on the common-beam full band."""

    mask_snr: float
    cutout_fwhm_factor: float
    cutout_min_arcsec: float


@dataclass(frozen=True)
class ApertureConfig:
    radius_fwhm: float
    min_radius_beams: float
    max_radius_arcsec: float
    annulus_inner: float
    annulus_outer: float
    recentre_iterations: int
    min_annulus_pixels: int


@dataclass(frozen=True)
class PhotometryStageConfig:
    base: PipelineConfig
    results_dir: Path
    target_major_arcsec: float
    target_minor_arcsec: float
    target_pa_deg: float
    min_kernel_weight: float
    match_radius_arcsec: float
    pybdsf_detection: SourceDetectionConfig
    crowding: CrowdingConfig
    gaussian_fit: GaussianFitConfig
    aperture: ApertureConfig
    calibration_fractional_error: float
    candidates: CandidateConfig
    injection_test: dict
    workers: int
    source_path: Path
    reviewed_v3: dict | None = None
    overrides: tuple[SourceOverride, ...] = ()
    override_match_radius_arcsec: float = 1.0
    extended: ExtendedConfig = ExtendedConfig(3.0, 3.0, 30.0)
    split_multi_component: bool = False
    split_component_match_arcsec: float = 1.5

    @property
    def target_beam(self) -> Beam:
        return Beam(major=self.target_major_arcsec * u.arcsec, minor=self.target_minor_arcsec * u.arcsec, pa=self.target_pa_deg * u.deg)

    @property
    def beam_tag(self) -> str:
        major = f"{self.target_major_arcsec:g}".replace(".", "p")
        minor = f"{self.target_minor_arcsec:g}".replace(".", "p")
        return f"{major}as" if major == minor else f"{major}x{minor}as"

    def settings(self) -> dict[str, Any]:
        return {
            "common_beam_arcsec_deg": [self.target_major_arcsec, self.target_minor_arcsec, self.target_pa_deg],
            "min_kernel_weight": self.min_kernel_weight,
            "pybdsf_match_radius_arcsec": self.match_radius_arcsec,
            "pybdsf_detection": asdict(self.pybdsf_detection),
            "crowding": asdict(self.crowding),
            "gaussian_fit": asdict(self.gaussian_fit),
            "aperture": asdict(self.aperture),
            "calibration_fractional_error": self.calibration_fractional_error,
            "candidates": asdict(self.candidates),
            "injection_test": self.injection_test,
            "source_overrides": [asdict(o) for o in self.overrides],
            "override_match_radius_arcsec": self.override_match_radius_arcsec,
            "extended": asdict(self.extended),
            "reviewed_v3": self.reviewed_v3,
            "split_multi_component": self.split_multi_component,
            "split_component_match_arcsec": self.split_component_match_arcsec,
        }


def _positive(values: dict, key: str, section: str) -> float:
    value = float(values[key])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{section}.{key} must be positive")
    return value


def load_photometry_config(path: Path, *, project_root: Path, results_dir: Path | None = None) -> PhotometryStageConfig:
    path = Path(path).resolve()
    values = json.loads(path.read_text())
    base = load_pipeline_config(project_root / values["base_config"], project_root=project_root)
    beam = values["common_beam"]
    beams = _native_beams(base)
    if beam.get("major_arcsec") == "auto":
        # The smallest round beam, in steps of 0.1", that every band's
        # restoring beam fits inside, so that every image can be convolved to it.
        major = minor = math.ceil(max(b[0] for b in beams.values()) * 10.0 - 1e-6) / 10.0
        beam = {**beam, "pa_deg": 0.0}
    else:
        major, minor = float(beam["major_arcsec"]), float(beam["minor_arcsec"])
    if not 0 < minor <= major:
        raise ValueError("common_beam must satisfy 0 < minor_arcsec <= major_arcsec")
    weight = float(beam.get("min_kernel_weight", 0.99))
    if not 0 < weight <= 1:
        raise ValueError("common_beam.min_kernel_weight must lie in (0, 1]")
    bands = values["pybdsf_subbands"]
    # PyBDSF boxes are in pixels; at the common beam they are scaled so that
    # they span the same number of beams as in Stage 01.
    native_geo = math.sqrt(beams["fullband"][0] * beams["fullband"][1])
    scale = math.sqrt(major * minor) / native_geo

    def box(key: str, stage01_box: tuple[int, int]) -> tuple[int, int]:
        value = bands.get(key, "auto")
        if value == "auto":
            # Stage 01 boxes scaled by the beam ratio: same number of beams.
            return (int(round(stage01_box[0] * scale)), int(round(stage01_box[1] * scale)))
        return _integer_pair(value, f"pybdsf_subbands.{key}")

    pybdsf_detection = replace(
        base.source_detection,
        rms_box=box("rms_box", base.source_detection.rms_box),
        rms_box_bright=box("rms_box_bright", base.source_detection.rms_box_bright),
    )
    c, g, a = values["crowding"], values["gaussian_fit"], values["aperture"]
    aperture = ApertureConfig(
        radius_fwhm=_positive(a, "radius_fwhm", "aperture"),
        min_radius_beams=_positive(a, "min_radius_beams", "aperture"),
        max_radius_arcsec=_positive(a, "max_radius_arcsec", "aperture"),
        annulus_inner=_positive(a, "annulus_inner", "aperture"),
        annulus_outer=_positive(a, "annulus_outer", "aperture"),
        recentre_iterations=int(a["recentre_iterations"]),
        min_annulus_pixels=int(a["min_annulus_pixels"]),
    )
    if not 1 <= aperture.annulus_inner < aperture.annulus_outer:
        raise ValueError("aperture annulus must satisfy 1 <= annulus_inner < annulus_outer")
    calibration = float(values["calibration_fractional_error"])
    if not 0 <= calibration < 1:
        raise ValueError("calibration_fractional_error must be in [0, 1)")
    return PhotometryStageConfig(
        base=base,
        results_dir=Path(results_dir or project_root / values["results_dir"]).resolve(),
        target_major_arcsec=major,
        target_minor_arcsec=minor,
        target_pa_deg=float(beam.get("pa_deg", 0.0)),
        min_kernel_weight=weight,
        match_radius_arcsec=_positive(bands, "match_radius_arcsec", "pybdsf_subbands"),
        pybdsf_detection=pybdsf_detection,
        crowding=CrowdingConfig(
            group_separation_beams=_positive(c, "group_separation_beams", "crowding"),
            group_shared_annulus=bool(c["group_shared_annulus"]),
            neighbour_mask_beams=_positive(c, "neighbour_mask_beams", "crowding"),
            bright_peak_mjy=_positive(c, "bright_peak_mjy", "crowding"),
            bright_mask_factor=_positive(c, "bright_mask_factor", "crowding"),
            near_bright_radius_arcmin=_positive(c, "near_bright_radius_arcmin", "crowding"),
        ),
        gaussian_fit=GaussianFitConfig(
            fit_margin_beams=_positive(g, "fit_margin_beams", "gaussian_fit"),
            min_fwhm_beam_minor_fraction=_positive(g, "min_fwhm_beam_minor_fraction", "gaussian_fit"),
            centroid_bound_fwhm_fraction=_positive(g, "centroid_bound_fwhm_fraction", "gaussian_fit"),
            centroid_bound_min_beams=_positive(g, "centroid_bound_min_beams", "gaussian_fit"),
            max_fwhm_pybdsf_factor=_positive(g, "max_fwhm_pybdsf_factor", "gaussian_fit"),
            max_fwhm_min_beams=_positive(g, "max_fwhm_min_beams", "gaussian_fit"),
            peak_capture_sigma=_positive(g, "peak_capture_sigma", "gaussian_fit"),
            peak_search_radius_beams=_positive(g, "peak_search_radius_beams", "gaussian_fit"),
            compact_max_fwhm_beams=_positive(g, "compact_max_fwhm_beams", "gaussian_fit"),
            diffuse_snr_min=_positive(g, "diffuse_snr_min", "gaussian_fit"),
            n_monte_carlo=int(g["n_monte_carlo"]),
            seed=int(g["seed"]),
        ),
        aperture=aperture,
        calibration_fractional_error=calibration,
        candidates=CandidateConfig.from_mapping(values["candidates"]),
        injection_test={k: v for k, v in values.get("injection_test", {"enabled": False}).items() if not k.startswith("_")},
        workers=max(1, int(values.get("workers", 1))),
        source_path=path,
        overrides=tuple(_override(item, k) for k, item in enumerate(values.get("source_overrides", {}).get("sources", []))),
        override_match_radius_arcsec=float(values.get("source_overrides", {}).get("match_radius_arcsec", 1.0)),
        reviewed_v3=values.get("reviewed_v3") if base.image_version == "v3" else None,
        split_multi_component=bool(values.get("split_multi_component", {}).get("enabled", False)),
        split_component_match_arcsec=float(values.get("split_multi_component", {}).get("component_match_arcsec", 1.5)),
        extended=ExtendedConfig(
            mask_snr=_positive(values["extended"], "mask_snr", "extended"),
            cutout_fwhm_factor=_positive(values["extended"], "cutout_fwhm_factor", "extended"),
            cutout_min_arcsec=_positive(values["extended"], "cutout_min_arcsec", "extended"),
        ),
    )


def _native_beams(base: PipelineConfig) -> dict[str, tuple[float, float]]:
    """Restoring beam (major, minor in arcsec) of the full band and each sub-band."""
    paths = stage01.input_paths(base)
    out = {"fullband": paths["full_measurement"]}
    out.update({s.label: paths[f"{s.label}_pbcor"] for s in base.subbands})
    beams = {}
    for label, path in out.items():
        header = fits.getheader(path)
        beams[label] = (float(header["BMAJ"]) * 3600.0, float(header["BMIN"]) * 3600.0)
    return beams


def _override(item: dict, k: int) -> SourceOverride:
    name = f"source_overrides.sources[{k}]"
    source_class = str(item.get("class", "compact"))
    if source_class not in ("compact", "extended"):
        raise ValueError(f"{name}.class must be 'compact' or 'extended'")
    try:
        ra, dec = float(item["ra_deg"]), float(item["dec_deg"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} needs ra_deg and dec_deg") from exc
    components = []
    for j, comp in enumerate(item.get("components", [])):
        try:
            components.append((float(comp["ra_deg"]), float(comp["dec_deg"])))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{name}.components[{j}] needs ra_deg and dec_deg") from exc
    single_component = bool(item.get("single_component", False))
    combine_components = item.get("combine_components", False)
    if not isinstance(combine_components, bool):
        raise ValueError(f"{name}.combine_components must be a boolean")
    if combine_components and (single_component or components):
        raise ValueError(f"{name}: combine_components requires the original PyBDSF Gaussians")
    if single_component and components:
        raise ValueError(f"{name}: give either single_component or components, not both")
    fixed = tuple(map(float, item.get("fixed_beam_peak", ())))
    if fixed and (len(fixed) != 2 or not single_component or source_class != "compact"):
        raise ValueError(f"{name}: fixed_beam_peak needs a single compact source and RA, Dec")
    return SourceOverride(
        fixed_beam_peak=fixed,
        name=str(item.get("name", "")),
        ra_deg=ra,
        dec_deg=dec,
        single_component=single_component,
        combine_components=combine_components,
        source_class=source_class,
        note=str(item.get("note", "")),
        components=tuple(components),
        reviewed_for=_reviewed_for(item, name),
    )


def active_overrides(config: "PhotometryStageConfig") -> tuple[SourceOverride, ...]:
    """Overrides applied to the current images: those reviewed for this image
    version, and, with ``decision_policy`` carry_over, those made on another
    version (see the ``decisions`` stage)."""
    return tuple(o for o in config.overrides if config.base.decision_state(o.reviewed_for) != "not applied")


def match_overrides(catalogue: Table, config: "PhotometryStageConfig") -> list[tuple[SourceOverride, int | None, str]]:
    """Each active override with the catalogue row it applies to and its state.

    An override reviewed for these images that matches no catalogue source
    (within ``override_match_radius_arcsec``) is an error, so a changed
    Stage 01 catalogue cannot silently drop a decision.  A carried-over
    override without a match is skipped (row None, state "carried over, no
    match") and left to the decisions review.
    """
    out: list[tuple[SourceOverride, int | None, str]] = []
    active = active_overrides(config)
    if not active:
        return out
    coords = SkyCoord(catalogue["RA"], catalogue["DEC"], unit="deg")
    for override in active:
        state = config.base.decision_state(override.reviewed_for)
        separation = SkyCoord(override.ra_deg, override.dec_deg, unit="deg").separation(coords).arcsec
        k = int(np.argmin(separation))
        if separation[k] > config.override_match_radius_arcsec:
            message = (f"Source override {override.name or (override.ra_deg, override.dec_deg)} matches no catalogue source "
                       f"(nearest {separation[k]:.2f}\")")
            if state == "reviewed":
                raise RuntimeError(message)
            out.append((override, None, "carried over, no match"))
            continue
        out.append((override, k, state))
    return out


def override_components(catalogue: Table, config: "PhotometryStageConfig") -> dict[int, tuple]:
    """Explicit component positions per catalogue row, from the overrides."""
    return {k: o.components for o, k, _ in match_overrides(catalogue, config) if k is not None and o.components}


def apply_overrides(catalogue: Table, config: "PhotometryStageConfig") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-source single-fit flags, classes and combined-entry flags."""
    combine = np.zeros(len(catalogue), dtype=bool)
    single = np.zeros(len(catalogue), dtype=bool)
    source_class = np.full(len(catalogue), "compact", dtype="<U8")
    for override, k, _ in match_overrides(catalogue, config):
        if k is None:
            continue
        single[k] |= override.single_component
        combine[k] |= override.combine_components
        if override.source_class == "extended":
            source_class[k] = "extended"
    return single, source_class, combine


def split_multi_component(
    catalogue: Table,
    gaul: Table,
    srl: Table,
    native: "ImageContext",
    config: "PhotometryStageConfig",
) -> tuple[Table, Table, Table, np.ndarray, np.ndarray, dict]:
    """One catalogue source per component of every multi-component source.

    Returns the photometry catalogue (cluster columns added, sorted by RA),
    a Gaussian list that also holds one entry per new source, the PyBDSF list
    for masking (without the split parents, whose position is now covered by
    their components), the single-component flags and classes, and the
    remaining explicit component positions (none for split sources).

    A source is split when it would be fitted with several Gaussians: several
    PyBDSF Gaussians, or components given by eye in an override, and neither
    ``single_component``, ``combine_components`` nor class ``extended``.  A given component takes the
    flux of the PyBDSF Gaussian within ``split_component_match_arcsec``;
    without one, its peak pixel. Child ratios use the parent PB-scaled rms.
    """
    single, source_class, combine = apply_overrides(catalogue, config)
    positions = override_components(catalogue, config)
    fixed = {k:o.fixed_beam_peak for o,k,_ in match_overrides(catalogue, config)
             if k is not None and o.fixed_beam_peak}
    catalogue = catalogue.copy()
    if fixed:
        catalogue["fixed_beam"] = False
        for k,(ra,dec) in fixed.items():
            catalogue["RA"][k], catalogue["DEC"][k] = ra,dec
            catalogue["fixed_beam"][k] = True
    catalogue["parent_id"] = catalogue["Source_id"]
    columns = list(catalogue.colnames)
    if not config.split_multi_component:
        out = catalogue.copy()
        out["cluster_id"] = np.arange(len(out), dtype=np.int32)
        out["cluster_name"] = out["Name"]
        out["n_in_cluster"] = np.ones(len(out), dtype=np.int16)
        return out, gaul, srl, single, source_class, positions

    gaul_ids = np.asarray(gaul["Source_id"])
    gaul_coords = SkyCoord(gaul["RA"], gaul["DEC"], unit="deg")
    next_id = int(max(np.max(catalogue["Source_id"]), np.max(gaul_ids))) + 1
    rows, new_gaul, flags, classes, parents = [], [], [], [], set()

    def plain(value):
        return value.item() if hasattr(value, "item") else value

    for m, row in enumerate(catalogue):
        base = {c: plain(row[c]) for c in columns}
        own = gaul[gaul_ids == row["Source_id"]]
        components = None
        if m in positions:
            components = []
            for ra, dec in positions[m]:
                coord = SkyCoord(ra, dec, unit="deg")
                d = coord.separation(gaul_coords[gaul_ids == row["Source_id"]]).arcsec if len(own) else np.array([])
                k = int(np.argmin(d)) if d.size else -1
                components.append((coord, own[k] if k >= 0 and d[k] <= config.split_component_match_arcsec else None))
        elif not single[m] and not combine[m] and source_class[m] != "extended" and len(own) >= 2:
            components = [(SkyCoord(g["RA"], g["DEC"], unit="deg"), g) for g in own]
        if components is None:
            rows.append({**base, "cluster_id": m, "cluster_name": str(row["Name"]), "n_in_cluster": 1})
            flags.append(bool(single[m]))
            classes.append(str(source_class[m]))
            continue
        parents.add(int(row["Source_id"]))
        bmaj, bmin, bpa = cr.shape(native.beam_cov)
        for coord, g in components:
            child = dict(base)
            child["RA"], child["DEC"] = float(coord.ra.deg), float(coord.dec.deg)
            if g is not None:
                peak, e_peak = float(g["Peak_flux"]), float(g["E_Peak_flux"])
                child.update(Peak_flux=peak, E_Peak_flux=e_peak, Total_flux=float(g["Total_flux"]), E_Total_flux=float(g["E_Total_flux"]),
                             Maj=float(g["Maj"]) * 3600, Min=float(g["Min"]) * 3600, PA=float(g["PA"]),
                             DC_Maj=float(g["DC_Maj"]) * 3600, DC_Min=float(g["DC_Min"]) * 3600, snr_peak=peak / base["scaled_rms"])
                maj_deg, min_deg, pa = float(g["Maj"]), float(g["Min"]), float(g["PA"])
            else:
                x, y = native.pixel(coord)
                yi, xi = int(round(float(y))), int(round(float(x)))
                peak, rms = float(native.data[yi, xi]), float(native.rms[yi, xi])
                child.update(Peak_flux=peak, E_Peak_flux=rms, Total_flux=np.nan, E_Total_flux=np.nan,
                             Maj=bmaj, Min=bmin, PA=bpa, DC_Maj=0.0, DC_Min=0.0, snr_peak=peak / base["scaled_rms"])
                maj_deg, min_deg, pa = bmaj / 3600, bmin / 3600, bpa
            for column in ("E_RA", "E_DEC", "E_Maj", "E_Min", "E_PA", "E_DC_Maj", "E_DC_Min", "DC_PA", "E_DC_PA", "Isl_rms"):
                if column in child and column not in ("Isl_rms",):
                    child[column] = np.nan
            child.update(Name=str(stage01.iau_names(coord.reshape(1))[0]), Source_id=next_id, S_Code="S",
                         cluster_id=m, cluster_name=str(row["Name"]), n_in_cluster=len(components))
            if "n_gaussians" in child:
                child["n_gaussians"] = 1
            if "total_over_peak" in child:
                child["total_over_peak"] = np.nan
            rows.append(child)
            new_gaul.append({"Source_id": next_id, "RA": child["RA"], "DEC": child["DEC"], "Peak_flux": child["Peak_flux"],
                             "Maj": maj_deg, "Min": min_deg, "PA": pa})
            flags.append(False)
            classes.append("compact")
            next_id += 1
    out = Table(rows=rows, names=columns + ["cluster_id", "cluster_name", "n_in_cluster"])
    out["cluster_id"] = np.asarray(out["cluster_id"], dtype=np.int32)
    out["n_in_cluster"] = np.asarray(out["n_in_cluster"], dtype=np.int16)
    order = np.argsort(as_float_array(out["RA"]), kind="stable")
    out = out[order]
    gaul_columns = ("Source_id", "RA", "DEC", "Peak_flux", "Maj", "Min", "PA")
    gaul_out = Table({c: np.concatenate([np.asarray(gaul[c], dtype=float if c != "Source_id" else np.int64),
                                         np.asarray([g[c] for g in new_gaul], dtype=float if c != "Source_id" else np.int64)])
                      for c in gaul_columns})
    # Merge after assigning child IDs so later entries retain their review IDs.
    review = getattr(config, "reviewed_v3", None) or {}
    for parent, keep, other in review.get("merge", []):
        pair = np.isin(out["Source_id"], [keep, other])
        if pair.sum() != 2 or not np.all(out["parent_id"][pair] == parent):
            raise ValueError(f"Reviewed IDs no longer match parent {parent}")
        gaul_out["Source_id"][gaul_out["Source_id"] == other] = keep
        out["n_in_cluster"][out["parent_id"] == parent] -= 1
        select = out["Source_id"] != other
        order, out = order[select], out[select]
    srl_out = srl[~np.isin(np.asarray(srl["Source_id"]), list(parents))]
    return out, gaul_out, srl_out, np.asarray(flags)[order], np.asarray(classes, dtype="<U8")[order], {}


# ---------------------------------------------------------------------------
# Images at the common beam and PyBDSF per band
# ---------------------------------------------------------------------------


def band_labels(config: PhotometryStageConfig) -> list[str]:
    return ["fullband"] + [s.label for s in config.base.subbands]


def common_beam_maps(config: PhotometryStageConfig, layout: StagePaths) -> dict[str, Path]:
    tag = config.beam_tag
    maps = {
        "fullband_detection": layout.maps / f"fullband_flatnoise_cb{tag}.fits",
        "fullband": layout.maps / f"fullband_pbcor_cb{tag}.fits",
    }
    for s in config.base.subbands:
        maps[s.label] = layout.maps / f"{s.label}_pbcor_cb{tag}.fits"
    return maps


def band_rms_map(layout: StagePaths, label: str) -> Path:
    return layout.maps / f"pybdsf_{label}_rms_cb.fits"


def source_images(config: PhotometryStageConfig) -> dict[str, Path]:
    paths = stage01.input_paths(config.base)
    out = {"fullband_detection": paths["full_detection"], "fullband": paths["full_measurement"]}
    for s in config.base.subbands:
        out[s.label] = paths[f"{s.label}_pbcor"]
    return out


def make_common_beam_images(config: PhotometryStageConfig, layout: StagePaths) -> dict[str, Any]:
    record = {}
    sources = source_images(config)
    for role, destination in common_beam_maps(config, layout).items():
        print(f"  {role:<20s} {sources[role].name} -> {destination.name}")
        record[role] = convolve_image(
            sources[role], destination, config.target_beam, min_kernel_weight=config.min_kernel_weight, history=f"M31 pipeline {STAGE}"
        )
    write_json(layout.metadata / "convolution.json", record)
    return record


def _read_full(path: Path) -> tuple[np.ndarray, fits.Header]:
    with fits.open(path, memmap=False) as hdul:
        return np.array(hdul[0].data, dtype=np.float32), hdul[0].header.copy()


def pybdsf_paths(layout: StagePaths, label: str) -> dict[str, Path]:
    folder = layout.catalogs / "pybdsf_bands"
    return {"srl": folder / f"pybdsf_{label}_srl.fits", "gaul": folder / f"pybdsf_{label}_gaul.fits"}


def _pybdsf_band(args: tuple[Path, Path, Path, str]) -> str:
    """Worker: fit one band on the common-beam full-band islands."""
    source_path, project_root, results_dir, label = args
    config = load_photometry_config(source_path, project_root=project_root, results_dir=results_dir)
    layout = StagePaths.from_root(config.results_dir)
    maps = common_beam_maps(config, layout)
    work = layout.logs / f"pybdsf_{label}"
    work.mkdir(parents=True, exist_ok=True)
    # The PB = 0.2 edge moves with frequency, so the band and the full-band
    # detection image cover slightly different areas.  PyBDSF needs both to
    # share one footprint; blank temporary copies to the overlap.
    measurement, measurement_header = _read_full(maps[label])
    detection, detection_header = _read_full(maps["fullband_detection"])
    shared = np.isfinite(measurement) & np.isfinite(detection)
    measurement_file = work / "measurement_shared_footprint.fits"
    detection_file = work / "detection_shared_footprint.fits"
    fits.writeto(measurement_file, np.where(shared, measurement, np.nan).astype(np.float32), measurement_header, overwrite=True)
    fits.writeto(detection_file, np.where(shared, detection, np.nan).astype(np.float32), detection_header, overwrite=True)
    try:
        image = run_pybdsf(measurement_file, detection_file, config.pybdsf_detection, work, quiet=True)
        write_pybdsf_catalog(image, "srl", pybdsf_paths(layout, label)["srl"])
        write_pybdsf_catalog(image, "gaul", pybdsf_paths(layout, label)["gaul"])
        image.export_image(outfile=str(band_rms_map(layout, label)), img_type="rms", clobber=True)
    finally:
        measurement_file.unlink(missing_ok=True)
        detection_file.unlink(missing_ok=True)
    return label


def run_pybdsf_bands(config: PhotometryStageConfig, layout: StagePaths, project_root: Path) -> None:
    jobs = [(config.source_path, project_root, config.results_dir, label) for label in band_labels(config)]
    print(f"PyBDSF on {len(jobs)} bands with common-beam full-band islands")
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(config.workers, len(jobs)), mp_context=context) as pool:
        for label in pool.map(_pybdsf_band, jobs):
            print(f"  finished {label}", flush=True)


def match_pybdsf(catalogue: Table, srl: Table, radius_arcsec: float) -> dict[str, np.ndarray]:
    """Nearest band source within the radius for each catalogue source.

    ``n_within`` counts band sources inside the radius; values above one mean
    the band splits the catalogue source.
    """
    count = len(catalogue)
    out = {k: np.full(count, np.nan) for k in ("total", "e_total", "sep")}
    out["n_within"] = np.zeros(count, dtype=np.int16)
    if len(srl) == 0:
        return out
    cat = SkyCoord(catalogue["RA"], catalogue["DEC"], unit="deg")
    band = SkyCoord(srl["RA"], srl["DEC"], unit="deg")
    index, sep, _ = cat.match_to_catalog_sky(band)
    hit = sep.arcsec <= radius_arcsec
    rows = srl[index]
    out["total"] = np.where(hit, as_float_array(rows["Total_flux"]), np.nan)
    out["e_total"] = np.where(hit, as_float_array(rows["E_Total_flux"]), np.nan)
    out["sep"] = np.where(hit, sep.arcsec, np.nan)
    idx_cat, _, _, _ = band.search_around_sky(cat, radius_arcsec * u.arcsec)
    out["n_within"] = np.bincount(idx_cat, minlength=count).astype(np.int16)
    return out


# ---------------------------------------------------------------------------
# Image context
# ---------------------------------------------------------------------------


@dataclass
class ImageContext:
    """One image with its WCS, beam covariance and rms map."""

    label: str
    data: np.ndarray
    wcs: WCS
    matrix: np.ndarray
    beam_cov: np.ndarray
    beam_geo: float
    rms: np.ndarray
    frequency_ghz: float

    @classmethod
    def load(cls, label: str, image: Path, rms: Path) -> "ImageContext":
        header = fits.getheader(image)
        wcs = WCS(header).celestial
        beam_cov = cr.covariance(header["BMAJ"] * 3600, header["BMIN"] * 3600, header["BPA"])
        return cls(
            label=label,
            data=np.squeeze(fits.getdata(image)).astype(float),
            wcs=wcs,
            matrix=wcs.pixel_scale_matrix * 3600.0,
            beam_cov=beam_cov,
            beam_geo=math.sqrt(header["BMAJ"] * header["BMIN"]) * 3600,
            rms=np.squeeze(fits.getdata(rms)).astype(float),
            frequency_ghz=reference_ghz(header),
        )

    def pixel(self, coords: SkyCoord) -> tuple[np.ndarray, np.ndarray]:
        x, y = self.wcs.world_to_pixel(coords)
        return np.asarray(x, float), np.asarray(y, float)

    def cutout(self, center: SkyCoord, radius: float) -> cr.Cutout:
        x, y = self.pixel(center)
        return cr.make_cutout(self.data, self.matrix, self.beam_cov, (float(x), float(y)), radius)

    def offsets(self, cut: cr.Cutout, coords: SkyCoord) -> tuple[np.ndarray, np.ndarray]:
        x, y = self.pixel(coords)
        return cut.offsets(x, y)

    def local_rms(self, cut: cr.Cutout, used: np.ndarray) -> float:
        sub = self.rms[cut.y0 : cut.y0 + cut.data.shape[0], cut.x0 : cut.x0 + cut.data.shape[1]]
        values = sub[used & np.isfinite(sub)]
        return float(np.median(values)) if values.size else np.nan


# ---------------------------------------------------------------------------
# Groups and masks
# ---------------------------------------------------------------------------


@dataclass
class Neighbour:
    coord: SkyCoord
    radius_native: float
    radius_common: float
    kind: str


def build_groups(catalogue: Table, config: PhotometryStageConfig) -> tuple[np.ndarray, np.ndarray]:
    """Group labels and a bright flag for each catalogue source."""
    crowd = config.crowding
    coords = SkyCoord(catalogue["RA"], catalogue["DEC"], unit="deg")
    sep = coords[:, None].separation(coords[None, :]).arcsec
    bright = as_float_array(catalogue["Peak_flux"]) * 1e3 > crowd.bright_peak_mjy
    beam = config.target_major_arcsec
    size = np.hypot(as_float_array(catalogue["DC_Maj"]), beam)
    radius = np.clip(config.aperture.radius_fwhm * size, config.aperture.min_radius_beams * beam, config.aperture.max_radius_arcsec)
    annulus = config.aperture.annulus_outer * radius

    cluster = np.asarray(catalogue["cluster_id"]) if "n_in_cluster" in catalogue.colnames else None
    in_cluster = np.asarray(catalogue["n_in_cluster"]) > 1 if cluster is not None else np.zeros(len(catalogue), bool)

    review = getattr(config, "reviewed_v3", None) or {}
    joint = [set(pair) for pair in review.get("joint", [])] if "parent_id" in catalogue.colnames else []
    def linked(i: int, j: int) -> bool:
        if joint and {catalogue["Source_id"][i], catalogue["Source_id"][j]} in joint:
            return True
        if i == j:
            return False
        if in_cluster[i] and in_cluster[j] and cluster[i] == cluster[j]:
            return True  # the components of one split source are fitted together
        if bright[i] or bright[j]:
            return False
        if sep[i, j] < crowd.group_separation_beams * beam:
            return True
        return crowd.group_shared_annulus and (sep[i, j] < annulus[i] or sep[i, j] < annulus[j])

    return cr.friends_of_friends(len(catalogue), linked), bright


def neighbour_list(catalogue: Table, srl: Table, bright: np.ndarray, config: PhotometryStageConfig, native_beam: float, native_rms: float) -> list[Neighbour]:
    """Every source that may need masking: catalogue sources, faint PyBDSF
    detections below the cut, and the bright sources with a flux-scaled radius."""
    crowd = config.crowding
    common_beam = config.target_major_arcsec
    out = []
    peak = as_float_array(catalogue["Peak_flux"])
    for i, row in enumerate(catalogue):
        coord = SkyCoord(row["RA"], row["DEC"], unit="deg")
        size_native = math.hypot(float(row["DC_Maj"]), native_beam)
        size_common = math.hypot(float(row["DC_Maj"]), common_beam)
        r_native = max(crowd.neighbour_mask_beams * native_beam, 0.75 * size_native)
        r_common = max(crowd.neighbour_mask_beams * common_beam, 0.75 * size_common)
        kind = "catalogue"
        if bright[i]:
            # Radius where a Gaussian of this peak falls to 1 sigma, times a
            # margin for sidelobes and calibration artefacts.
            levels = max(math.log2(peak[i] / native_rms), 1.0)
            r_native = max(r_native, crowd.bright_mask_factor * 0.5 * native_beam * math.sqrt(levels))
            r_common = max(r_common, crowd.bright_mask_factor * 0.5 * common_beam * math.sqrt(levels))
            kind = "bright"
        out.append(Neighbour(coord, r_native, r_common, kind))
    cat_coords = SkyCoord(catalogue["RA"], catalogue["DEC"], unit="deg")
    srl_coords = SkyCoord(srl["RA"], srl["DEC"], unit="deg")
    _, d, _ = srl_coords.match_to_catalog_sky(cat_coords)
    # Fixed centres can move beyond the positional tolerance. Synthetic
    # catalogues lack parent_id and may reuse IDs from the real sky.
    parents = set(catalogue["parent_id"]) if "parent_id" in catalogue.colnames else set()
    for row, distance in zip(srl, d.arcsec):
        if row["Source_id"] in parents:
            continue
        if distance > 0.5:  # not a catalogue source
            out.append(
                Neighbour(
                    SkyCoord(row["RA"], row["DEC"], unit="deg"),
                    crowd.neighbour_mask_beams * native_beam,
                    crowd.neighbour_mask_beams * common_beam,
                    "faint",
                )
            )
    return out


def neighbour_mask(cut: cr.Cutout, ctx: ImageContext, neighbours: list[Neighbour], exclude: set[int], common: bool) -> np.ndarray:
    centres, radii = [], []
    for k, nb in enumerate(neighbours):
        if k in exclude:
            continue
        e, n = ctx.offsets(cut, nb.coord)
        centres.append((float(e[0]), float(n[0])))
        radii.append(nb.radius_common if common else nb.radius_native)
    return cr.circle_mask(cut, centres, radii)


# ---------------------------------------------------------------------------
# Method A on the native full band
# ---------------------------------------------------------------------------


def group_geometry(members: list[int], catalogue: Table) -> tuple[SkyCoord, float]:
    coords = SkyCoord(catalogue["RA"][members], catalogue["DEC"][members], unit="deg")
    centre = SkyCoord(np.mean(coords.ra.deg), np.mean(coords.dec.deg), unit="deg")
    extent = float(np.max(centre.separation(coords).arcsec + 0.5 * as_float_array(catalogue["Maj"][members])))
    return centre, extent


def prepare_method_a(
    catalogue: Table,
    gaul: Table,
    groups: np.ndarray,
    neighbours: list[Neighbour],
    native: ImageContext,
    noise_kernel: np.ndarray,
    config: PhotometryStageConfig,
    single: np.ndarray | None = None,
    source_class: np.ndarray | None = None,
    component_positions: dict[int, tuple] | None = None,
) -> list[cr.GroupFitInput]:
    """One fit job per group.

    ``single`` and ``source_class`` come from the source overrides (default:
    one Gaussian per PyBDSF component, all compact).  Extended sources may
    grow to the fit window; single-component compact sources that are not
    bright are candidates for the compact + diffuse decomposition.
    """
    fit = config.gaussian_fit
    beam_major, beam_minor, _ = cr.shape(native.beam_cov)
    if single is None:
        single = np.zeros(len(catalogue), dtype=bool)
    if source_class is None:
        source_class = np.full(len(catalogue), "compact")
    bright = as_float_array(catalogue["Peak_flux"]) * 1e3 > config.crowding.bright_peak_mjy
    in_cluster = (np.asarray(catalogue["n_in_cluster"]) > 1) if "n_in_cluster" in catalogue.colnames else np.zeros(len(catalogue), bool)
    # White noise smoothed by the kernel K has ACF K*K; with sum(K^2) = 1 its
    # correlation area in pixels is (sum K)^2.
    noise_area_pix = float(np.sum(noise_kernel)) ** 2
    jobs = []
    review = (getattr(config, "reviewed_v3", None) or {}) if "parent_id" in catalogue.colnames else {}
    gaul_sources = np.asarray(gaul["Source_id"])
    for g in np.unique(groups):
        members = list(np.nonzero(groups == g)[0])
        centre, extent = group_geometry(members, catalogue)
        # Extended sources get twice the extent, so that their Gaussian is
        # limited by the data rather than by the window edge.
        if any(source_class[m] == "extended" for m in members):
            extent *= 2.0
        radius = extent + fit.fit_margin_beams * native.beam_geo
        if any(str(catalogue["Source_id"][m]) in review.get("diffuse", {}) for m in members):
            radius = max(radius, 12.)
        cut = native.cutout(centre, radius)
        mask = neighbour_mask(cut, native, neighbours, set(members), common=False)
        used = (np.hypot(cut.E, cut.N) <= radius) & ~mask & np.isfinite(cut.data)
        components, bounds, max_sizes = [], [], []

        def size_limit(major: float, extended: bool) -> float:
            # Each component may grow to a few times its PyBDSF size (at
            # least a few beams), but never beyond the fit window: a faint
            # source must not turn into a broad plateau or a stripe that the
            # window cannot constrain.  Extended sources may fill the window.
            if extended:
                return radius
            return min(max(fit.max_fwhm_pybdsf_factor * major, fit.max_fwhm_min_beams * native.beam_geo), radius)

        decompose = {}
        given = tuple(int(m) for m in members if component_positions and m in component_positions)
        for m in members:
            rows = gaul[gaul_sources == catalogue["Source_id"][m]]
            extended = source_class[m] == "extended"
            key = str(catalogue["Source_id"][m])
            parent = int(catalogue["parent_id"][m]) if review else None
            fixed = review.get("fixed_beam", {})
            position = fixed.get(key) or (catalogue["RA"][m], catalogue["DEC"][m])
            if key in fixed or ("fixed_beam" in catalogue.colnames and catalogue["fixed_beam"][m]):
                coord = SkyCoord(*position, unit="deg")
                e, n = native.offsets(cut, coord)
                components.append(cr.ComponentGuess(m, float(catalogue["Peak_flux"][m]), float(e[0]),
                                                    float(n[0]), *cr.shape(native.beam_cov), fixed_geometry=True))
                bounds.append(0.)
                max_sizes.append(size_limit(beam_major, False))
                continue
            resolved = parent in review.get("resolved_core", [])
            if resolved or parent in review.get("beam_core", []):
                e, n = native.offsets(cut, SkyCoord(*position, unit="deg"))
                components.append(cr.ComponentGuess(m, float(catalogue["Peak_flux"][m]), float(e[0]),
                    float(n[0]), *cr.shape(native.beam_cov), beam_shape=not resolved, intrinsic_limit=2.5 if resolved else None))
                # ID 138 retains the free centroid range of the reviewed beam fit.
                limit = fit.centroid_bound_fwhm_fraction * beam_major if parent == 138 else .75
                bounds.append(.5 if parent == 133 else limit)
                max_sizes.append(beam_major + 2.5)
                if key in review["diffuse"]:
                    ra, dec, a, b, pa = review["diffuse"][key]
                    e, n = native.offsets(cut, SkyCoord(ra, dec, unit="deg"))
                    components.append(cr.ComponentGuess(m, 2e-5, float(e[0]), float(n[0]), a, b, pa, diffuse=True))
                    bounds.append(4 if parent == 133 else 3)
                    max_sizes.append(14 if parent == 133 else 16)
                continue
            one = (bool(single[m]) or len(rows) == 1) and not (component_positions and m in component_positions)
            if one and not extended and not bright[m] and not in_cluster[m]:
                e, n = native.offsets(cut, SkyCoord(catalogue["RA"][m], catalogue["DEC"][m], unit="deg"))
                decompose[int(m)] = (float(e[0]), float(n[0]))
            if component_positions and m in component_positions:
                # Components chosen by eye: beam-shaped starts at the given
                # positions, replacing PyBDSF's Gaussians (which may include
                # fits to artefacts around bright sources).
                b_major, b_minor, b_pa = cr.shape(native.beam_cov)
                for ra, dec in component_positions[m]:
                    coord = SkyCoord(ra, dec, unit="deg")
                    e, n = native.offsets(cut, coord)
                    x_pix, y_pix = native.pixel(coord)
                    peak = float(native.data[int(round(float(y_pix))), int(round(float(x_pix)))])
                    components.append(cr.ComponentGuess(m, max(peak, 0.0), float(e[0]), float(n[0]), b_major, b_minor, b_pa))
                    bounds.append(max(fit.centroid_bound_fwhm_fraction * b_major, fit.centroid_bound_min_beams * native.beam_geo))
                    max_sizes.append(size_limit(b_major, extended))
                continue
            if bool(single[m]):
                # One Gaussian for the whole source, started from the PyBDSF
                # source ellipse (catalogue sizes are in arcsec).
                row = catalogue[m]
                coord = SkyCoord(row["RA"], row["DEC"], unit="deg")
                e, n = native.offsets(cut, coord)
                major = float(row["Maj"])
                components.append(cr.ComponentGuess(m, float(row["Peak_flux"]), float(e[0]), float(n[0]), major, float(row["Min"]), float(row["PA"])))
                bounds.append(max(fit.centroid_bound_fwhm_fraction * major, fit.centroid_bound_min_beams * native.beam_geo))
                max_sizes.append(size_limit(major, extended))
                continue
            for row in rows:
                coord = SkyCoord(row["RA"], row["DEC"], unit="deg")
                e, n = native.offsets(cut, coord)
                major = float(row["Maj"]) * 3600
                components.append(cr.ComponentGuess(m, float(row["Peak_flux"]), float(e[0]), float(n[0]), major, float(row["Min"]) * 3600, float(row["PA"])))
                bounds.append(max(fit.centroid_bound_fwhm_fraction * major, fit.centroid_bound_min_beams * native.beam_geo))
                max_sizes.append(size_limit(major, extended))
        rms = native.local_rms(cut, used)
        jobs.append(
            cr.GroupFitInput(
                group=int(g),
                cut=cut,
                fit_mask=used,
                rms=rms,
                components=components,
                centroid_bound_arcsec=bounds,
                min_fwhm=fit.min_fwhm_beam_minor_fraction * beam_minor,
                max_fwhm=max_sizes,
                restart_shape=cr.shape(native.beam_cov),
                n_monte_carlo=fit.n_monte_carlo,
                seed=fit.seed,
                noise_kernel=noise_kernel,
                decompose=decompose,
                given_sources=given,
                beam_cov=native.beam_cov,
                peak_capture_sigma=fit.peak_capture_sigma,
                peak_search_radius=fit.peak_search_radius_beams * native.beam_geo,
                compact_max_fwhm=fit.compact_max_fwhm_beams * native.beam_geo,
                window_max_fwhm=radius,
                diffuse_snr_min=fit.diffuse_snr_min,
                noise_area_pix=noise_area_pix,
            )
        )
    return jobs


def run_method_a(jobs: list[cr.GroupFitInput], workers: int) -> dict[int, cr.GroupFitResult]:
    print(f"Method A: joint Gaussian fits of {len(jobs)} groups, {jobs[0].n_monte_carlo} Monte Carlo refits each")
    results = {}
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        for done, result in enumerate(pool.map(cr.fit_group, jobs, chunksize=2), start=1):
            results[result.group] = result
            if done % 25 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} groups", flush=True)
    return results


def source_shape(components: list[tuple[float, float, float, np.ndarray]]) -> tuple[float, float, np.ndarray]:
    """Flux-weighted centroid and second moment of a source's components."""
    flux = np.array([c[0] for c in components])
    weights = flux / flux.sum() if flux.sum() > 0 else np.full(len(flux), 1 / len(flux))
    e = float(np.sum(weights * [c[1] for c in components]))
    n = float(np.sum(weights * [c[2] for c in components]))
    cov = np.zeros((2, 2))
    for w, (_, ce, cn, ccov) in zip(weights, components):
        d = np.array([ce - e, cn - n])
        cov += w * (ccov + np.outer(d, d))
    return e, n, cov


def summarise_method_a(catalogue: Table, groups: np.ndarray, jobs: list[cr.GroupFitInput], results: dict[int, cr.GroupFitResult], native: ImageContext) -> tuple[dict[int, dict], Table]:
    """Per-source native full-band quantities and a component table."""
    beam = native.beam_cov
    per_source: dict[int, dict] = {}
    comp_rows = []
    for job in jobs:
        res = results[job.group]
        comps_final = res.components or job.components
        roles = res.roles or ["main"] * len(comps_final)
        members = sorted({c.source for c in comps_final})
        for m in members:
            idx = [k for k, c in enumerate(comps_final) if c.source == m and roles[k] != "diffuse"]
            idx_diffuse = [k for k, c in enumerate(comps_final) if c.source == m and roles[k] == "diffuse"]

            # Both flags impose the native beam. Only fixed_geometry also fixes position.
            beam_indices = {k for k in idx if comps_final[k].beam_shape or comps_final[k].fixed_geometry}

            def quantities(theta):
                comps = []
                for k in idx:
                    q = cr.component_quantities(theta[6 * k : 6 * k + 6], beam)
                    comps.append((q["flux"], q["e"], q["n"], cr.covariance(q["fwhm_major"], q["fwhm_minor"], q["fwhm_pa"])))
                flux = sum(c[0] for c in comps)
                e, n, cov = source_shape(comps)
                fmaj, fmin, fpa = cr.shape(cov)
                dmaj, dmin, dpa, rmaj, rmin = cr.deconvolve(cov, beam)
                if len(idx) == 1 and beam_indices:
                    # The imposed beam has zero intrinsic size, even at roundoff.
                    dmaj = dmin = 0.
                    dpa = np.nan
                    rmaj = rmin = False
                return {"peak": max(theta[6*k] for k in idx), "flux": flux, "e": e, "n": n, "fwhm_major": fmaj, "fwhm_minor": fmin, "fwhm_pa": fpa,
                        "dc_major": dmaj, "dc_minor": dmin, "dc_pa": dpa, "dc_theta": math.sqrt(dmaj * dmin),
                        "resolved_major": float(rmaj), "resolved_minor": float(rmin), "cov": cov}

            best = quantities(res.params)
            mc = [quantities(s) for s in res.samples if np.all(np.isfinite(s))]
            keys = ("peak", "flux", "e", "n", "fwhm_major", "fwhm_minor", "dc_major", "dc_minor", "dc_theta")
            errors = {k: cr.summarise_samples([q[k] for q in mc])["std"] for k in keys}
            x, y = job.cut.pixels(np.array([best["e"]]), np.array([best["n"]]))
            coord = native.wcs.pixel_to_world(x[0], y[0])
            # Intrinsic covariance of each component, for the templates.
            templates = []
            for k in idx:
                peak, e, n, major, minor, pa = res.params[6 * k : 6 * k + 6]
                cov = cr.covariance(major, minor, pa)
                q = cr.component_quantities(res.params[6 * k : 6 * k + 6], beam)
                if k in beam_indices:
                    q.update(dc_major=0., dc_minor=0., dc_pa=np.nan)
                templates.append((coord_of(job, native, e, n), cr.intrinsic_covariance(cov, beam), q["flux"]))
                comp_rows.append({
                    "Source_index": m, "group": job.group, "component": k, "role": roles[k],
                    "RA": coord_of(job, native, e, n).ra.deg, "DEC": coord_of(job, native, e, n).dec.deg,
                    **{key: q[key] for key in ("peak", "flux", "fwhm_major", "fwhm_minor", "fwhm_pa", "dc_major", "dc_minor", "dc_pa")},
                    "flux_err": cr.summarise_samples([cr.component_quantities(s[6 * k : 6 * k + 6], beam)["flux"] for s in res.samples if np.all(np.isfinite(s))])["std"],
                })
            diffuse = None
            if idx_diffuse:
                k = idx_diffuse[0]
                q = cr.component_quantities(res.params[6 * k : 6 * k + 6], beam)
                q_mc = [cr.component_quantities(sample[6 * k : 6 * k + 6], beam) for sample in res.samples if np.all(np.isfinite(sample))]
                peak, e, n, major, minor, pa = res.params[6 * k : 6 * k + 6]
                coord_d = coord_of(job, native, e, n)
                diffuse = {
                    **{key: q[key] for key in ("flux", "fwhm_major", "fwhm_minor", "fwhm_pa", "dc_major", "dc_minor")},
                    "flux_err": cr.summarise_samples([x["flux"] for x in q_mc])["std"],
                    "coord": coord_d,
                    "template": (coord_d, cr.intrinsic_covariance(cr.covariance(major, minor, pa), beam), q["flux"]),
                    "snr": res.choice.get(m, {}).get("diffuse_snr", np.nan),
                }
                comp_rows.append({
                    "Source_index": m, "group": job.group, "component": k, "role": roles[k],
                    "RA": coord_d.ra.deg, "DEC": coord_d.dec.deg,
                    **{key: q[key] for key in ("peak", "flux", "fwhm_major", "fwhm_minor", "fwhm_pa", "dc_major", "dc_minor", "dc_pa")},
                    "flux_err": diffuse["flux_err"],
                })
            choice = res.choice.get(m, {})
            per_source[m] = {
                "group": job.group,
                "group_size": len(members),
                "n_components": len(idx),
                "diffuse": diffuse,
                "model_choice": choice.get("model", "given components" if m in job.given_sources else ("pybdsf components" if len(idx) > 1 else "single")),
                "peak_residual_sigma": choice.get("peak_residual", np.nan),
                "decomposition_flagged": bool(choice.get("flagged", False)),
                "coord": coord,
                "best": best,
                "errors": errors,
                "frac_unresolved": float(1.0 - np.mean([q["resolved_major"] for q in mc])) if mc else np.nan,
                "frac_unresolved_minor": float(1.0 - np.mean([q["resolved_minor"] for q in mc])) if mc else np.nan,
                "templates": templates,
                "chi2_red": res.chi2_red,
                "size_at_limit": bool(any(res.size_at_limit[k] for k in idx)) if res.size_at_limit else False,
                "residual_rms": res.residual_rms,
                "fit_rms": job.rms,
                "n_pix": res.n_pix,
                "success": res.success,
            }
    return per_source, Table(rows=comp_rows) if comp_rows else Table()


def coord_of(job: cr.GroupFitInput, ctx: ImageContext, e: float, n: float) -> SkyCoord:
    x, y = job.cut.pixels(np.array([e]), np.array([n]))
    return ctx.wcs.pixel_to_world(x[0], y[0])


# ---------------------------------------------------------------------------
# Aperture (method B) and templates in one image
# ---------------------------------------------------------------------------


def measure_group_in_image(
    members: list[int],
    catalogue: Table,
    per_source: dict[int, dict],
    neighbours: list[Neighbour],
    ctx: ImageContext,
    config: PhotometryStageConfig,
    *,
    native: bool,
) -> dict[int, dict]:
    """Template fit of the whole group, then an aperture per member with the
    other members' fitted templates subtracted."""
    ap_cfg = config.aperture
    centre, extent = group_geometry(members, catalogue)
    # The window must also hold the fitted (method A) shapes, which can be
    # larger than PyBDSF's for extended sources and diffuse components.
    for m in members:
        sizes = [per_source[m]["best"]["fwhm_major"]]
        if per_source[m].get("diffuse") is not None:
            sizes.append(per_source[m]["diffuse"]["fwhm_major"])
        extent = max(extent, float(centre.separation(per_source[m]["coord"]).arcsec) + 0.75 * max(sizes))
    fit_radius = extent + config.gaussian_fit.fit_margin_beams * ctx.beam_geo
    radii = {}
    for m in members:
        cov = per_source[m]["best"]["cov"] if native else cr.intrinsic_covariance(per_source[m]["best"]["cov"], per_source_beam(per_source[m])) + ctx.beam_cov
        fmaj, fmin, _ = cr.shape(cov)
        radii[m] = float(np.clip(ap_cfg.radius_fwhm * math.sqrt(fmaj * fmin), ap_cfg.min_radius_beams * ctx.beam_geo, ap_cfg.max_radius_arcsec))
    outer = max(radii.values()) * ap_cfg.annulus_outer
    cut = ctx.cutout(centre, max(fit_radius, extent + outer) + 2 * ctx.beam_geo)
    others = neighbour_mask(cut, ctx, neighbours, set(members), common=not native)
    fit_used = (np.hypot(cut.E, cut.N) <= fit_radius) & ~others & np.isfinite(cut.data)

    sources = []
    for m in members:
        parts = []
        for coord, intrinsic, flux in per_source[m]["templates"]:
            e, n = ctx.offsets(cut, coord)
            parts.append((float(e[0]), float(n[0]), intrinsic, flux))
        sources.append(parts)
    # Diffuse components of decomposed sources are fitted as templates of
    # their own, so that they are neither given to the compact source nor
    # left in its aperture.
    diffuse_of = {}
    for m in members:
        d = per_source[m].get("diffuse")
        if d is not None:
            coord, intrinsic, flux = d["template"]
            e, n = ctx.offsets(cut, coord)
            diffuse_of[m] = len(sources)
            sources.append([(float(e[0]), float(n[0]), intrinsic, flux)])
    coef, cov, resid_rms, unit_models = cr.template_fit(cut, fit_used, sources)
    n_src = len(sources)
    amplitudes = np.nan_to_num(coef[:n_src])
    models = unit_models * amplitudes[:, None, None]
    rms = ctx.local_rms(cut, fit_used)

    out = {}
    for k, m in enumerate(members):
        sel = np.arange(n_src) == k
        flux_t = float(coef[k])
        var_t = float(cov[k, k])
        coord = per_source[m]["coord"]
        px, py = np.rint(ctx.pixel(coord)).astype(int)
        covered = (0 <= py < ctx.data.shape[0] and 0 <= px < ctx.data.shape[1]
                   and np.isfinite(ctx.data[py, px]) and np.isfinite(ctx.rms[py, px]))
        e0, n0 = ctx.offsets(cut, coord)
        other_models = models[~sel].sum(axis=0) if (~sel).any() else 0.0
        own_template = unit_models[k]
        # Within the group, subtract the other members' fitted models rather
        # than masking them, so overlapping apertures keep their own flux.
        sub = replace(cut, data=cut.data - other_models)
        ap = cr.aperture_photometry(
            sub, others, rms, float(e0[0]), float(n0[0]), radii[m], (ap_cfg.annulus_inner, ap_cfg.annulus_outer),
            ap_cfg.recentre_iterations if native else 0, own_template, ap_cfg.min_annulus_pixels,
        )
        d = np.hypot(cut.E - float(e0[0]), cut.N - float(n0[0]))
        w = cr.ramp(d, radii[m], math.sqrt(cut.pixel_area_arcsec2))
        blend = float(np.sum(w * other_models) / max(np.sum(w * models[sel].sum(axis=0)), 1e-30)) if (~sel).any() else 0.0
        j = diffuse_of.get(m)
        out[m] = {
            "diffuse_tmpl_flux": float(coef[j]) if j is not None else np.nan,
            "diffuse_tmpl_err": math.sqrt(float(cov[j, j])) if j is not None and np.isfinite(cov[j, j]) and cov[j, j] > 0 else np.nan,
            "covered": covered,
            "tmpl_flux": flux_t if covered else np.nan,
            "tmpl_err": math.sqrt(var_t) if np.isfinite(var_t) and var_t > 0 else np.nan,
            "tmpl_resid_rms": resid_rms,
            "ap": ap,
            "ap_blend_fraction": blend,
            "rms": rms,
            "cut": cut,
            "models": models,
            "masks": others,
            "fit_radius": fit_radius,
        }
    return out


def per_source_beam(entry: dict) -> np.ndarray:
    return entry["native_beam_cov"]


# ---------------------------------------------------------------------------
# Catalogue assembly
# ---------------------------------------------------------------------------


def reference_ghz(header):
    """Use the image frequency axis, not a spectral-line rest frequency."""
    for axis in range(1, header["NAXIS"]+1):
        if header.get(f"CTYPE{axis}", "").startswith("FREQ"):
            return (header[f"CRVAL{axis}"] * u.Unit(header.get(f"CUNIT{axis}") or "Hz")).to_value(u.GHz)
    raise ValueError("Image has no frequency axis")


def calibration_terms(config, catalogue):
    # v3 delivery README, Known limits. Nearest pointing as in Fig. 4.
    fields = json.loads((config.base.project_root.parent/"meta/pointings.json").read_text())
    centres = SkyCoord([r["ra"] for r in fields.values()], [r["dec"] for r in fields.values()], unit="deg")
    coords = SkyCoord(catalogue["RA"], catalogue["DEC"], unit="deg")
    nearest = np.array(list(fields), int)[coords.match_to_catalog_sky(centres)[0]]
    weak = [2,6,7,12,15,16,17,20,21,26,27,28,31,32,34,37,40,41,42,46,47,48,49,50,51,52,53,55,62,63,64,65]
    faint = np.isin(nearest, weak) & (np.asarray(catalogue["snr_peak"]) < 30)
    s4 = np.asarray(catalogue["cluster_name"], dtype=str) == "M31X J004147.80+411847.8"
    common = np.hypot(config.calibration_fractional_error, .03*s4)
    # S20 and S17 directions from M4_sources.json. Include the bright cores.
    peeled = SkyCoord([10.422092444735544,10.715122354883425],
                      [41.059137998401205,41.442795002948415],unit="deg")
    distance = coords.match_to_catalog_sky(peeled)[1].arcmin
    return dict(pointing=nearest, weak_selfcal=faint, s4=s4,
                peel_zone=distance < config.crowding.near_bright_radius_arcmin,
                peak_frac=np.hypot(common, .10*faint), flux_frac=np.hypot(common, .05*faint),
                alpha_sys=np.hypot(.03, .15*s4))


def bright_separation(catalogue: Table, bright: np.ndarray) -> np.ndarray:
    """Distance (arcmin) of each source to the nearest bright source other than itself."""
    coords = SkyCoord(catalogue["RA"], catalogue["DEC"], unit="deg")
    separation = np.full(len(catalogue), np.inf)
    for b in np.nonzero(bright)[0]:
        d = coords.separation(coords[b]).arcmin
        d[b] = np.inf
        separation = np.minimum(separation, d)
    return separation


def add_resolution(table, config):
    """Classify entries using the major-axis refit fraction, independently of flux."""
    forced = np.isin(np.asarray(table["fit_model"], dtype=str), ["beam", "fixed beam"])
    if config.reviewed_v3 and "parent_id" in table.colnames:
        forced |= np.isin(table["parent_id"], config.reviewed_v3["beam_core"])
    fraction = np.round(1.0 - np.asarray(table["fit_frac_unresolved"]), 12)
    table["beam_constrained"] = forced
    table["mc_resolved_fraction"] = fraction
    table["resolution"] = np.where((fraction > .95) & ~forced, "resolved", "unresolved")


def assemble(
    config: PhotometryStageConfig,
    catalogue: Table,
    groups: np.ndarray,
    bright: np.ndarray,
    per_source: dict[int, dict],
    native_meas: dict[int, dict],
    band_meas: dict[str, dict[int, dict]],
    bdsf: dict[str, dict[str, np.ndarray]],
    frequencies: dict[str, float],
    single: np.ndarray | None = None,
    source_class: np.ndarray | None = None,
    masks: dict[int, dict] | None = None,
) -> Table:
    terms = calibration_terms(config, catalogue)
    cal = terms["flux_frac"]
    n = len(catalogue)
    single = np.zeros(n, dtype=bool) if single is None else single
    source_class = np.full(n, "compact") if source_class is None else source_class
    masks = masks or {}
    out = Table()
    for column in ("Name", "Source_id", "parent_id", "Isl_id", "S_Code", "snr_peak", "pb_response", "selection", "edge_fraction",
                   "cluster_id", "cluster_name", "n_in_cluster"):
        if column in catalogue.colnames:
            out[column] = catalogue[column]
    out["source_class"] = np.asarray(source_class, dtype="<U8")
    out["single_component"] = np.asarray(single, dtype=bool)
    out["group_id"] = groups.astype(np.int32)
    out["group_size"] = np.array([per_source[i]["group_size"] for i in range(n)], dtype=np.int16)
    out["n_components"] = np.array([per_source[i]["n_components"] for i in range(n)], dtype=np.int16)
    out["bright_source"] = bright
    sep_bright = bright_separation(catalogue, bright)
    out["near_bright_source"] = sep_bright < config.crowding.near_bright_radius_arcmin
    out["sep_bright_arcmin"] = np.where(np.isfinite(sep_bright), sep_bright, np.nan)
    out["sep_bright_arcmin"].unit = "arcmin"

    def col(name, values, unit=None):
        out[name] = np.asarray(values, dtype=float)
        if unit is not None:
            out[name].unit = unit

    for key, values in terms.items():
        out[key] = values
    # Peak of the brightest fitted compact component for combined entries.
    col("fit_peak", [per_source[i]["best"]["peak"] for i in range(n)], u.Jy/u.beam)
    col("fit_peak_err_stat", [per_source[i]["errors"]["peak"] for i in range(n)], u.Jy/u.beam)
    col("fit_peak_err", np.hypot(out["fit_peak_err_stat"], terms["peak_frac"]*out["fit_peak"]), u.Jy/u.beam)
    # Method A, native full band.
    col("RA", [per_source[i]["coord"].ra.deg for i in range(n)], u.deg)
    col("DEC", [per_source[i]["coord"].dec.deg for i in range(n)], u.deg)
    col("E_RA", [per_source[i]["errors"]["e"] for i in range(n)], u.arcsec)
    col("E_DEC", [per_source[i]["errors"]["n"] for i in range(n)], u.arcsec)
    col("fit_flux", [per_source[i]["best"]["flux"] for i in range(n)], u.Jy)
    col("fit_flux_err", [per_source[i]["errors"]["flux"] for i in range(n)], u.Jy)
    for key in ("fwhm_major", "fwhm_minor", "dc_major", "dc_minor", "dc_theta"):
        col(f"fit_{key}", [per_source[i]["best"][key] for i in range(n)], u.arcsec)
        col(f"fit_{key}_err", [per_source[i]["errors"].get(key, np.nan) for i in range(n)], u.arcsec)
    col("fit_fwhm_pa", [per_source[i]["best"]["fwhm_pa"] for i in range(n)], u.deg)
    col("fit_dc_pa", [per_source[i]["best"]["dc_pa"] for i in range(n)], u.deg)
    col("fit_frac_unresolved", [per_source[i]["frac_unresolved"] for i in range(n)])
    out["fit_size_at_limit"] = np.array([per_source[i]["size_at_limit"] for i in range(n)], dtype=bool)
    out["fit_model"] = np.array([per_source[i]["model_choice"] for i in range(n)], dtype="<U18")
    out["fit_decomposition_flagged"] = np.array([per_source[i]["decomposition_flagged"] for i in range(n)], dtype=bool)
    col("fit_peak_residual_sigma", [per_source[i]["peak_residual_sigma"] for i in range(n)])

    # Diffuse component of decomposed sources (native fit, then per band).
    has_diffuse = np.array([per_source[i]["diffuse"] is not None for i in range(n)])
    out["has_diffuse"] = has_diffuse

    def dget(i, key):
        d = per_source[i]["diffuse"]
        return d[key] if d is not None else np.nan

    col("diffuse_fit_flux", [dget(i, "flux") for i in range(n)], u.Jy)
    col("diffuse_fit_flux_err", [dget(i, "flux_err") for i in range(n)], u.Jy)
    col("diffuse_fit_snr", [dget(i, "snr") for i in range(n)])
    for key in ("fwhm_major", "fwhm_minor", "dc_major", "dc_minor"):
        col(f"diffuse_fit_{key}", [dget(i, key) for i in range(n)], u.arcsec)
    col("diffuse_fit_fwhm_pa", [dget(i, "fwhm_pa") for i in range(n)], u.deg)
    col("diffuse_RA", [per_source[i]["diffuse"]["coord"].ra.deg if has_diffuse[i] else np.nan for i in range(n)], u.deg)
    col("diffuse_DEC", [per_source[i]["diffuse"]["coord"].dec.deg if has_diffuse[i] else np.nan for i in range(n)], u.deg)

    # S/N masks of extended sources (common-beam full band).
    def mget(i, key):
        return masks[i][key] if i in masks else np.nan

    out["has_mask"] = np.array([i in masks for i in range(n)])
    col("mask_snr_threshold", [mget(i, "snr_threshold") for i in range(n)])
    col("mask_n_pix", [mget(i, "n_pix") for i in range(n)])
    col("mask_area", [mget(i, "area_arcsec2") for i in range(n)], u.arcsec**2)
    col("mask_equivalent_radius", [mget(i, "equivalent_radius") for i in range(n)], u.arcsec)
    col("mask_max_extent", [mget(i, "max_extent") for i in range(n)], u.arcsec)
    col("mask_flux", [mget(i, "flux") for i in range(n)], u.Jy)
    col("mask_flux_err", [mget(i, "flux_err") for i in range(n)], u.Jy)
    out["mask_hdu"] = np.array([masks[i]["hdu"] if i in masks else "" for i in range(n)], dtype="<U32")
    col("fit_chi2_red", [per_source[i]["chi2_red"] for i in range(n)])
    col("fit_residual_rms", [per_source[i]["residual_rms"] for i in range(n)], u.Jy / u.beam)
    out["fit_success"] = np.array([per_source[i]["success"] for i in range(n)])

    # Method B, native full band.
    ap = [native_meas[i]["ap"] for i in range(n)]
    col("apn_flux", [a.flux for a in ap], u.Jy)
    col("apn_flux_err", [a.error for a in ap], u.Jy)
    col("apn_radius", [a.radius for a in ap], u.arcsec)
    col("apn_correction", [a.correction for a in ap])
    col("apn_fwhm_growth", [a.fwhm_growth for a in ap], u.arcsec)
    col("apn_fwhm_peak_ratio", [a.fwhm_peak_ratio for a in ap], u.arcsec)
    col("apn_blend_fraction", [native_meas[i]["ap_blend_fraction"] for i in range(n)])

    labels = band_labels(config)
    for label in labels:
        col(f"nu_{label}", np.full(n, frequencies[label]), u.GHz)
        meas = band_meas[label]
        tmpl = np.array([meas[i]["tmpl_flux"] for i in range(n)])
        tmpl_err = np.array([meas[i]["tmpl_err"] for i in range(n)])
        apb = [meas[i]["ap"] for i in range(n)]
        ap_flux = np.array([a.flux for a in apb])
        ap_err = np.array([a.error for a in apb])
        covered = np.array([meas[i]["covered"] for i in range(n)])
        out[f"{label}_covered"] = covered
        bd = bdsf[label]
        for method, flux, err in (("tmpl", tmpl, tmpl_err), ("ap", ap_flux, ap_err), ("bdsf", bd["total"], bd["e_total"])):
            flux, err = np.where(covered, flux, np.nan), np.where(covered, err, np.nan)
            col(f"{label}_{method}_flux", flux, u.Jy)
            col(f"{label}_{method}_err_stat", err, u.Jy)
            col(f"{label}_{method}_err", np.hypot(err, cal * np.abs(flux)), u.Jy)
            out[f"{label}_{method}_ok"] = np.isfinite(flux) & np.isfinite(err) & (err > 0)
        col(f"diffuse_{label}_tmpl_flux", [meas[i]["diffuse_tmpl_flux"] for i in range(n)], u.Jy)
        col(f"diffuse_{label}_tmpl_err_stat", [meas[i]["diffuse_tmpl_err"] for i in range(n)], u.Jy)
        col(f"{label}_ap_correction", [a.correction for a in apb])
        col(f"{label}_ap_blend_fraction", [meas[i]["ap_blend_fraction"] for i in range(n)])
        col(f"{label}_bdsf_sep", bd["sep"], u.arcsec)
        out[f"{label}_bdsf_n_within"] = bd["n_within"]
        if label == "fullband":
            flux, err = map(np.asarray, (out["fit_flux"], out["fit_flux_err"]))
            available = np.asarray(out["fit_success"])
        else:
            flux, err = tmpl, tmpl_err
            available = covered & np.asarray(out["fit_success"])
        ok = available & np.isfinite(flux) & np.isfinite(err) & (err > 0)
        col(f"{label}_adopt_flux", np.where(ok, flux, np.nan), u.Jy)
        col(f"{label}_adopt_err_stat", np.where(ok, err, np.nan), u.Jy)
        col(f"{label}_adopt_err", np.where(ok, np.hypot(err, cal*flux), np.nan), u.Jy)
        out[f"{label}_adopt_ok"] = ok
        lo, hi = np.full(n,np.nan), np.full(n,np.nan)
        count = np.zeros(n,int)
        disagree = np.zeros(n,bool)
        for method in ("tmpl","ap","bdsf"):
            valid = np.asarray(out[f"{label}_{method}_ok"]).copy()
            if method == "bdsf":
                valid &= ~has_diffuse
            value = np.asarray(out[f"{label}_{method}_flux"])
            error = np.asarray(out[f"{label}_{method}_err_stat"])
            lo[valid] = np.fmin(lo[valid], value[valid])
            hi[valid] = np.fmax(hi[valid], value[valid])
            count += valid
            disagree |= valid & ok & (abs(value-flux) > 3*np.hypot(error,err))
        col(f"{label}_methods_lo", lo, u.Jy)
        col(f"{label}_methods_hi", hi, u.Jy)
        out[f"{label}_n_methods"] = count
        out[f"{label}_disagree"] = disagree

    sub = [s.label for s in config.base.subbands]
    nu = np.array([frequencies[label] for label in sub])
    for method in METHODS:
        columns = spectral_index_columns(
            nu,
            np.column_stack([out[f"{label}_{method}_flux"] for label in sub]),
            np.column_stack([out[f"{label}_{method}_err_stat"] for label in sub]),
            np.column_stack([out[f"{label}_{method}_ok"] for label in sub]),
            terms["alpha_sys"],
        )
        for name, values in columns.items():
            out[f"{method}_{name}"] = values
    add_resolution(out, config)
    out.meta["CMNBEAM"] = config.target_major_arcsec
    out.meta["CALERR"] = config.calibration_fractional_error
    return out


# ---------------------------------------------------------------------------
# S/N masks of extended sources
# ---------------------------------------------------------------------------


def extended_masks(
    catalogue: Table,
    per_source: dict[int, dict],
    source_class: np.ndarray,
    neighbours: list[Neighbour],
    ctx: ImageContext,
    native: ImageContext,
    acf_native: np.ndarray,
    config: PhotometryStageConfig,
) -> tuple[dict[int, dict], list[fits.ImageHDU], np.ndarray]:
    """Connected S/N >= threshold regions of the extended sources.

    The mask is drawn on the common-beam full band (``ctx``): pixels with
    image / rms >= ``mask_snr``, outside the masks of all other sources,
    connected (8-neighbour) to the source's fitted half-maximum ellipse.
    Its flux is the sum over the mask divided by the beam area; the error
    uses the noise correlation area of the common-beam image (the measured
    native noise autocorrelation broadened by the convolution kernel).

    Returns per-source results, one mask cutout HDU per source (uint8, with
    WCS) and a full-grid segmentation map (catalogue row + 1, 0 = none).
    """
    from scipy import ndimage
    from scipy.spatial import ConvexHull
    from scipy.spatial.distance import pdist

    ext = config.extended
    pixel_area = abs(float(np.linalg.det(ctx.matrix)))
    kernel_cov = ctx.beam_cov - native.beam_cov
    acf_common = acf_native + 2.0 * kernel_cov
    noise_area_pix = 2.0 * math.pi * math.sqrt(np.linalg.det(acf_common)) / pixel_area
    segmentation = np.zeros(ctx.data.shape, dtype=np.int16)
    results: dict[int, dict] = {}
    hdus: list[fits.ImageHDU] = []
    for i in np.nonzero(np.asarray(source_class) == "extended")[0]:
        i = int(i)
        entry = per_source[i]
        coord = entry["coord"]
        radius = max(ext.cutout_min_arcsec, ext.cutout_fwhm_factor * float(entry["best"]["fwhm_major"]))
        cut = ctx.cutout(coord, radius)
        ny, nx = cut.data.shape
        rms = ctx.rms[cut.y0 : cut.y0 + ny, cut.x0 : cut.x0 + nx]
        snr = cut.data / rms
        others = neighbour_mask(cut, ctx, neighbours, {i}, common=True)
        above = np.isfinite(snr) & (snr >= ext.mask_snr) & ~others
        labels, _ = ndimage.label(above, structure=np.ones((3, 3)))
        # Seed: the fitted half-maximum ellipse at the common beam.
        cov = cr.intrinsic_covariance(entry["best"]["cov"], native.beam_cov) + ctx.beam_cov
        e0, n0 = ctx.offsets(cut, coord)
        inv = np.linalg.inv(cov)
        dE, dN = cut.E - float(e0[0]), cut.N - float(n0[0])
        seed = inv[0, 0] * dE**2 + 2 * inv[0, 1] * dE * dN + inv[1, 1] * dN**2 <= 2.0 * math.log(2.0)
        keep_labels = set(np.unique(labels[seed & above])) - {0}
        mask = np.isin(labels, list(keep_labels)) if keep_labels else np.zeros_like(above)
        n_pix = int(mask.sum())
        if n_pix:
            flux = float(np.sum(cut.data[mask]) / cut.beam_area_pix)
            flux_err = float(np.median(rms[mask]) * math.sqrt(n_pix * noise_area_pix) / cut.beam_area_pix)
            points = np.column_stack([cut.E[mask], cut.N[mask]])
            try:
                hull = points[ConvexHull(points).vertices] if n_pix >= 3 else points
            except Exception:  # degenerate (collinear) masks
                hull = points
            max_extent = float(pdist(hull).max()) if len(hull) > 1 else 0.0
        else:
            flux = flux_err = max_extent = np.nan
        name = str(catalogue["Name"][i]).replace("M31X ", "")
        wcs = ctx.wcs.slice((slice(cut.y0, cut.y0 + ny), slice(cut.x0, cut.x0 + nx)))
        header = wcs.to_header()
        header["EXTNAME"] = name
        header["SRCNAME"] = str(catalogue["Name"][i])
        header["SNRTHR"] = (ext.mask_snr, "S/N threshold of the mask")
        header["NPIX"] = n_pix
        header["FLUX"] = (flux, "Jy, sum over mask / beam area")
        header["FLUXERR"] = (flux_err, "Jy")
        header["IMAGE"] = "full band at the common beam"
        hdus.append(fits.ImageHDU(mask.astype(np.uint8), header=header))
        segmentation[cut.y0 : cut.y0 + ny, cut.x0 : cut.x0 + nx][mask] = i + 1
        area = n_pix * pixel_area
        results[i] = {
            "snr_threshold": ext.mask_snr,
            "n_pix": n_pix,
            "area_arcsec2": area,
            "equivalent_radius": math.sqrt(area / math.pi),
            "max_extent": max_extent,
            "flux": flux,
            "flux_err": flux_err,
            "hdu": name,
            "cut": cut,
            "mask": mask,
        }
    return results, hdus, segmentation


# ---------------------------------------------------------------------------
# QA pages, figures and summary
# ---------------------------------------------------------------------------


def _panel_image(axis, cut, image, title, vmin, vmax, linear_width=None):
    """Residuals (symmetric limits) are shown linearly; images with an asinh
    stretch that is linear below ``linear_width`` (a few sigma), so faint
    structure next to bright sources stays visible."""
    from matplotlib.colors import AsinhNorm

    extent = [cut.E.max(), cut.E.min(), cut.N.min(), cut.N.max()]
    if vmin < 0 and -vmin == vmax:
        axis.imshow(image, origin="lower", extent=extent, cmap="RdBu_r", vmin=vmin, vmax=vmax, interpolation="nearest")
    else:
        norm = AsinhNorm(linear_width=linear_width or (vmax - vmin) / 10, vmin=vmin, vmax=vmax)
        axis.imshow(image, origin="lower", extent=extent, cmap="bone", norm=norm, interpolation="nearest")
    axis.set_title(title, fontsize=7)
    axis.tick_params(labelsize=6)
    axis.grid(False)


def _mask_on_cut(cut: cr.Cutout, mres: dict) -> np.ndarray:
    """A mask from another cutout of the same pixel grid, placed on ``cut``."""
    out = np.zeros(cut.data.shape, dtype=bool)
    mcut, mask = mres["cut"], mres["mask"]
    y0, x0 = max(cut.y0, mcut.y0), max(cut.x0, mcut.x0)
    y1 = min(cut.y0 + cut.data.shape[0], mcut.y0 + mask.shape[0])
    x1 = min(cut.x0 + cut.data.shape[1], mcut.x0 + mask.shape[1])
    if y1 > y0 and x1 > x0:
        out[y0 - cut.y0 : y1 - cut.y0, x0 - cut.x0 : x1 - cut.x0] = mask[y0 - mcut.y0 : y1 - mcut.y0, x0 - mcut.x0 : x1 - mcut.x0]
    return out


def write_qa_pages(config: PhotometryStageConfig, table: Table, catalogue: Table, groups: np.ndarray, jobs, results, native_meas, layout: StagePaths, masks: dict | None = None) -> Path:
    path = layout.figures / f"qa_groups_cb{config.beam_tag}.pdf"
    labels = [s.label for s in config.base.subbands]
    masks = masks or {}
    with PdfPages(path) as pdf:
        for page, job in enumerate(jobs, start=1):
            res = results[job.group]
            members = sorted({c.source for c in job.components})
            cut = job.cut
            sigma = res.residual_rms if np.isfinite(res.residual_rms) and res.residual_rms > 0 else job.rms
            fig, axes = plt.subplots(2, 3, figsize=(10, 6.6))
            vmax = max(np.nanmax(np.where(job.fit_mask, cut.data, np.nan)), 5 * sigma)
            _panel_image(axes[0, 0], cut, np.where(np.isfinite(cut.data), cut.data, np.nan), "native full band (asinh); grey = masked", -3 * sigma, vmax, 3 * sigma)
            axes[0, 0].contourf(cut.E, cut.N, (~job.fit_mask).astype(float), levels=[0.5, 1.5], colors=["0.6"], alpha=0.45)
            roles = res.roles or ["main"] * len(job.components)
            n_diffuse = sum(r == "diffuse" for r in roles)
            title = f"method A model ({len(roles) - n_diffuse} Gaussians" + (f" + {n_diffuse} diffuse" if n_diffuse else "") + " + plane)"
            _panel_image(axes[0, 1], cut, np.where(job.fit_mask, res.model, np.nan), title, -3 * sigma, vmax, 3 * sigma)
            comps_final = res.components or job.components
            for k, (comp, role) in enumerate(zip(comps_final, roles)):
                pk, e, n, major, minor, pa = res.params[6 * k : 6 * k + 6]
                fmaj, fmin, fpa = cr.shape(cr.covariance(major, minor, pa))
                axes[0, 1].add_patch(Ellipse((e, n), fmin, fmaj, angle=-fpa, fill=False, lw=0.7,
                                             color="C9" if role == "diffuse" else "C3", ls="--" if role == "diffuse" else "-"))
            resid = np.where(job.fit_mask, cut.data - res.model, np.nan)
            _panel_image(axes[0, 2], cut, resid, f"residual, rms {sigma * 1e6:.1f} uJy/beam, chi2r {res.chi2_red:.2f}", -5 * sigma, 5 * sigma)
            _panel_image(axes[1, 0], cut, np.where(np.isfinite(cut.data), cut.data, np.nan), "aperture, annulus, half-max ellipse", -3 * sigma, vmax, 3 * sigma)
            for m in members:
                ap = native_meas[m]["ap"]
                if not ap.ok:
                    continue
                for radius, style in ((ap.radius, "-"), (1.4 * ap.radius, ":"), (2.2 * ap.radius, ":")):
                    axes[1, 0].add_patch(Circle((ap.e, ap.n), radius, fill=False, color="C1", ls=style, lw=0.8))
                row = table[m]
                axes[1, 0].add_patch(Ellipse((ap.e, ap.n), row["fit_fwhm_minor"], row["fit_fwhm_major"], angle=-row["fit_fwhm_pa"], fill=False, color="C3", lw=0.8))
                axes[1, 1].plot(ap.growth_r, ap.growth_s / ap.flux_raw if ap.flux_raw else ap.growth_s, label=str(catalogue["Name"][m])[-17:])
                if np.isfinite(ap.r50):
                    axes[1, 1].axvline(ap.r50, color="0.5", lw=0.6, ls=":")
            axes[1, 0].contourf(cut.E, cut.N, (~job.fit_mask).astype(float), levels=[0.5, 1.5], colors=["0.6"], alpha=0.45)
            for m in members:
                if m in masks and masks[m]["n_pix"]:
                    on_cut = _mask_on_cut(cut, masks[m])
                    for axis in (axes[0, 0], axes[1, 0]):
                        axis.contour(cut.E, cut.N, on_cut.astype(float), levels=[0.5], colors="lime", linewidths=0.8)
            for axis in (axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0]):
                axis.set_xlim(cut.E.max(), cut.E.min())
                axis.set_ylim(cut.N.min(), cut.N.max())
            axes[1, 1].set_xlabel("radius [arcsec]", fontsize=7)
            axes[1, 1].set_ylabel("S(<r) / S(aperture)", fontsize=7)
            axes[1, 1].axhline(0.5, color="0.5", lw=0.6)
            axes[1, 1].legend(fontsize=5)
            axes[1, 1].tick_params(labelsize=6)
            styles = {"tmpl": ("o", "C0"), "ap": ("s", "C1"), "bdsf": ("^", "C2"), "adopt": ("*", "k")}
            for m in members:
                row = table[m]
                nu = np.array([row[f"nu_{label}"] for label in labels])
                for k, (method, (marker, colour)) in enumerate(styles.items()):
                    s = np.array([row[f"{label}_{method}_flux"] for label in labels]) * 1e3
                    e = np.array([row[f"{label}_{method}_err"] for label in labels]) * 1e3
                    axes[1, 2].errorbar(nu * (1 + 0.005 * (k - 1.5)), s, yerr=e, fmt=marker, color=colour, ms=3, capsize=1.5, lw=0.7, label=METHODS[method] if m == members[0] else None)
            axes[1, 2].set_xscale("log")
            axes[1, 2].axhline(0, color="0.7", lw=.5)
            axes[1, 2].set_xlabel("frequency [GHz]", fontsize=7)
            axes[1, 2].set_ylabel("flux density [mJy]", fontsize=7)
            axes[1, 2].legend(fontsize=5)
            axes[1, 2].tick_params(labelsize=6)
            def tag(m):
                row = table[m]
                bits = [str(row["fit_model"])]
                if row["source_class"] == "extended":
                    bits.append("extended, S/N mask in green")
                if row["fit_size_at_limit"]:
                    bits.append("size at limit")
                if np.isfinite(row["fit_peak_residual_sigma"]):
                    bits.append(f"peak resid {row['fit_peak_residual_sigma']:.1f} sigma")
                return f"{catalogue['Name'][m]} [{'; '.join(bits)}]"

            names = "\n".join(tag(m) for m in members)
            fig.suptitle(f"page {page}, group {job.group}\n{names}", fontsize=7)
            fig.tight_layout(rect=(0, 0, 1, 1 - 0.022 * (len(members) + 1)))
            pdf.savefig(fig)
            plt.close(fig)
    return path


def plot_method_comparison(config: PhotometryStageConfig, table: Table, layout: StagePaths) -> list[Path]:
    labels = band_labels(config)
    fig, axes = plt.subplots(2, len(labels), figsize=(3.2 * len(labels), 6.2), sharex=True)
    for column, label in enumerate(labels):
        ref = np.asarray(table[f"{label}_tmpl_flux"]) * 1e3
        for row, (method, colour) in enumerate((("ap", "C1"), ("bdsf", "C2"))):
            other = np.asarray(table[f"{label}_{method}_flux"]) * 1e3
            ok = np.isfinite(ref) & np.isfinite(other) & (ref > 0)
            axis = axes[row, column]
            axis.scatter(ref[ok], other[ok] / ref[ok], s=8, color=colour)
            axis.axhline(1, color="k", lw=0.8)
            axis.set_xscale("log")
            axis.set_ylim(0, 2.5)
            if row == 0:
                axis.set_title(label, fontsize=9)
            if row == 1:
                axis.set_xlabel("template flux [mJy]")
            if column == 0:
                axis.set_ylabel(f"{METHODS[method]} / template")
    fig.tight_layout()
    outputs = []
    for suffix in ("png", "pdf"):
        path = layout.figures / f"flux_methods_cb{config.beam_tag}.{suffix}"
        fig.savefig(path)
        outputs.append(path)
    plt.close(fig)
    return outputs


def plot_alpha(config: PhotometryStageConfig, table: Table, layout: StagePaths) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    bins = np.linspace(-4, 4, 33)
    for method in METHODS:
        valid = np.asarray(table[f"{method}_n_valid_subbands"]) == 4
        values = np.asarray(table[f"{method}_alpha_all_8p5_11p5"])[valid]
        values = values[np.isfinite(values)]
        if values.size:
            axes[0].hist(values, bins=bins, histtype="step", lw=1.5, label=f"{METHODS[method]} (N={values.size}, median {np.median(values):+.2f})")
    for x in (-0.7, -0.1):
        axes[0].axvline(x, color="0.5", ls=":")
    axes[0].set_xlabel(r"four-band $\alpha$")
    axes[0].set_ylabel("Number")
    axes[0].legend(fontsize=7)
    alpha = np.asarray(table["adopt_alpha_all_8p5_11p5"])
    err = np.asarray(table["adopt_E_alpha_all_8p5_11p5"])
    axes[1].errorbar(table["snr_peak"], alpha, yerr=err, fmt="o", ms=3, lw=0.6)
    axes[1].set_xscale("log")
    axes[1].set_ylim(-4, 4)
    axes[1].set_xlabel("full-band peak S/N")
    axes[1].set_ylabel(r"adopted $\alpha$")
    fig.tight_layout()
    outputs = []
    for suffix in ("png", "pdf"):
        path = layout.figures / f"alpha_methods_cb{config.beam_tag}.{suffix}"
        fig.savefig(path)
        outputs.append(path)
    plt.close(fig)
    return outputs


def summarise(config: PhotometryStageConfig, table: Table, convolution: dict, noise: dict, layout: StagePaths, injection: dict | None = None,
              override_states: list[str] | None = None) -> dict:
    labels = band_labels(config)
    sizes = np.asarray(table["group_size"])
    summary: dict[str, Any] = {
        "stage": STAGE,
        "image_version": config.base.image_version,
        "decision_policy": config.base.decision_policy,
        "source_overrides": {k: (override_states or []).count(k) for k in sorted(set(override_states or []))},
        "common_beam_arcsec_deg": [config.target_major_arcsec, config.target_minor_arcsec, config.target_pa_deg],
        "n_sources": len(table),
        "groups": {
            "n_groups": int(len(np.unique(table["group_id"]))),
            "sources_in_groups_of_2_or_more": int(np.sum(sizes > 1)),
            "largest_group": int(sizes.max()),
            "bright_sources": int(np.sum(table["bright_source"])),
            "near_bright_source": int(np.sum(table["near_bright_source"])),
        },
        "noise_autocorrelation": noise,
        "convolution": {
            role: {"native_beam_arcsec_deg": item["native_beam_arcsec_deg"], "kernel_arcsec_deg": item["kernel_arcsec_deg"],
                   "jybeam_scale_factor": item["jybeam_scale_factor"], "check": item["native_convolved_with_kernel"]}
            for role, item in convolution.items()
        },
        "method_a": {
            "median_chi2_red": float(np.nanmedian(table["fit_chi2_red"])),
            "failed_fits": int(np.sum(~np.asarray(table["fit_success"]))),
            "resolved_in_95pct_of_mc": int(np.sum(table["resolution"] == "resolved")),
            "unresolved": int(np.sum(table["resolution"] == "unresolved")),
            "beam_constrained": int(np.sum(table["beam_constrained"])),
            "median_fit_over_aperture_native": float(np.nanmedian(np.asarray(table["fit_flux"]) / np.asarray(table["apn_flux"]))),
            "fit_models": {str(k): int(v) for k, v in zip(*np.unique(np.asarray(table["fit_model"]), return_counts=True))},
            "size_at_limit": int(np.sum(table["fit_size_at_limit"])),
            "single_component_overrides": int(np.sum(table["single_component"])),
        },
        "extended": {
            "n": int(np.sum(table["source_class"] == "extended")),
            "mask_snr": config.extended.mask_snr,
            "median_mask_area_arcsec2": float(np.nanmedian(table["mask_area"])) if np.any(table["has_mask"]) else None,
        },
        "valid": {method: {label: int(np.sum(table[f"{label}_{method}_ok"])) for label in labels} for method in METHODS},
        "valid_all_four_subbands": {method: int(np.sum(table[f"{method}_n_valid_subbands"] == 4)) for method in METHODS},
        "median_ratio_to_template": {
            label: {m: float(np.nanmedian(np.asarray(table[f"{label}_{m}_flux"]) / np.asarray(table[f"{label}_tmpl_flux"]))) for m in ("ap", "bdsf")}
            for label in labels
        },
        "low_aperture_correction": {label: int(np.sum(np.asarray(table[f"{label}_ap_correction"]) < 0.5)) for label in labels},
        "alpha_four_band": {},
        "injection_test": injection,
        "settings": config.settings(),
    }
    bright = np.asarray(table["snr_peak"]) > 20
    for method in METHODS:
        valid = np.asarray(table[f"{method}_n_valid_subbands"]) == 4
        alpha = np.asarray(table[f"{method}_alpha_all_8p5_11p5"])
        summary["alpha_four_band"][method] = {"all": finite_statistics(alpha[valid]), "snr_gt_20": finite_statistics(alpha[valid & bright])}
    write_json(layout.root / "summary.json", summary)

    g = summary["groups"]
    a = summary["method_a"]
    lines = [
        f"# Stage 02: photometry with crowding control (imaging {config.base.image_version})",
        "",
        f"{len(table)} Stage 01 sources in {g['n_groups']} groups; {g['sources_in_groups_of_2_or_more']} sources share a group "
        f"(largest {g['largest_group']}). Bright sources masked: {g['bright_sources']}; sources within "
        f"{config.crowding.near_bright_radius_arcmin:g}' of one (near_bright_source): {g['near_bright_source']}.",
        "",
        f"Noise autocorrelation (native full band): {noise['fwhm_arcsec'][0]:.2f}\" x {noise['fwhm_arcsec'][1]:.2f}\" "
        f"vs beam {noise['beam_arcsec'][0]:.2f}\" x {noise['beam_arcsec'][1]:.2f}\".",
        "",
        f"Method A: median chi2_red {a['median_chi2_red']:.2f}; failed fits {a['failed_fits']}; resolved (major axis) in >95% of "
        f"Monte Carlo realisations: {a['resolved_in_95pct_of_mc']}; unresolved: {a['unresolved']} (including {a['beam_constrained']} beam constrained); median fit / aperture flux (native) {a['median_fit_over_aperture_native']:.3f}.",
        "",
        "Fit models: " + ", ".join(f"{k} {v}" for k, v in a["fit_models"].items())
        + f"; size at its limit: {a['size_at_limit']}; single-component overrides: {a['single_component_overrides']}.",
        f"Extended sources (visual class): {summary['extended']['n']}, with S/N >= {config.extended.mask_snr:g} masks on the common-beam full band.",
    ]
    carried = {k: v for k, v in summary["source_overrides"].items() if k != "reviewed"}
    if carried:
        lines.append("Source overrides not yet reviewed for these images: " + ", ".join(f"{v} {k}" for k, v in carried.items())
                     + " (see results/decisions_check.md).")
    lines += [
        "",
        "## Valid measurements per band",
        "",
        "| Method | " + " | ".join(labels) + " | all four sub-bands |",
        "|---|" + "---:|" * (len(labels) + 1),
    ]
    for method in METHODS:
        lines.append(f"| {METHODS[method]} | " + " | ".join(str(summary["valid"][method][l]) for l in labels) + f" | {summary['valid_all_four_subbands'][method]} |")
    lines += ["", "## Median ratio to the template fit", "", "| Band | aperture | PyBDSF | aperture correction < 0.5 |", "|---|---:|---:|---:|"]
    for label in labels:
        r = summary["median_ratio_to_template"][label]
        lines.append(f"| {label} | {r['ap']:.3f} | {r['bdsf']:.3f} | {summary['low_aperture_correction'][label]} |")
    lines += ["", "## Four-band spectral index", "", "| Method | N | median | 16th | 84th | S/N>20: N | median |", "|---|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        s = summary["alpha_four_band"][method]
        lines.append(
            f"| {METHODS[method]} | {s['all'].get('count', 0)} | {s['all'].get('median', float('nan')):+.3f} | {s['all'].get('q16', float('nan')):+.3f} | "
            f"{s['all'].get('q84', float('nan')):+.3f} | {s['snr_gt_20'].get('count', 0)} | {s['snr_gt_20'].get('median', float('nan')):+.3f} |"
        )
    if injection:
        lines += ["", f"## Injection-recovery test ({injection['n_injected']} sources, {injection['n_in_pairs']} in pairs 1-2 beams apart)", "",
                  "| Quantity | isolated: median (16-84%) | pairs: median (16-84%) |", "|---|---|---|"]
        for key, label in (("fit_flux_ratio", "method A flux / true"), ("fit_flux_pull", "method A flux pull"),
                           ("apn_flux_ratio", "aperture (native) flux / true"), ("apn_flux_pull", "aperture flux pull"),
                           ("dc_major_diff_arcsec", "deconvolved major axis - true [arcsec]"), ("dc_major_pull", "deconvolved major axis pull"),
                           ("tmpl_band_ratio", "template sub-band flux / true"), ("tmpl_band_pull", "template sub-band pull"),
                           ("ap_band_ratio", "aperture sub-band flux / true"),
                           ("tmpl_alpha_diff", "template alpha - true"), ("tmpl_alpha_pull", "template alpha pull"), ("ap_alpha_diff", "aperture alpha - true")):
            cells = []
            for subset in ("isolated", "pairs"):
                st = injection[subset][key]
                cells.append(f"{st['median']:+.3f} ({st['p16']:+.3f} to {st['p84']:+.3f})" if st["n"] else "-")
            lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
        lines.append("")
        lines.append("A pull is (measured - true) / quoted statistical error; for correct errors its 16-84% range is about -1 to +1.")
    ap = config.aperture
    lines += [
        "",
        f"Aperture radius {ap.radius_fwhm:g} x FWHM at the image's beam (between {ap.min_radius_beams:g} beam and {ap.max_radius_arcsec:g}\"), "
        f"background annulus {ap.annulus_inner:g}-{ap.annulus_outer:g} R with all neighbours masked; aperture corrections from the method A model. "
        "Primary fluxes use the native Gaussian model and signed sub-band templates. "
        "Spectral fits use statistical errors and at least three bands. Relative calibration enters the slope error separately.",
    ]
    (layout.root / "summary.md").write_text("\n".join(lines) + "\n")
    return summary


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def stage_payload(config: PhotometryStageConfig) -> dict:
    stage01_layout = StagePaths.from_root(config.base.results_dir, create=False)
    catalogue = stage01.catalog_paths(stage01_layout, config.base)["catalogue_fits"]
    used = list(source_images(config).values()) + [catalogue, config.base.project_root.parent/"meta/pointings.json"]
    return {
        "settings": config.settings(),
        "stage01_signature": signature_of(stage01.stage_payload(config.base)),
        "inputs": file_fingerprints(used, config.base.project_root),
        "code": code_fingerprint(STAGE02_CODE),
    }


def output_paths(config: PhotometryStageConfig, layout: StagePaths) -> dict[str, Path]:
    tag = f"{config.base.selection_tag}_cb{config.beam_tag}"
    return {
        "fits": layout.catalogs / f"m31_xband_photometry_{tag}.fits",
        "csv": layout.catalogs / f"m31_xband_photometry_{tag}.csv",
        "components": layout.catalogs / f"m31_xband_components_{tag}.fits",
        "groups_json": layout.metadata / "group_fits.json",
        **({"injection": layout.catalogs / "photometry_injection_recovery.fits"} if config.injection_test.get("enabled") else {}),
        "extended_masks": layout.maps / f"extended_source_masks_{tag}.fits",
        "segmentation": layout.maps / f"extended_source_segmentation_{tag}.fits",
        "summary_json": layout.root / "summary.json",
        "summary_md": layout.root / "summary.md",
    }


def run_photometry(config: PhotometryStageConfig, *, project_root: Path, force: bool = False) -> int:
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    status = stage01.stage_status(config.base)
    if status != "current":
        raise RuntimeError(f"Stage 01 is {status}; run --stage detection first.")
    layout = StagePaths.from_root(config.results_dir)
    provenance = layout.metadata / "provenance.json"
    payload = stage_payload(config)
    signature = signature_of(payload)
    outputs = output_paths(config, layout)
    if not force and is_current(provenance, signature, outputs.values()):
        print(f"Stage 02 products are current: {config.base.portable_path(layout.root)} (use --force to rerun)")
        return 0

    stage01_layout = StagePaths.from_root(config.base.results_dir, create=False)
    s1 = stage01.catalog_paths(stage01_layout, config.base)
    catalogue = Table.read(s1["catalogue_fits"])
    gaul = Table.read(s1["gaul_fits"])
    srl = Table.read(s1["srl_fits"])
    print(f"Stage 02: {len(catalogue)} Stage 01 sources; common beam {config.target_major_arcsec:g}\"")
    override_states = [state for _, _, state in match_overrides(catalogue, config)]  # per-source decisions, before the split

    print("Bringing images to the common beam")
    convolution = make_common_beam_images(config, layout)
    run_pybdsf_bands(config, layout, project_root)

    inputs = stage01.input_paths(config.base)
    native = ImageContext.load("native", inputs["full_measurement"], stage01.map_paths(stage01_layout)["rms"])
    maps = common_beam_maps(config, layout)
    bands = {label: ImageContext.load(label, maps[label], band_rms_map(layout, label)) for label in band_labels(config)}
    frequencies = {label: bands[label].frequency_ghz for label in band_labels(config)}

    resid = np.squeeze(fits.getdata(stage01.map_paths(stage01_layout)["gaus_resid"])).astype(float)
    acf = cr.measure_noise_acf(resid, native.matrix)
    acf_shape = cr.shape(acf)
    beam_shape = cr.shape(native.beam_cov)
    noise = {"fwhm_arcsec": list(acf_shape), "beam_arcsec": list(beam_shape),
             "note": "Monte Carlo noise is white noise smoothed so that its autocorrelation equals the measured one."}
    print(f"Noise autocorrelation {acf_shape[0]:.2f}\" x {acf_shape[1]:.2f}\" (beam {beam_shape[0]:.2f}\" x {beam_shape[1]:.2f}\")")
    kernel = cr.noise_kernel_from_acf(acf, native.matrix)

    n_stage01 = len(catalogue)
    catalogue, gaul, srl_masks, single, source_class, positions = split_multi_component(catalogue, gaul, srl, native, config)
    in_cluster = np.asarray(catalogue["n_in_cluster"]) > 1
    print(f"Overrides: {int(single.sum())} single-component, {int(np.sum(source_class == 'extended'))} extended; "
          f"{len(np.unique(np.asarray(catalogue['cluster_id'])[in_cluster]))} multi-component sources split into "
          f"{int(in_cluster.sum())} sources ({n_stage01} -> {len(catalogue)})")
    groups, bright = build_groups(catalogue, config)
    neighbours = neighbour_list(catalogue, srl_masks, bright, config, native.beam_geo, float(np.nanmedian(native.rms)))
    jobs = prepare_method_a(catalogue, gaul, groups, neighbours, native, kernel, config, single, source_class, positions)
    results = run_method_a(jobs, config.workers)
    per_source, components = summarise_method_a(catalogue, groups, jobs, results, native)
    for entry in per_source.values():
        entry["native_beam_cov"] = native.beam_cov

    print("Method B and templates")
    native_meas: dict[int, dict] = {}
    band_meas: dict[str, dict[int, dict]] = {label: {} for label in bands}
    for g in np.unique(groups):
        members = list(np.nonzero(groups == g)[0])
        native_meas.update(measure_group_in_image(members, catalogue, per_source, neighbours, native, config, native=True))
        for label, ctx in bands.items():
            band_meas[label].update(measure_group_in_image(members, catalogue, per_source, neighbours, ctx, config, native=False))

    bdsf = {label: match_pybdsf(catalogue, Table.read(pybdsf_paths(layout, label)["srl"]), config.match_radius_arcsec) for label in bands}
    for match in bdsf.values():  # a band PyBDSF source at a split component may be the whole cluster
        for key in ("total", "e_total"):
            match[key] = np.where(in_cluster, np.nan, match[key])
    print("S/N masks of extended sources")
    masks, mask_hdus, segmentation = extended_masks(catalogue, per_source, source_class, neighbours, bands["fullband"], native, acf, config)
    layout.maps.mkdir(parents=True, exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(), *mask_hdus]).writeto(outputs["extended_masks"], overwrite=True)
    seg_header = bands["fullband"].wcs.to_header()
    seg_header["COMMENT"] = "Extended-source S/N masks: value = catalogue row + 1 (Stage 01 order), 0 = none."
    fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(segmentation, header=seg_header, compression_type="RICE_1")]).writeto(outputs["segmentation"], overwrite=True)
    table = assemble(config, catalogue, groups, bright, per_source, native_meas, band_meas, bdsf, frequencies, single, source_class, masks)
    table.write(outputs["fits"], overwrite=True)
    table.write(outputs["csv"], overwrite=True)
    if len(components):
        components["Name"] = catalogue["Name"][np.asarray(components["Source_index"])]
        components.write(outputs["components"], overwrite=True)
    group_record = {
        int(job.group): cr.jsonable({
            "members": [str(catalogue["Name"][m]) for m in sorted({c.source for c in job.components})],
            "n_components": len(results[job.group].components or job.components),
            "roles": results[job.group].roles,
            "decomposition": {str(catalogue["Name"][m]): v for m, v in results[job.group].choice.items()},
            "fit_radius_arcsec": float(np.max(np.hypot(job.cut.E, job.cut.N)[job.fit_mask])) if job.fit_mask.any() else None,
            "n_pix": results[job.group].n_pix,
            "rms": job.rms,
            "residual_rms": results[job.group].residual_rms,
            "chi2_red": results[job.group].chi2_red,
            "plane": results[job.group].plane,
            "best_parameters": results[job.group].params,
            "success": results[job.group].success,
            "message": results[job.group].message,
        })
        for job in jobs
    }
    write_json(outputs["groups_json"], group_record)
    injection_summary = None
    if config.injection_test.get("enabled"):
        import sys

        from .photometry_injection import run_injection_test

        print("Injection-recovery test of the photometry")
        injection_table, injection_summary = run_injection_test(sys.modules[__name__], config, native, bands, kernel, srl, config.injection_test)
        injection_table.write(outputs["injection"], overwrite=True)
        write_json(layout.metadata / "photometry_injection_summary.json", injection_summary)

    figures = plot_method_comparison(config, table, layout) + plot_alpha(config, table, layout)
    figures.append(write_qa_pages(config, table, catalogue, groups, jobs, results, native_meas, layout, masks))
    write_json(layout.metadata / "effective_config.json", {"base_config": config.base.portable_path(config.base.source_path), **config.settings()})
    summarise(config, table, convolution, noise, layout, injection_summary, override_states)
    write_provenance(provenance, stage=STAGE, payload=payload, signature=signature, outputs=list(outputs.values()) + figures,
                     relative_to=config.base.project_root, started_utc=started)
    print(outputs["summary_md"].read_text())
    return 0


def stage_status(config: PhotometryStageConfig) -> str:
    layout = StagePaths.from_root(config.results_dir, create=False)
    provenance = layout.metadata / "provenance.json"
    if not provenance.exists():
        return "not run"
    if stage01.stage_status(config.base) != "current":
        return "stale (Stage 01 changed)"
    try:
        current = is_current(provenance, signature_of(stage_payload(config)), output_paths(config, layout).values())
    except FileNotFoundError:
        return "stale (Stage 01 catalogue missing)"
    return "current" if current else "stale (inputs, settings or products changed)"
