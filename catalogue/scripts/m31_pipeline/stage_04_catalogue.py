#!/usr/bin/env python3
"""Stage 04: size classification and the final source catalogue.

Every catalogue source gets a size class from its Stage 02 joint Gaussian fit
(method A), with the rules agreed with the user on 2026-11-05:

- **resolved**: observed (not deconvolved) FWHM major axis at least
  ``resolved_beams`` times the restoring-beam major axis.  For a source fitted
  with several Gaussians the observed size is the largest extent of all its
  half-maximum ellipses together; for a core + diffuse source it is the
  observed FWHM of the diffuse component.
- **point**: a single compact Gaussian whose fitted area (major x minor),
  divided by the beam area, is no larger than the 95th percentile of the same
  ratio for injected point sources of the same S/N (the *envelope*: a fitted
  curve, floored at the percentile of the bright injections, user 2026-11-05).
- **marginally resolved**: everything else.

The envelope is measured, not assumed.  The point sources of Stage 03 that
passed the catalogue selection are injected again, at the same positions and
peaks, into the native full-band image and measured with exactly the Stage 02
fit, Gaussian decomposition included.  Noise in this mosaic is correlated on
scales larger than the beam, so fitted sizes of true point sources scatter
above the beam; the envelope accounts for that.

Morphology flags are kept beside the size class: ``extended`` (visual class,
with S/N mask), ``in_cluster`` (a component of a split multi-component
source), ``core_diffuse`` and
``near_bright_source``.  The release catalogue carries units and a
description for every column; per-source diagnostic figures are made by
:mod:`stage_04_diagnostics`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table, vstack
from scipy.optimize import curve_fit

from . import crowded as cr
from . import stage_01_detection as stage01
from . import stage_02_photometry as stage02
from . import stage_03_completeness as stage03
from .common import (
    STAGE02_CODE,
    StagePaths,
    as_float_array,
    code_fingerprint,
    file_fingerprints,
    is_current,
    signature_of,
    write_json,
    write_provenance,
)

STAGE = "stage_04_catalogue"
STAGE04_CODE = STAGE02_CODE + ("stage_03_completeness", "stage_04_catalogue", "stage_04_diagnostics")
SIZE_CLASSES = ("point", "marginally resolved", "resolved")


@dataclass(frozen=True)
class CatalogueStageConfig:
    photometry: Any  # stage_02_photometry.PhotometryStageConfig
    completeness: Any  # stage_03_completeness.CompletenessConfig
    results_dir: Path
    resolved_beams: float
    envelope_percentile: float
    envelope_snr_bin_edges: tuple[float, ...]
    envelope_min_per_bin: int
    envelope_floor_snr_min: float
    envelope_n_monte_carlo: int
    diagnostics: dict
    workers: int
    source_path: Path

    @property
    def base(self):
        return self.photometry.base

    def settings(self) -> dict:
        values = json.loads(self.source_path.read_text())
        values.pop("results_dir", None)
        values.pop("workers", None)
        return values


def load_catalogue_config(path: Path, *, project_root: Path, results_dir: Path | None = None) -> CatalogueStageConfig:
    path = Path(path).resolve()
    values = json.loads(path.read_text())
    photometry = stage02.load_photometry_config(project_root / values["photometry_config"], project_root=project_root)
    completeness = stage03.load_completeness_config(project_root / values["completeness_config"], project_root=project_root)
    cls = values["classification"]
    edges = tuple(float(v) for v in cls["envelope_snr_bin_edges"])
    if len(edges) < 2 or any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError("classification.envelope_snr_bin_edges must be increasing")
    return CatalogueStageConfig(
        photometry=photometry,
        completeness=completeness,
        results_dir=Path(results_dir or project_root / values["results_dir"]).resolve(),
        resolved_beams=float(cls["resolved_beams"]),
        envelope_percentile=float(cls["envelope_percentile"]),
        envelope_snr_bin_edges=edges,
        envelope_min_per_bin=int(cls["envelope_min_per_bin"]),
        envelope_floor_snr_min=float(cls["envelope_floor_snr_min"]),
        envelope_n_monte_carlo=int(values["envelope_injection"]["n_monte_carlo"]),
        diagnostics=dict(values["diagnostics"]),
        workers=max(1, int(values.get("workers", 1))),
        source_path=path,
    )


# ---------------------------------------------------------------------------
# Shared Stage 02 set-up
# ---------------------------------------------------------------------------


@dataclass
class FitContext:
    """The Stage 01 lists, native image and noise kernel that method A uses."""

    catalogue: Table
    gaul: Table
    srl: Table
    native: Any  # stage_02_photometry.ImageContext
    kernel: np.ndarray
    acf: np.ndarray


def fit_context(config: CatalogueStageConfig) -> FitContext:
    phot = config.photometry
    s1_layout = StagePaths.from_root(phot.base.results_dir, create=False)
    s1 = stage01.catalog_paths(s1_layout, phot.base)
    inputs = stage01.input_paths(phot.base)
    native = stage02.ImageContext.load("native", inputs["full_measurement"], stage01.map_paths(s1_layout)["rms"])
    resid = np.squeeze(fits.getdata(stage01.map_paths(s1_layout)["gaus_resid"])).astype(float)
    acf = cr.measure_noise_acf(resid, native.matrix)
    return FitContext(
        catalogue=Table.read(s1["catalogue_fits"]),
        gaul=Table.read(s1["gaul_fits"]),
        srl=Table.read(s1["srl_fits"]),
        native=native,
        kernel=cr.noise_kernel_from_acf(acf, native.matrix),
        acf=acf,
    )


def without_monte_carlo(config: CatalogueStageConfig, n_monte_carlo: int = 0):
    """The Stage 02 configuration with the Monte Carlo refits switched off
    (best-fit parameters do not depend on them) and this stage's workers."""
    phot = config.photometry
    return replace(phot, gaussian_fit=replace(phot.gaussian_fit, n_monte_carlo=n_monte_carlo), workers=config.workers)


# ---------------------------------------------------------------------------
# Envelope of injected point sources
# ---------------------------------------------------------------------------


def _injected_points(config: CatalogueStageConfig) -> Table:
    """Stage 03 point sources that passed the catalogue selection."""
    layout = StagePaths.from_root(config.completeness.results_dir, create=False)
    matched = Table.read(layout.catalogs / "injected_recovered.fits")
    keep = (np.asarray(matched["fwhm_intrinsic_arcsec"]) == 0) & np.asarray(matched["in_catalog"], dtype=bool)
    return matched[keep]


def measure_point_injections(config: CatalogueStageConfig, ctx: FitContext) -> Table:
    """Inject the Stage 03 point sources again and fit them with method A."""
    cfg = without_monte_carlo(config, config.envelope_n_monte_carlo)
    points = _injected_points(config)
    s3_layout = StagePaths.from_root(config.completeness.results_dir, create=False)
    native = ctx.native
    median_rms = float(np.nanmedian(native.rms))
    rows = []
    for realization in np.unique(points["realization"]):
        sel = points[points["realization"] == realization]
        srl = Table.read(stage03._realization_paths(s3_layout, int(realization))["srl"])
        srl_coords = SkyCoord(srl["RA"], srl["DEC"], unit="deg")
        true_coords = SkyCoord(sel["RA"], sel["DEC"], unit="deg")
        index, separation, _ = true_coords.match_to_catalog_sky(srl_coords)
        found = srl[index]

        data = native.data.copy()
        for coord, peak in zip(true_coords, as_float_array(sel["peak_inj_Jybeam"])):
            cut = native.cutout(coord, 4 * cr.shape(native.beam_cov)[0] + 5)
            e, n = native.offsets(cut, coord)
            model = cr.gaussian(cut.E, cut.N, float(peak), float(e[0]), float(n[0]), native.beam_cov)
            data[cut.y0 : cut.y0 + model.shape[0], cut.x0 : cut.x0 + model.shape[1]] += model
        injected = replace(native, data=data)

        # The catalogue and Gaussian list as Stage 01 would give them.
        catalogue = Table()
        catalogue["Name"] = [f"INJ r{int(realization):03d} {int(i):03d}" for i in sel["inj_id"]]
        catalogue["Source_id"] = np.arange(len(sel))
        catalogue["Isl_id"] = np.arange(len(sel))
        for column in ("RA", "DEC", "Peak_flux", "E_Peak_flux", "Total_flux", "PA"):
            catalogue[column] = as_float_array(found[column])
        for column in ("Maj", "Min", "DC_Maj"):
            catalogue[column] = as_float_array(found[column]) * 3600.0
        catalogue["S_Code"] = np.char.strip(np.asarray(found["S_Code"], dtype=str))
        catalogue["snr_peak"] = as_float_array(found["Peak_flux"]) / as_float_array(found["E_Peak_flux"])
        catalogue["pb_response"] = as_float_array(sel["pb"])
        gaul = Table()
        gaul["Source_id"] = catalogue["Source_id"]
        for column in ("RA", "DEC", "Peak_flux", "Maj", "Min", "PA"):
            gaul[column] = as_float_array(found[column])

        groups, bright = stage02.build_groups(catalogue, cfg)
        neighbours = stage02.neighbour_list(catalogue, ctx.srl, bright, cfg, native.beam_geo, median_rms)
        jobs = stage02.prepare_method_a(catalogue, gaul, groups, neighbours, injected, ctx.kernel, cfg)
        results = stage02.run_method_a(jobs, cfg.workers)
        per_source, _ = stage02.summarise_method_a(catalogue, groups, jobs, results, injected)

        out = Table()
        out["realization"] = np.full(len(sel), int(realization), dtype=np.int32)
        out["inj_id"] = sel["inj_id"]
        out["RA"] = sel["RA"]
        out["DEC"] = sel["DEC"]
        out["peak_inj_Jybeam"] = sel["peak_inj_Jybeam"]
        out["snr_inj"] = sel["snr_inj"]
        out["snr_peak"] = catalogue["snr_peak"]
        out["match_sep_arcsec"] = separation.arcsec
        out["fit_fwhm_major"] = [per_source[i]["best"]["fwhm_major"] for i in range(len(sel))]
        out["fit_fwhm_minor"] = [per_source[i]["best"]["fwhm_minor"] for i in range(len(sel))]
        out["fit_flux"] = [per_source[i]["best"]["flux"] for i in range(len(sel))]
        n_diffuse = np.zeros(len(sel), dtype=np.int16)
        for job in jobs:
            res = results[job.group]
            for comp, role in zip(res.components or job.components, res.roles or []):
                if role == "diffuse":
                    n_diffuse[comp.source] += 1
        out["n_diffuse"] = n_diffuse
        rows.append(out)
        print(f"  envelope: realization {int(realization):03d}, {len(sel)} point sources", flush=True)
    table = vstack(rows)
    bmaj, bmin, _ = cr.shape(native.beam_cov)
    table["area_ratio"] = as_float_array(table["fit_fwhm_major"]) * as_float_array(table["fit_fwhm_minor"]) / (bmaj * bmin)
    table["flux_ratio"] = as_float_array(table["fit_flux"]) / as_float_array(table["peak_inj_Jybeam"])
    return table


def _envelope_model(snr, a, b):
    return 1.0 + a * np.power(snr, -b)


def fit_envelope(config: CatalogueStageConfig, injections: Table) -> dict[str, Any]:
    """Binned percentile of the area ratio against S/N and a smooth fit 1 + a S/N^-b."""
    snr = as_float_array(injections["snr_peak"])
    ratio = as_float_array(injections["area_ratio"])
    good = np.isfinite(snr) & np.isfinite(ratio)
    edges = np.asarray(config.envelope_snr_bin_edges)
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = good & (snr >= lo) & (snr < hi)
        n = int(sel.sum())
        bins.append({
            "snr_lo": float(lo), "snr_hi": float(hi), "n": n,
            "snr_median": float(np.median(snr[sel])) if n else math.nan,
            "ratio_median": float(np.median(ratio[sel])) if n else math.nan,
            "ratio_percentile": float(np.percentile(ratio[sel], config.envelope_percentile)) if n else math.nan,
        })
    use = [b for b in bins if b["n"] >= config.envelope_min_per_bin]
    if len(use) < 2:
        raise RuntimeError("Too few injected point sources per S/N bin to fit the envelope")
    x = np.array([b["snr_median"] for b in use])
    y = np.array([b["ratio_percentile"] for b in use])
    (a, b), cov = curve_fit(_envelope_model, x, y, p0=(5.0, 1.0), bounds=([0, 0], [1e4, 5]), maxfev=20000)
    # The curve tends to 1 at high S/N, below what bright injected point sources
    # reach (pixelisation and the fit itself leave a small excess), so it is not
    # used below the same percentile of the injections above the floor S/N.
    bright = good & (snr >= config.envelope_floor_snr_min)
    if bright.sum() < config.envelope_min_per_bin:
        raise RuntimeError("Too few bright injected point sources for the envelope floor")
    floor = float(np.percentile(ratio[bright], config.envelope_percentile))
    return {
        "percentile": config.envelope_percentile,
        "model": "ratio = max(1 + a * snr**(-b), floor)",
        "floor": floor,
        "floor_snr_min": config.envelope_floor_snr_min,
        "n_floor": int(bright.sum()),
        "a": float(a),
        "b": float(b),
        "a_err": float(math.sqrt(cov[0, 0])),
        "b_err": float(math.sqrt(cov[1, 1])),
        "snr_range_injected": [float(np.nanmin(snr[good])), float(np.nanmax(snr[good]))],
        "n_points": int(good.sum()),
        "n_with_diffuse": int(np.sum(as_float_array(injections["n_diffuse"]) > 0)),
        "bins": bins,
    }


def envelope(snr: np.ndarray, env: dict) -> np.ndarray:
    return np.maximum(_envelope_model(np.asarray(snr, float), env["a"], env["b"]), env["floor"])


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def ellipse_points(e0: float, n0: float, major: float, minor: float, pa_deg: float, n: int = 90) -> np.ndarray:
    """Points on a half-maximum ellipse (FWHM axes), offsets in arcsec east / north."""
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    pa = math.radians(pa_deg)
    u = np.array([math.sin(pa), math.cos(pa)])
    v = np.array([math.cos(pa), -math.sin(pa)])
    return np.array([e0, n0]) + np.outer(0.5 * major * np.cos(t), u) + np.outer(0.5 * minor * np.sin(t), v)


def combined_extent(components: Table, ra0: float, dec0: float) -> float:
    """Largest distance between the outer edges of a source's half-maximum ellipses."""
    cosd = math.cos(math.radians(dec0))
    points = np.vstack([
        ellipse_points((float(c["RA"]) - ra0) * cosd * 3600.0, (float(c["DEC"]) - dec0) * 3600.0,
                       float(c["fwhm_major"]), float(c["fwhm_minor"]), float(c["fwhm_pa"]))
        for c in components
    ])
    from scipy.spatial.distance import pdist

    return float(np.max(pdist(points)))


def classify(config: CatalogueStageConfig, table: Table, components: Table, env: dict, beam: tuple[float, float]) -> Table:
    """Size class, the size it is based on, and the morphology flags."""
    bmaj, bmin = beam
    limit = config.resolved_beams * bmaj
    n = len(table)
    n_comp = np.asarray(table["n_components"], int)
    has_diffuse = np.asarray(table["has_diffuse"], bool)
    fmaj = as_float_array(table["fit_fwhm_major"])
    fmin = as_float_array(table["fit_fwhm_minor"])
    snr = as_float_array(table["snr_peak"])
    out = Table()
    out["Name"] = table["Name"]
    size = np.full(n, np.nan)
    basis = np.full(n, "", dtype="<U24")
    comp_names = np.char.strip(np.asarray(components["Name"]).astype(str))
    comp_roles = np.char.strip(np.asarray(components["role"]).astype(str))
    names = np.char.strip(np.asarray(table["Name"]).astype(str))
    for i in range(n):
        if has_diffuse[i]:
            size[i], basis[i] = float(table["diffuse_fit_fwhm_major"][i]), "diffuse component"
        elif n_comp[i] >= 2:
            mine = components[(comp_names == names[i]) & (comp_roles != "diffuse")]
            if len(mine) < 2:
                raise RuntimeError(f"{names[i]}: {len(mine)} components found for a {n_comp[i]}-component source")
            size[i], basis[i] = combined_extent(mine, float(table["RA"][i]), float(table["DEC"][i])), "all components"
        else:
            size[i], basis[i] = fmaj[i], "single Gaussian"
    ratio = fmaj * fmin / (bmaj * bmin)
    env_at = envelope(snr, env)
    single = (n_comp == 1) & ~has_diffuse
    size_class = np.where(size >= limit, "resolved", np.where(single & (ratio <= env_at), "point", "marginally resolved"))
    out["size_class"] = size_class.astype("<U20")
    out["size_obs_arcsec"] = size
    out["size_obs_basis"] = basis
    out["size_obs_beams"] = size / bmaj
    out["area_ratio"] = np.where(single, ratio, np.nan)
    out["area_ratio_point_limit"] = np.where(single, env_at, np.nan)
    out["morph_extended"] = np.char.strip(np.asarray(table["source_class"]).astype(str)) == "extended"
    in_cluster = (np.asarray(table["n_in_cluster"]) > 1) if "n_in_cluster" in table.colnames else n_comp >= 2
    out["in_cluster"] = in_cluster
    out["cluster_name"] = table["cluster_name"] if "cluster_name" in table.colnames else table["Name"]
    out["n_in_cluster"] = table["n_in_cluster"] if "n_in_cluster" in table.colnames else np.ones(n, dtype=np.int16)
    # Observed extent of each cluster: its members' half-maximum ellipses together.
    extent = np.full(n, np.nan)
    if in_cluster.any():
        cid = np.asarray(table["cluster_id"])
        for c in np.unique(cid[in_cluster]):
            members = np.nonzero(cid == c)[0]
            ellipses = Table({"RA": table["RA"][members], "DEC": table["DEC"][members], "fwhm_major": fmaj[members],
                              "fwhm_minor": fmin[members], "fwhm_pa": as_float_array(table["fit_fwhm_pa"])[members]})
            extent[members] = combined_extent(ellipses, float(np.mean(table["RA"][members])), float(np.mean(table["DEC"][members])))
    out["cluster_extent_arcsec"] = extent
    out["flag_below_snr_cut"] = in_cluster & (snr <= config.base.catalog_selection.peak_snr_min)
    out["morph_core_diffuse"] = has_diffuse
    out["near_bright_source"] = np.asarray(table["near_bright_source"], bool)
    return out


# ---------------------------------------------------------------------------
# Release catalogue
# ---------------------------------------------------------------------------

BANDS = ("fullband", "spw1", "spw2", "spw3", "spw4")

# (output name, source column or None if from the classification, unit, description)
RELEASE_COLUMNS: list[tuple[str, str | None, str | None, str]] = [
    ("Name", "Name", None, "Source name, M31X Jhhmmss.ss+ddmmss.s (J2000) from the PyBDSF position"),
    ("RA", "RA", "deg", "Right ascension (J2000), method A fit (flux-weighted centroid of the components)"),
    ("DEC", "DEC", "deg", "Declination (J2000), method A fit"),
    ("E_RA", "E_RA", "arcsec", "Uncertainty of RA (Monte Carlo)"),
    ("E_DEC", "E_DEC", "arcsec", "Uncertainty of DEC (Monte Carlo)"),
    ("size_class", None, None, "Size class: point, marginally resolved or resolved (see Catalogue methods, Stage 04)"),
    ("size_obs_arcsec", None, "arcsec", "Observed (not deconvolved) size used for the class: FWHM major axis, the extent of all components, or the diffuse component's FWHM"),
    ("size_obs_basis", None, None, "What size_obs_arcsec measures: single Gaussian, all components or diffuse component"),
    ("area_ratio", None, None, "Single Gaussians: fitted (major x minor) / beam (major x minor)"),
    ("area_ratio_point_limit", None, None, "Point-source limit of area_ratio at this S/N: 95% of injected point sources of this S/N have a smaller ratio"),
    ("morph_extended", None, None, "Visually classed extended source (Stage 02 override), with an S/N >= 3 mask"),
    ("in_cluster", None, None, "Component of a Stage 01 source that was fitted with several Gaussians and split into one source per component"),
    ("cluster_name", None, None, "Name of the Stage 01 source the component belongs to (its own name for sources that were not split)"),
    ("n_in_cluster", None, None, "Number of sources in the cluster (1 for sources that were not split)"),
    ("cluster_extent_arcsec", None, "arcsec", "Cluster members: observed extent of all members' half-maximum ellipses together"),
    ("flag_below_snr_cut", None, None, "Cluster member whose own S/N is not above the catalogue cut (kept as part of a detected source)"),
    ("morph_core_diffuse", None, None, "Fitted as a compact core plus a diffuse Gaussian"),
    ("near_bright_source", "near_bright_source", None, "Within 4.5 arcmin of a source with peak > 10 mJy/beam (S20, A): lower reliability"),
    ("sep_bright_arcmin", "sep_bright_arcmin", "arcmin", "Distance to the nearest bright source (other than itself)"),
    ("snr_peak", "snr_peak", None, "PyBDSF fitted peak / its error (the catalogue S/N)"),
    ("selection", "selection", None, "How the source entered the catalogue: snr (peak S/N > 5) or visual (added after inspection)"),
    ("pb_response", "pb_response", None, "Mosaic primary-beam response at the position"),
    ("edge_fraction", "edge_fraction", None, "Fraction of the surrounding circle (radius max(FWHM, 2 beams)) outside the mosaic"),
    ("n_components", "n_components", None, "Number of Gaussian components (diffuse component not counted)"),
    ("fit_model", "fit_model", None, "Method A model: single, compact, compact+diffuse, pybdsf components or given components"),
    ("fit_fwhm_major", "fit_fwhm_major", "arcsec", "Observed FWHM major axis (second moment of all components)"),
    ("fit_fwhm_minor", "fit_fwhm_minor", "arcsec", "Observed FWHM minor axis"),
    ("fit_fwhm_pa", "fit_fwhm_pa", "deg", "Position angle of the observed major axis, east of north"),
    ("dc_major", "fit_dc_major", "arcsec", "Deconvolved FWHM major axis"),
    ("E_dc_major", "fit_dc_major_err", "arcsec", "Uncertainty of dc_major (Monte Carlo)"),
    ("dc_minor", "fit_dc_minor", "arcsec", "Deconvolved FWHM minor axis"),
    ("E_dc_minor", "fit_dc_minor_err", "arcsec", "Uncertainty of dc_minor (Monte Carlo)"),
    ("dc_pa", "fit_dc_pa", "deg", "Position angle of the deconvolved major axis"),
    ("fit_size_at_limit", "fit_size_at_limit", None, "The fitted size reached its upper bound: size and flux less reliable"),
    ("fit_chi2_red", "fit_chi2_red", None, "Reduced chi-square of the method A group fit"),
    ("group_id", "group_id", None, "Fit group (sources fitted together)"),
    ("group_size", "group_size", None, "Number of sources in the group"),
]
for _band, _nu in zip(BANDS, ("10.0", "8.5", "9.5", "10.5", "11.5")):
    RELEASE_COLUMNS += [
        (f"nu_{_band}", f"nu_{_band}", "GHz", f"Frequency of the {_band} image"),
        (f"S_{_band}", f"{_band}_adopt_flux", "mJy", f"Adopted flux density, {_band} (midpoint of the methods; see Catalogue methods)"),
        (f"E_S_{_band}", f"{_band}_adopt_err", "mJy", f"Uncertainty of S_{_band}, incl. 5% flux-scale error and half the method range"),
        (f"S_{_band}_lo", f"{_band}_methods_lo", "mJy", f"Lowest method flux density, {_band}"),
        (f"S_{_band}_hi", f"{_band}_methods_hi", "mJy", f"Highest method flux density, {_band}"),
    ]
RELEASE_COLUMNS += [
    ("S_fit_native", "fit_flux", "mJy", "Method A flux density, native full-band beam"),
    ("E_S_fit_native", "fit_flux_err", "mJy", "Uncertainty of S_fit_native (Monte Carlo)"),
    ("alpha", "adopt_alpha_all_8p5_11p5", None, "Spectral index (S ~ nu^alpha) from the four sub-bands, adopted fluxes"),
    ("E_alpha", "adopt_E_alpha_all_8p5_11p5", None, "Uncertainty of alpha"),
    ("alpha_chi2_red", "adopt_chi2red_alpha_all_8p5_11p5", None, "Reduced chi-square of the power-law fit"),
    ("n_subbands", "adopt_n_valid_subbands", None, "Number of sub-bands with a valid adopted flux"),
    ("excess_11p5_sigma", "adopt_excess_11p5_sigma", None, "11.5 GHz flux above the 8.5-10.5 GHz power law, in sigma"),
    ("flag_11p5_upturn", "adopt_passes_upturn_level_1", None, "Spectrum turns up at 11.5 GHz (level 1)"),
    ("flag_AME_candidate", "adopt_AME_candidate", None, "Candidate for anomalous microwave emission (rising spectrum)"),
    ("S_diffuse", "diffuse_fit_flux", "mJy", "Core+diffuse sources: flux density of the diffuse component (native)"),
    ("diffuse_fwhm_major", "diffuse_fit_fwhm_major", "arcsec", "Core+diffuse sources: observed FWHM major axis of the diffuse component"),
    ("S_mask", "mask_flux", "mJy", "Extended sources: flux density inside the S/N >= 3 mask (common-beam full band)"),
    ("mask_area", "mask_area", "arcsec2", "Extended sources: area of the S/N >= 3 mask"),
]
MJY_COLUMNS = {name for name, _, unit, _ in RELEASE_COLUMNS if unit == "mJy"}


def release_catalogue(table: Table, classes: Table) -> Table:
    out = Table()
    for name, source, unit, description in RELEASE_COLUMNS:
        column = classes[name] if source is None else table[source]
        values = np.asarray(column)
        if name in MJY_COLUMNS:
            values = as_float_array(column) * 1e3
        out[name] = values
        if unit:
            out[name].unit = unit
        out[name].description = description
    return out


def write_release(table: Table, fits_path: Path, csv_path: Path, md_path: Path) -> None:
    """FITS with TCOMMn descriptions and units, CSV, and a Markdown column list."""
    table.write(fits_path, overwrite=True)
    with fits.open(fits_path, mode="update") as hdul:
        header = hdul[1].header
        for k, column in enumerate(table.columns.values(), start=1):
            header[f"TCOMM{k}"] = column.description[:68]
        header["EXTNAME"] = "CATALOGUE"
        header["ORIGIN"] = "M31 JVLA X-band 25A-196 catalogue pipeline, Stage 04"
    table.write(csv_path, overwrite=True)
    lines = ["# M31 X-band source catalogue: columns", "", "| # | Column | Unit | Description |", "|---:|---|---|---|"]
    for k, column in enumerate(table.columns.values(), start=1):
        lines.append(f"| {k} | `{column.name}` | {column.unit or ''} | {column.description} |")
    md_path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Figures and summary
# ---------------------------------------------------------------------------


def plot_envelope(config, injections: Table, env: dict, classes: Table, table: Table, figures: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.scatter(injections["snr_peak"], injections["area_ratio"], s=5, color="0.7", alpha=0.6, label="injected point sources")
    bins = [b for b in env["bins"] if b["n"] >= config.envelope_min_per_bin]
    ax.plot([b["snr_median"] for b in bins], [b["ratio_percentile"] for b in bins], "ks", ms=4,
            label=f"{env['percentile']:g} % of injected point sources lie below (per S/N bin)")
    grid = np.logspace(np.log10(4.5), np.log10(max(600, float(np.nanmax(table["snr_peak"])))), 200)
    ax.plot(grid, envelope(grid, env), "k-", lw=1.2,
            label=f"point-source limit (curve, not below {env['floor']:.3f})")
    single = np.isfinite(as_float_array(classes["area_ratio"]))
    styles = {"point": ("C0", "o"), "marginally resolved": ("C1", "D"), "resolved": ("C3", "^")}
    for name, (colour, marker) in styles.items():
        sel = single & (np.asarray(classes["size_class"]) == name)
        ax.scatter(np.asarray(table["snr_peak"])[sel], np.asarray(classes["area_ratio"])[sel], s=18, color=colour,
                   marker=marker, edgecolor="k", lw=0.3, label=f"one-Gaussian sources: {name} ({int(sel.sum())})", zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("PyBDSF fitted peak S/N")
    ax.set_ylabel("fitted area / beam area (method A)")
    ax.set_title("Point-source limit: below the line, a source looks like a point source", fontsize=10)
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    out = []
    for suffix in ("png", "pdf"):
        path = figures / f"point_envelope.{suffix}"
        fig.savefig(path, dpi=200)
        out.append(path)
    plt.close(fig)
    return out


def plot_sizes(config, classes: Table, beam_major: float, figures: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    edges = np.logspace(np.log10(2.5), np.log10(80), 30)
    for name, colour in (("point", "C0"), ("marginally resolved", "C1"), ("resolved", "C3")):
        sel = np.asarray(classes["size_class"]) == name
        ax.hist(as_float_array(classes["size_obs_arcsec"])[sel], bins=edges, color=colour, alpha=0.7, label=f"{name} ({int(sel.sum())})")
    ax.axvline(config.resolved_beams * beam_major, color="k", ls="--", lw=1, label=f"{config.resolved_beams:g} × beam major")
    ax.set_xscale("log")
    ax.set_xlabel("observed size [arcsec]")
    ax.set_ylabel("sources")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = []
    for suffix in ("png", "pdf"):
        path = figures / f"size_classes.{suffix}"
        fig.savefig(path, dpi=200)
        out.append(path)
    plt.close(fig)
    return out


def summary(config, classes: Table, env: dict, beam: tuple[float, float], verification: dict, layout: StagePaths) -> dict:
    size = np.asarray(classes["size_class"])
    flags = {name: int(np.sum(classes[name])) for name in ("morph_extended", "in_cluster", "morph_core_diffuse", "near_bright_source")}
    cross = {}
    for flag in ("morph_extended", "in_cluster", "morph_core_diffuse", "near_bright_source"):
        sel = np.asarray(classes[flag], bool)
        cross[flag] = {name: int(np.sum(sel & (size == name))) for name in SIZE_CLASSES}
    large = classes[(size == "resolved") & ~np.asarray(classes["morph_extended"], bool)]
    result = {
        "stage_id": STAGE,
        "image_version": config.base.image_version,
        "release_catalogue": f"catalogs/{catalogue_stem(config)}",
        "n_sources": len(classes),
        "beam_arcsec": list(beam),
        "resolved_limit_arcsec": config.resolved_beams * beam[0],
        "size_classes": {name: int(np.sum(size == name)) for name in SIZE_CLASSES},
        "morphology_flags": flags,
        "size_class_by_flag": cross,
        "envelope": {k: v for k, v in env.items() if k != "bins"},
        "envelope_bins": env["bins"],
        "resolved_not_visually_extended": [
            {"Name": str(r["Name"]), "size_obs_arcsec": float(r["size_obs_arcsec"]), "basis": str(r["size_obs_basis"])} for r in large
        ],
        "extended_not_resolved": [
            {"Name": str(r["Name"]), "size_obs_arcsec": float(r["size_obs_arcsec"]), "size_class": str(r["size_class"])}
            for r in classes[np.asarray(classes["morph_extended"], bool) & (size != "resolved")]
        ],
        "refit_check": verification,
    }
    write_json(layout.root / "summary.json", result)
    lines = [
        "# Stage 04: size classes and the final catalogue",
        "",
        f"{len(classes)} sources. Beam {beam[0]:.2f}\" x {beam[1]:.2f}\"; resolved: observed size >= "
        f"{config.resolved_beams:g} x {beam[0]:.2f}\" = {config.resolved_beams * beam[0]:.1f}\".",
        "",
        "| Size class | Sources | extended | cluster member | core+diffuse | near bright source |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in SIZE_CLASSES:
        lines.append(f"| {name} | {result['size_classes'][name]} | " + " | ".join(
            str(cross[f][name]) for f in ("morph_extended", "in_cluster", "morph_core_diffuse", "near_bright_source")) + " |")
    lines.append(f"| all | {len(classes)} | " + " | ".join(str(flags[f]) for f in ("morph_extended", "in_cluster", "morph_core_diffuse", "near_bright_source")) + " |")
    lines += [
        "",
        f"Point-source limit ({env['percentile']:g}th percentile of fitted area / beam area for {env['n_points']} injected point "
        f"sources, S/N {env['snr_range_injected'][0]:.1f}-{env['snr_range_injected'][1]:.1f}): "
        f"max(1 + {env['a']:.2f} S/N^-{env['b']:.2f}, {env['floor']:.3f}), the floor being the same percentile for the "
        f"{env['n_floor']} injected point sources above S/N {env['floor_snr_min']:g}; at S/N 5, 10, 30, 100: "
        + ", ".join(f"{envelope(np.array([s]), env)[0]:.2f}" for s in (5, 10, 30, 100))
        + f". {env['n_with_diffuse']} injected point sources were fitted as core + diffuse.",
        "",
        "| S/N bin | N | median ratio | percentile |",
        "|---|---:|---:|---:|",
    ]
    for b in env["bins"]:
        lines.append(f"| {b['snr_lo']:g}-{b['snr_hi']:g} | {b['n']} | {b['ratio_median']:.2f} | {b['ratio_percentile']:.2f} |")
    lines += ["", "Resolved but not visually classed extended:", ""]
    lines += [f"- {r['Name']}: {r['size_obs_arcsec']:.1f}\" ({r['basis']})" for r in result["resolved_not_visually_extended"]] or ["- none"]
    lines += ["", "Visually extended but not resolved by size:", ""]
    lines += [f"- {r['Name']}: {r['size_obs_arcsec']:.1f}\" ({r['size_class']})" for r in result["extended_not_resolved"]] or ["- none"]
    lines += ["", f"Method A refit for the figures: {verification['n_groups']} groups, largest parameter difference to Stage 02 "
              f"{verification['max_abs_diff']:.2e} (relative {verification['max_rel_diff']:.2e})."]
    (layout.root / "summary.md").write_text("\n".join(lines) + "\n")
    return result


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def catalogue_stem(config) -> str:
    """Release-catalogue file name, tagged with the image version."""
    return f"m31_xband_catalogue_{config.base.image_version}"


def output_paths(layout: StagePaths, config) -> dict[str, Path]:
    stem = catalogue_stem(config)
    return {
        "catalogue_fits": layout.catalogs / f"{stem}.fits",
        "catalogue_csv": layout.catalogs / f"{stem}.csv",
        "columns_md": layout.catalogs / f"{stem}_columns.md",
        "classes": layout.catalogs / "size_classes.fits",
        "envelope_points": layout.catalogs / "point_envelope_injections.fits",
        "envelope_json": layout.metadata / "point_envelope.json",
        "summary_md": layout.root / "summary.md",
        "summary_json": layout.root / "summary.json",
    }


def stage_payload(config: CatalogueStageConfig) -> dict:
    s2 = StagePaths.from_root(config.photometry.results_dir, create=False)
    s3 = StagePaths.from_root(config.completeness.results_dir, create=False)
    inputs = [
        s2.catalogs / f"m31_xband_photometry_snr5_cb{config.photometry.beam_tag}.fits",
        s2.catalogs / f"m31_xband_components_snr5_cb{config.photometry.beam_tag}.fits",
        s3.catalogs / "injected_recovered.fits",
    ]
    return {
        "settings": config.settings(),
        "stage02_signature": signature_of(stage02.stage_payload(config.photometry)),
        "inputs": file_fingerprints(inputs, config.base.project_root),
        "code": code_fingerprint(STAGE04_CODE),
    }


def run_catalogue(config: CatalogueStageConfig, *, project_root: Path, force: bool = False) -> int:
    from . import stage_04_diagnostics as diagnostics

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for name, status in (("02", stage02.stage_status(config.photometry)), ("03", stage03.stage_status(config.completeness))):
        if status != "current":
            raise RuntimeError(f"Stage {name} is {status}; run it first.")
    layout = StagePaths.from_root(config.results_dir)
    provenance = layout.metadata / "provenance.json"
    payload = stage_payload(config)
    signature = signature_of(payload)
    outputs = output_paths(layout, config)
    if not force and is_current(provenance, signature, outputs.values()):
        print(f"Stage 04 products are current: {config.base.portable_path(layout.root)} (use --force to rerun)")
        return 0

    phot = config.photometry
    s2 = StagePaths.from_root(phot.results_dir, create=False)
    table = Table.read(s2.catalogs / f"m31_xband_photometry_snr5_cb{phot.beam_tag}.fits")
    components = Table.read(s2.catalogs / f"m31_xband_components_snr5_cb{phot.beam_tag}.fits")
    print("Stage 04: loading the native image and noise model")
    ctx = fit_context(config)
    beam = cr.shape(ctx.native.beam_cov)[:2]

    print("Point-source envelope from the Stage 03 injections")
    injections = measure_point_injections(config, ctx)
    injections.write(outputs["envelope_points"], overwrite=True)
    env = fit_envelope(config, injections)
    write_json(outputs["envelope_json"], env)

    classes = classify(config, table, components, env, beam)
    classes.write(outputs["classes"], overwrite=True)
    release = release_catalogue(table, classes)
    write_release(release, outputs["catalogue_fits"], outputs["catalogue_csv"], outputs["columns_md"])

    figures = plot_envelope(config, injections, env, classes, table, layout.figures) + plot_sizes(config, classes, beam[0], layout.figures)
    print("Per-source diagnostic figures")
    verification, diag_paths = diagnostics.make_diagnostics(config, ctx, table, components, classes, env, layout)
    summary(config, classes, env, beam, verification, layout)
    write_json(layout.metadata / "effective_config.json", config.settings())
    write_provenance(provenance, stage=STAGE, payload=payload, signature=signature, outputs=list(outputs.values()) + figures + diag_paths,
                     relative_to=config.base.project_root, started_utc=started)
    print(outputs["summary_md"].read_text())
    return 0


def stage_status(config: CatalogueStageConfig) -> str:
    layout = StagePaths.from_root(config.results_dir, create=False)
    provenance = layout.metadata / "provenance.json"
    if not provenance.exists():
        return "not run"
    try:
        if is_current(provenance, signature_of(stage_payload(config)), output_paths(layout, config).values()):
            return "current"
    except FileNotFoundError:
        pass
    return "stale (inputs, settings or code changed)"
