"""Stage 01: detect and catalogue full-band X-band sources with PyBDSF.

PyBDSF finds islands on the full-band image without primary-beam correction
(uniform noise) and fits Gaussians on the PB-corrected image.  The stage
writes the raw PyBDSF source and Gaussian lists, the source catalogue above
the peak S/N cut with IAU-style names, PyBDSF background maps, source maps
and a summary.  Sub-band fluxes are measured in Stage 02.
"""

from __future__ import annotations

from datetime import datetime, timezone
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
from astropy.wcs.utils import proj_plane_pixel_scales
import astropy.units as u
from matplotlib.patches import Ellipse

from .common import (
    STAGE01_CODE,
    StagePaths,
    code_fingerprint,
    as_clean_strings,
    as_float_array,
    file_fingerprints,
    is_current,
    signature_of,
    write_json,
    write_provenance,
)
from .config import PipelineConfig
from .pybdsf_tools import run_pybdsf, write_pybdsf_catalog

warnings.filterwarnings("ignore", category=FITSFixedWarning)
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 180, "axes.grid": True, "grid.alpha": 0.25})

STAGE = "stage_01_detection"
NAME_PREFIX = "M31X"


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def input_paths(config: PipelineConfig) -> dict[str, Path]:
    """Every input image keyed by role; sub-band keys are ``<label>_<kind>``."""
    paths = {
        "full_detection": config.data_dir / config.full_detection_filename,
        "full_measurement": config.data_dir / config.full_measurement_filename,
        "full_primary_beam": config.data_dir / config.full_primary_beam_filename,
    }
    if config.full_model_filename:
        paths["full_model"] = config.data_dir / config.full_model_filename
    for subband in config.subbands:
        paths[f"{subband.label}_image"] = config.data_dir / subband.image
        paths[f"{subband.label}_pbcor"] = config.data_dir / subband.pbcor
        paths[f"{subband.label}_primary_beam"] = config.data_dir / subband.primary_beam
    return paths


def catalog_paths(layout: StagePaths, config: PipelineConfig) -> dict[str, Path]:
    tag = config.selection_tag
    return {
        "srl_fits": layout.catalogs / "pybdsf_fullband_srl.fits",
        "srl_csv": layout.catalogs / "pybdsf_fullband_srl.csv",
        "gaul_fits": layout.catalogs / "pybdsf_fullband_gaul.fits",
        "gaul_csv": layout.catalogs / "pybdsf_fullband_gaul.csv",
        "catalogue_fits": layout.catalogs / f"m31_xband_sources_{tag}.fits",
        "catalogue_csv": layout.catalogs / f"m31_xband_sources_{tag}.csv",
    }


def map_paths(layout: StagePaths) -> dict[str, Path]:
    return {
        "rms": layout.maps / "pybdsf_fullband_rms.fits",
        "mean": layout.maps / "pybdsf_fullband_mean.fits",
        "gaus_model": layout.maps / "pybdsf_fullband_gaus_model.fits",
        "gaus_resid": layout.maps / "pybdsf_fullband_gaus_resid.fits",
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_inputs(config: PipelineConfig) -> dict[str, dict[str, Any]]:
    """Check that every input exists, is 2D after squeezing, and shares one pixel grid."""
    paths = input_paths(config)
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required FITS file(s):\n" + "\n".join(missing))

    metadata: dict[str, dict[str, Any]] = {}
    reference: tuple[tuple[int, int], WCS] | None = None
    for label, path in paths.items():
        with fits.open(path, memmap=True) as hdul:
            header = hdul[0].header
            shape = tuple(int(n) for n in np.squeeze(hdul[0].data).shape)
        if len(shape) != 2:
            raise ValueError(f"Expected a 2D celestial plane after squeeze: {path} {shape}")
        wcs = WCS(header).celestial
        if reference is None:
            reference = (shape, wcs)
        else:
            ref_shape, ref_wcs = reference
            if shape != ref_shape:
                raise ValueError(f"Celestial shape mismatch: {path} {shape} != {ref_shape}")
            # Compare only the celestial pixel grid; observation metadata such
            # as DATE-OBS may legitimately differ between products.
            if not (
                np.array_equal(wcs.wcs.ctype, ref_wcs.wcs.ctype)
                and np.allclose(wcs.wcs.crpix, ref_wcs.wcs.crpix)
                and np.allclose(wcs.wcs.crval, ref_wcs.wcs.crval)
                and np.allclose(wcs.wcs.cdelt, ref_wcs.wcs.cdelt)
                and np.allclose(wcs.wcs.pc, ref_wcs.wcs.pc)
            ):
                raise ValueError(f"Celestial pixel-grid WCS mismatch: {path}")
        metadata[label] = {
            "file": config.portable_path(path),
            "shape": list(shape),
            "bunit": str(header.get("BUNIT", "")).strip(),
            "frequency_GHz": float(header.get("RESTFRQ", header.get("CRVAL3", np.nan)) / 1e9),
            "beam_arcsec_deg": [
                float(header.get("BMAJ", np.nan) * 3600.0),
                float(header.get("BMIN", np.nan) * 3600.0),
                float(header.get("BPA", np.nan)),
            ],
            "pixel_scale_arcsec": float(abs(header["CDELT2"]) * 3600.0),
        }
    return metadata


# ---------------------------------------------------------------------------
# Detection and catalogue
# ---------------------------------------------------------------------------


def detect(config: PipelineConfig, layout: StagePaths) -> tuple[Table, Table]:
    """Run PyBDSF on the full-band images and write the raw source lists."""
    paths = input_paths(config)
    catalogs = catalog_paths(layout, config)
    print("Running PyBDSF full-band detection")
    print("  detection image  :", config.portable_path(paths["full_detection"]))
    print("  measurement image:", config.portable_path(paths["full_measurement"]))
    image = run_pybdsf(
        paths["full_measurement"],
        paths["full_detection"],
        config.source_detection,
        layout.logs,
    )
    write_pybdsf_catalog(image, "srl", catalogs["srl_fits"])
    write_pybdsf_catalog(image, "gaul", catalogs["gaul_fits"])
    if config.write_diagnostic_fits:
        for image_type, path in map_paths(layout).items():
            image.export_image(outfile=str(path), img_type=image_type, clobber=True)
    srl = Table.read(catalogs["srl_fits"])
    gaul = Table.read(catalogs["gaul_fits"])
    srl.write(catalogs["srl_csv"], overwrite=True)
    gaul.write(catalogs["gaul_csv"], overwrite=True)
    print(f"  PyBDSF sources: {len(srl)}; Gaussian components: {len(gaul)}")
    return srl, gaul


def iau_names(coords: SkyCoord) -> np.ndarray:
    """Names of the form M31X Jhhmmss.ss+ddmmss.s (J2000, truncated)."""
    names = []
    for coord in coords:
        ra = coord.ra.hms
        sign = "-" if coord.dec.deg < 0 else "+"
        dec = abs(coord.dec.dms.d), abs(coord.dec.dms.m), abs(coord.dec.dms.s)
        ra_sec = np.floor(ra.s * 100) / 100
        dec_sec = np.floor(dec[2] * 10) / 10
        names.append(
            f"{NAME_PREFIX} J{int(ra.h):02d}{int(ra.m):02d}{ra_sec:05.2f}"
            f"{sign}{int(dec[0]):02d}{int(dec[1]):02d}{dec_sec:04.1f}"
        )
    return np.asarray(names)


def edge_fractions(config: PipelineConfig, srl: Table) -> np.ndarray:
    """Fraction of a circle around each source that lies outside the footprint."""
    path = input_paths(config)["full_measurement"]
    header = fits.getheader(path)
    data = np.squeeze(fits.getdata(path))
    wcs = WCS(header).celestial
    pixel = float(np.mean(proj_plane_pixel_scales(wcs)) * 3600.0)
    beam_major = float(header["BMAJ"]) * 3600.0
    x, y = wcs.world_to_pixel(SkyCoord(srl["RA"], srl["DEC"], unit="deg"))
    out = np.zeros(len(srl))
    for k, (row, xc, yc) in enumerate(zip(srl, x, y)):
        radius = max(float(row["Maj"]) * 3600.0, config.catalog_selection.edge_radius_beams * beam_major) / pixel
        n = int(np.ceil(radius)) + 1
        yy, xx = np.mgrid[int(yc) - n : int(yc) + n + 1, int(xc) - n : int(xc) + n + 1]
        inside = (xx - xc) ** 2 + (yy - yc) ** 2 <= radius**2
        on_grid = (yy >= 0) & (yy < data.shape[0]) & (xx >= 0) & (xx < data.shape[1])
        values = np.full(yy.shape, np.nan)
        values[on_grid] = data[yy[on_grid], xx[on_grid]]
        out[k] = float(np.mean(~np.isfinite(values[inside])))
    return out


def select_sources(config: PipelineConfig, srl: Table, *, verbose: bool = False) -> dict[str, np.ndarray]:
    """Which PyBDSF sources enter the catalogue, and why.

    Returns arrays aligned with ``srl``: ``snr`` (fitted peak / its error),
    ``edge_fraction``, ``selected``, ``selection`` ("snr", "visual" or "")
    and ``reason`` (``selection`` for catalogued sources, otherwise
    "below S/N cut" or "edge-truncated").  Visual additions are matched by
    position; a missing match is an error, so a changed PyBDSF run cannot
    silently drop them.
    """
    selection_cfg = config.catalog_selection
    snr = as_float_array(srl["Peak_flux"]) / as_float_array(srl["E_Peak_flux"])
    selection = np.where(snr > selection_cfg.peak_snr_min, "snr", "").astype("<U6")
    decisions: list[dict] = []
    if selection_cfg.visual_additions:
        coords = SkyCoord(srl["RA"], srl["DEC"], unit="deg")
        source_ids = np.asarray(srl["Source_id"])
        pending = [a for a in selection_cfg.visual_additions if config.decision_state(a.reviewed_for) == "not applied"]
        if pending and verbose:
            print(f"  {len(pending)} visual additions not reviewed for imaging {config.image_version}: not applied "
                  f"(run --stage decisions)")
        for addition in selection_cfg.visual_additions:
            state = config.decision_state(addition.reviewed_for)
            record = {"pybdsf_source_id": addition.pybdsf_source_id, "state": state, "applied": False}
            decisions.append(record)
            if state == "not applied":
                continue
            target = SkyCoord(addition.ra_deg, addition.dec_deg, unit="deg")
            separation = target.separation(coords).arcsec
            k = int(np.argmin(separation))
            record["separation_arcsec"] = float(separation[k])
            if separation[k] > selection_cfg.match_radius_arcsec:
                message = (f"Visual addition PyBDSF {addition.pybdsf_source_id} at "
                           f"({addition.ra_deg:.6f}, {addition.dec_deg:.6f}) has no PyBDSF source within "
                           f"{selection_cfg.match_radius_arcsec:g}\" (nearest {separation[k]:.2f}\")")
                if state == "reviewed":
                    raise RuntimeError(message)
                # Carried over from another image version: the source may have
                # moved or gone; skip it and leave it to the decisions review.
                record["state"] = "carried over, no match"
                if verbose:
                    print(f"  {message}: not applied (carried over; see --stage decisions)")
                continue
            if int(source_ids[k]) != addition.pybdsf_source_id and verbose:
                print(f"  note: visual addition {addition.pybdsf_source_id} is now PyBDSF source {int(source_ids[k])}")
            record["applied"] = True
            if selection[k] == "snr":
                if verbose:
                    print(f"  note: visual addition {addition.pybdsf_source_id} already passes the S/N cut")
            else:
                selection[k] = "visual"
    edge = edge_fractions(config, srl)
    reason = np.where(selection != "", selection, "below S/N cut").astype("<U16")
    truncated = (selection != "") & (edge > selection_cfg.max_edge_fraction)
    reason[truncated] = "edge-truncated"
    selection[truncated] = ""
    if verbose and truncated.any():
        ids = ", ".join(str(int(i)) for i in np.asarray(srl["Source_id"])[truncated])
        print(f"  not catalogued, more than {selection_cfg.max_edge_fraction:.0%} outside the footprint: PyBDSF {ids}")
    return {"snr": snr, "edge_fraction": edge, "selected": selection != "", "selection": selection, "reason": reason,
            "decisions": decisions}


def build_catalogue(config: PipelineConfig, srl: Table, gaul: Table) -> Table:
    """Sources above the peak S/N cut plus visual additions, with names and derived columns."""
    choice = select_sources(config, srl, verbose=True)
    keep = choice["selected"]
    selected = srl[keep]
    selected_snr = choice["snr"][keep]
    selected_how = choice["selection"][keep]
    selected_edge = choice["edge_fraction"][keep]
    order = np.argsort(as_float_array(selected["RA"]))
    selected = selected[order]
    selected_snr = selected_snr[order]
    selected_how = selected_how[order]
    selected_edge = selected_edge[order]
    coords = SkyCoord(selected["RA"], selected["DEC"], unit="deg")

    paths = input_paths(config)
    pb = np.squeeze(fits.getdata(paths["full_primary_beam"]))
    wcs = WCS(fits.getheader(paths["full_primary_beam"])).celestial
    x, y = wcs.world_to_pixel(coords)
    pb_value = pb[np.round(y).astype(int), np.round(x).astype(int)]

    n_gauss = {int(s): int(n) for s, n in zip(*np.unique(np.asarray(gaul["Source_id"]), return_counts=True))}

    out = Table()
    out["Name"] = iau_names(coords)
    out["Source_id"] = np.asarray(selected["Source_id"], dtype=np.int32)
    out["Isl_id"] = np.asarray(selected["Isl_id"], dtype=np.int32)
    for column in ("RA", "E_RA", "DEC", "E_DEC"):
        out[column] = as_float_array(selected[column])
        out[column].unit = u.deg
    for column in ("Total_flux", "E_Total_flux"):
        out[column] = as_float_array(selected[column])
        out[column].unit = u.Jy
    for column in ("Peak_flux", "E_Peak_flux", "Isl_rms"):
        out[column] = as_float_array(selected[column])
        out[column].unit = u.Jy / u.beam
    out["snr_peak"] = selected_snr
    for column in ("Maj", "E_Maj", "Min", "E_Min", "DC_Maj", "E_DC_Maj", "DC_Min", "E_DC_Min"):
        out[column] = as_float_array(selected[column]) * 3600.0
        out[column].unit = u.arcsec
    for column in ("PA", "E_PA", "DC_PA", "E_DC_PA"):
        out[column] = as_float_array(selected[column])
        out[column].unit = u.deg
    out["S_Code"] = as_clean_strings(selected["S_Code"])
    out["n_gaussians"] = np.array([n_gauss.get(int(s), 0) for s in out["Source_id"]], dtype=np.int32)
    out["total_over_peak"] = out["Total_flux"] / out["Peak_flux"]
    out["pb_response"] = pb_value
    out["selection"] = selected_how
    out["edge_fraction"] = selected_edge
    out.meta["IMGVER"] = config.image_version
    out.meta["SNRCUT"] = config.catalog_selection.peak_snr_min
    out.meta["COMMENT"] = [
        "M31 JVLA X-band (8-12 GHz) full-band PyBDSF catalogue, Stage 01.",
        "Fluxes from the PB-corrected full-band image; sizes are FWHM.",
        "selection: snr = fitted peak S/N above SNRCUT; visual = below the cut, kept after visual inspection.",
        "edge_fraction: fraction of a circle of radius max(FWHM, 2 beams) outside the image footprint.",
    ]
    out.meta["NVISUAL"] = int(np.sum(selected_how == "visual"))
    return out


# ---------------------------------------------------------------------------
# Figures and summary
# ---------------------------------------------------------------------------


def finite_extent(data: np.ndarray, margin: int = 120) -> tuple[int, int, int, int]:
    rows = np.flatnonzero(np.isfinite(data).any(axis=1))
    cols = np.flatnonzero(np.isfinite(data).any(axis=0))
    return (
        max(0, int(cols[0]) - margin),
        min(data.shape[1] - 1, int(cols[-1]) + margin),
        max(0, int(rows[0]) - margin),
        min(data.shape[0] - 1, int(rows[-1]) + margin),
    )


def sky_ellipse_pixels(wcs: WCS, ra: float, dec: float, major_arcsec: float, minor_arcsec: float, pa_deg: float, scale: float = 1.0) -> dict:
    """Ellipse parameters in pixel coordinates for a north-up, east-left image.

    ``pa_deg`` is east of north (PyBDSF convention).  The major axis points
    along (-sin PA, cos PA) in pixels, i.e. at 90 + PA degrees from +x.
    """
    pixel = float(np.mean(proj_plane_pixel_scales(wcs)) * 3600.0)
    x, y = wcs.world_to_pixel(SkyCoord(ra, dec, unit="deg"))
    return {
        "xy": (float(x), float(y)),
        "width": scale * major_arcsec / pixel,
        "height": scale * minor_arcsec / pixel,
        "angle": 90.0 + pa_deg,
    }


def plot_source_map(config: PipelineConfig, catalogue: Table, layout: StagePaths, srl: Table | None = None) -> list[Path]:
    """Full-band map with fitted source ellipses (2.5 x FWHM for visibility).

    Red: catalogue sources fitted by one Gaussian (S); orange: several (M).
    If ``srl`` is given, PyBDSF detections below the catalogue cut are drawn
    as cyan circles.
    """
    from matplotlib.lines import Line2D

    path = input_paths(config)["full_measurement"]
    header = fits.getheader(path)
    data = np.squeeze(fits.getdata(path)).astype(np.float32)
    wcs = WCS(header).celestial
    xmin, xmax, ymin, ymax = finite_extent(data)
    rms = np.nanmedian(as_float_array(catalogue["Isl_rms"]))

    figure = plt.figure(figsize=(8.2, 9.6))
    axis = figure.add_subplot(111, projection=wcs)
    im = axis.imshow(data, origin="lower", cmap="bone", vmin=-3 * rms, vmax=20 * rms, interpolation="nearest")
    axis.set_xlim(xmin, xmax)
    axis.set_ylim(ymin, ymax)
    axis.coords[0].set_axislabel("RA (J2000)")
    axis.coords[1].set_axislabel("Dec (J2000)")
    axis.coords.grid(color="white", alpha=0.2, linestyle=":")
    visual = np.asarray(catalogue["selection"]) == "visual" if "selection" in catalogue.colnames else np.zeros(len(catalogue), bool)
    for row, by_eye in zip(catalogue, visual):
        geometry = sky_ellipse_pixels(wcs, row["RA"], row["DEC"], row["Maj"], row["Min"], row["PA"], scale=2.5)
        axis.add_patch(
            Ellipse(
                **geometry,
                edgecolor="magenta" if by_eye else ("red" if row["S_Code"] == "S" else "orange"),
                facecolor="none",
                linewidth=0.6,
            )
        )
    handles = [
        Line2D([], [], color="red", lw=1.2, label="catalogue, one Gaussian (S)"),
        Line2D([], [], color="orange", lw=1.2, label="catalogue, several Gaussians (M)"),
    ]
    if visual.any():
        handles.append(Line2D([], [], color="magenta", lw=1.2, label="catalogue, below S/N cut, kept after visual inspection"))
    if srl is not None:
        dropped = srl[~np.isin(np.asarray(srl["Source_id"]), np.asarray(catalogue["Source_id"]))]
        if len(dropped):
            x, y = wcs.world_to_pixel(SkyCoord(dropped["RA"], dropped["DEC"], unit="deg"))
            axis.scatter(x, y, s=28, facecolor="none", edgecolor="cyan", linewidth=0.6)
            handles.append(Line2D([], [], color="cyan", marker="o", ls="", mfc="none",
                                  label=f"PyBDSF, fitted peak S/N \u2264 {config.catalog_selection.peak_snr_min:g}, not catalogued"))
    axis.legend(handles=handles, loc="lower left", fontsize=7, framealpha=0.7,
                title="ellipses: 2.5 \u00d7 fitted FWHM", title_fontsize=7)
    colorbar = figure.colorbar(im, ax=axis, location="top", pad=0.04)
    colorbar.set_label(r"Jy beam$^{-1}$ (PB-corrected)")
    outputs = []
    for suffix in ("png", "pdf"):
        out = layout.figures / f"fullband_source_map_{config.selection_tag}.{suffix}"
        figure.savefig(out, bbox_inches="tight")
        outputs.append(out)
    plt.close(figure)
    return outputs


def plot_catalogue_properties(config: PipelineConfig, catalogue: Table, srl: Table, layout: StagePaths) -> list[Path]:
    """S/N and flux distributions, and total/peak against S/N."""
    snr_all = as_float_array(srl["Peak_flux"]) / as_float_array(srl["E_Peak_flux"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    bins = np.logspace(np.log10(max(snr_all.min(), 1)), np.log10(snr_all.max() * 1.1), 30)
    axes[0].hist(snr_all, bins=bins, color="0.7", label="all PyBDSF sources")
    axes[0].hist(as_float_array(catalogue["snr_peak"]), bins=bins, color="C3", label="catalogue")
    axes[0].axvline(config.catalog_selection.peak_snr_min, color="k", ls="--", lw=0.8)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("full-band peak S/N")
    axes[0].set_ylabel("Number")
    axes[0].legend(fontsize=8)
    flux = as_float_array(catalogue["Total_flux"]) * 1e3
    axes[1].hist(flux, bins=np.logspace(np.log10(flux.min()), np.log10(flux.max()), 25), color="C0")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("full-band total flux density [mJy]")
    axes[1].set_ylabel("Number")
    single = catalogue["S_Code"] == "S"
    axes[2].scatter(catalogue["snr_peak"][single], catalogue["total_over_peak"][single], s=10, label="S (one Gaussian)")
    axes[2].scatter(catalogue["snr_peak"][~single], catalogue["total_over_peak"][~single], s=10, label="M (several Gaussians)")
    axes[2].axhline(1, color="k", lw=0.8)
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("full-band peak S/N")
    axes[2].set_ylabel(r"S$_{\rm total}$ / S$_{\rm peak}$")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    outputs = []
    for suffix in ("png", "pdf"):
        out = layout.figures / f"catalogue_properties_{config.selection_tag}.{suffix}"
        fig.savefig(out)
        outputs.append(out)
    plt.close(fig)
    return outputs


def summarise(config: PipelineConfig, srl: Table, gaul: Table, catalogue: Table, inputs: dict, layout: StagePaths) -> dict:
    rms = np.squeeze(fits.getdata(map_paths(layout)["rms"])) if map_paths(layout)["rms"].exists() else None
    full = inputs["full_measurement"]
    choice = select_sources(config, srl)
    states = [d["state"] for d in choice["decisions"]]
    summary = {
        "stage": STAGE,
        "image_version": config.image_version,
        "decision_policy": config.decision_policy,
        "visual_additions": {state: states.count(state) for state in sorted(set(states))},
        "full_band_beam_arcsec_deg": full["beam_arcsec_deg"],
        "subband_beams_arcsec_deg": {s.label: inputs[f"{s.label}_pbcor"]["beam_arcsec_deg"] for s in config.subbands},
        "source_detection": {k: v for k, v in config.to_dict()["source_detection"].items()},
        "catalog_snr_cut": config.catalog_selection.peak_snr_min,
        "counts": {
            "pybdsf_sources": len(srl),
            "pybdsf_gaussians": len(gaul),
            "catalogue_sources": len(catalogue),
            "catalogue_by_snr_cut": int(np.sum(catalogue["selection"] == "snr")),
            "catalogue_visual_additions": int(np.sum(catalogue["selection"] == "visual")),
            "not_catalogued_edge_truncated": int(np.sum(choice["reason"] == "edge-truncated")),
            "catalogue_single_gaussian_S": int(np.sum(catalogue["S_Code"] == "S")),
            "catalogue_multi_gaussian_M": int(np.sum(catalogue["S_Code"] == "M")),
            "catalogue_complex_C": int(np.sum(catalogue["S_Code"] == "C")),
        },
        "catalogue_total_flux_mJy": {
            "min": float(np.min(catalogue["Total_flux"]) * 1e3),
            "median": float(np.median(catalogue["Total_flux"]) * 1e3),
            "max": float(np.max(catalogue["Total_flux"]) * 1e3),
        },
        "catalogue_snr": {"min": float(np.min(catalogue["snr_peak"])), "median": float(np.median(catalogue["snr_peak"])), "max": float(np.max(catalogue["snr_peak"]))},
    }
    if rms is not None:
        finite = np.isfinite(rms)
        pixel_deg2 = (full["pixel_scale_arcsec"] / 3600.0) ** 2
        summary["rms_map_uJy_per_beam"] = {
            k: float(v) for k, v in zip(("p16", "median", "p84"), np.percentile(rms[finite] * 1e6, [16, 50, 84]))
        }
        summary["area_deg2"] = float(finite.sum() * pixel_deg2)
    write_json(layout.root / "summary.json", summary)

    c = summary["counts"]
    lines = [
        f"# Stage 01: full-band detection (imaging {config.image_version})",
        "",
        f"- Full-band beam: {full['beam_arcsec_deg'][0]:.2f}\" x {full['beam_arcsec_deg'][1]:.2f}\", PA {full['beam_arcsec_deg'][2]:.1f} deg",
        f"- PyBDSF sources: {c['pybdsf_sources']} ({c['pybdsf_gaussians']} Gaussians)",
        f"- Catalogue: {c['catalogue_sources']} sources = {c['catalogue_by_snr_cut']} with fitted peak S/N > "
        f"{config.catalog_selection.peak_snr_min:g} + {c['catalogue_visual_additions']} below it kept after visual inspection "
        f"({c['catalogue_single_gaussian_S']} S, {c['catalogue_multi_gaussian_M']} M, {c['catalogue_complex_C']} C); "
        f"{c['not_catalogued_edge_truncated']} more not catalogued because more than "
        f"{config.catalog_selection.max_edge_fraction:.0%} of their area is outside the mosaic",
        f"- Total flux density: {summary['catalogue_total_flux_mJy']['min']:.3f} - {summary['catalogue_total_flux_mJy']['max']:.2f} mJy "
        f"(median {summary['catalogue_total_flux_mJy']['median']:.3f})",
    ]
    carried = {k: v for k, v in summary["visual_additions"].items() if k != "reviewed"}
    if carried:
        lines.append("- Visual additions not yet reviewed for these images: "
                     + ", ".join(f"{v} {k}" for k, v in carried.items())
                     + " (see results/decisions_check.md)")
    if "rms_map_uJy_per_beam" in summary:
        r = summary["rms_map_uJy_per_beam"]
        lines.append(f"- Local rms (PB-corrected): median {r['median']:.2f} uJy/beam (16-84%: {r['p16']:.2f}-{r['p84']:.2f}); area {summary['area_deg2']:.3f} deg2")
    d = config.source_detection
    lines += [
        "",
        f"PyBDSF: thresh_pix {d.thresh_pix:g}, thresh_isl {d.thresh_isl:g}, rms_box {tuple(d.rms_box)}, "
        f"rms_box_bright {tuple(d.rms_box_bright)}, adaptive_rms_box {d.adaptive_rms_box}, "
        f"group_by_isl {d.group_by_isl}, atrous_do {d.atrous_do}.",
    ]
    (layout.root / "summary.md").write_text("\n".join(lines) + "\n")
    return summary


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def stage_payload(config: PipelineConfig) -> dict:
    paths = input_paths(config)
    used = [paths["full_detection"], paths["full_measurement"], paths["full_primary_beam"]]
    settings = config.to_dict()
    settings["pipeline"].pop("results_dir")
    settings.pop("configuration_file")
    return {"settings": settings, "inputs": file_fingerprints(used, config.project_root), "code": code_fingerprint(STAGE01_CODE)}


def expected_outputs(config: PipelineConfig, layout: StagePaths) -> list[Path]:
    outputs = list(catalog_paths(layout, config).values())
    if config.write_diagnostic_fits:
        outputs += list(map_paths(layout).values())
    outputs += [layout.root / "summary.json", layout.root / "summary.md", layout.metadata / "input_validation.json"]
    return outputs


def run_validate(config: PipelineConfig) -> dict:
    metadata = validate_inputs(config)
    layout = StagePaths.from_root(config.results_dir)
    write_json(layout.metadata / "input_validation.json", metadata)
    print(f"Validated {len(metadata)} input images on one pixel grid ({config.image_version}):")
    for label, item in metadata.items():
        beam = item["beam_arcsec_deg"]
        beam_text = f"{beam[0]:.2f}x{beam[1]:.2f}\" PA {beam[2]:.0f}" if np.isfinite(beam[0]) else "no beam"
        print(f"  {label:<20s} {item['bunit']:<10s} {item['frequency_GHz']:7.3f} GHz  {beam_text}")
    return metadata


def run_detection(config: PipelineConfig, *, force: bool = False) -> int:
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    layout = StagePaths.from_root(config.results_dir)
    provenance = layout.metadata / "provenance.json"
    payload = stage_payload(config)
    signature = signature_of(payload)
    outputs = expected_outputs(config, layout)
    if not force and is_current(provenance, signature, outputs):
        print(f"Stage 01 products are current: {config.portable_path(layout.root)} (use --force to rerun)")
        return 0

    inputs = run_validate(config)
    write_json(layout.metadata / "effective_config.json", config.to_dict())
    srl, gaul = detect(config, layout)
    catalogue = build_catalogue(config, srl, gaul)
    paths = catalog_paths(layout, config)
    catalogue.write(paths["catalogue_fits"], overwrite=True)
    catalogue.write(paths["catalogue_csv"], overwrite=True)
    figures = plot_source_map(config, catalogue, layout, srl) + plot_catalogue_properties(config, catalogue, srl, layout)
    summarise(config, srl, gaul, catalogue, inputs, layout)
    write_provenance(
        provenance,
        stage=STAGE,
        payload=payload,
        signature=signature,
        outputs=outputs + figures,
        relative_to=config.project_root,
        started_utc=started,
    )
    print((layout.root / "summary.md").read_text())
    return 0


def stage_status(config: PipelineConfig) -> str:
    layout = StagePaths.from_root(config.results_dir, create=False)
    provenance = layout.metadata / "provenance.json"
    if not provenance.exists():
        return "not run"
    current = is_current(provenance, signature_of(stage_payload(config)), expected_outputs(config, layout))
    return "current" if current else "stale (inputs, settings or products changed)"
