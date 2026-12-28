"""Stage 01 gallery: one zoomed panel per PyBDSF full-band detection.

Every source in the raw PyBDSF list gets its own figure, filed by whether it
passed the catalogue cut (``accepted/``) or not (``dropped/``).  Each panel
shows the PB-corrected full-band image in units of the local PyBDSF rms, with
contours, the source's fitted Gaussians at 1 x FWHM, the other PyBDSF
detections in the field, and the restoring beam.  An index table lists every
panel with the source's measurements, ready to drive a web gallery, and
overview sheets put many panels on one page for quick inspection.

This step only reads Stage 01 products; it does not rerun PyBDSF.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.table import Table
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
import astropy.units as u
from matplotlib.patches import Ellipse

from .common import StagePaths, as_clean_strings, as_float_array, write_json
from .config import PipelineConfig
from . import stage_01_detection as stage01

PANEL_ARCSEC = 60.0          # default panel: 1' x 1'
PANEL_STEPS = (60.0, 90.0, 120.0)   # enlarged when the source is big
CONTOUR_LEVELS = (3, 5, 10, 20, 40, 80, 160, 320)
SHEET_COLUMNS, SHEET_ROWS = 6, 5
PANEL_DPI = 150
SHEET_DPI = 220   # each 3-inch sheet cell keeps the panel's own resolution


@dataclass
class GalleryPaths:
    root: Path
    accepted: Path
    dropped: Path
    sheets: Path
    index_csv: Path
    index_fits: Path
    summary: Path

    @classmethod
    def from_layout(cls, layout: StagePaths, tag="") -> "GalleryPaths":
        root = layout.figures / "cutouts" / tag
        return cls(
            root=root,
            accepted=root / "accepted",
            dropped=root / "dropped",
            sheets=root / "overview",
            index_csv=root / "cutout_index.csv",
            index_fits=root / "cutout_index.fits",
            summary=root / "cutout_summary.json",
        )


def file_label(name: str) -> str:
    return name.replace(" ", "_")


def detection_table(config: PipelineConfig, srl: Table, gaul: Table, catalogue: Table, pb: np.ndarray, wcs: WCS) -> Table:
    """All PyBDSF detections with status, name and the quantities shown on the panels."""
    choice = stage01.select_sources(config, srl)
    snr = choice["snr"]
    accepted = np.isin(np.asarray(srl["Source_id"]), np.asarray(catalogue["Source_id"]))
    selection_of = {int(i): str(v) for i, v in zip(catalogue["Source_id"], catalogue["selection"])}
    coords = SkyCoord(srl["RA"], srl["DEC"], unit="deg")
    position_names = stage01.iau_names(coords)
    catalogue_name = {int(s): str(n) for s, n in zip(catalogue["Source_id"], catalogue["Name"])}
    n_gauss = {int(s): int(n) for s, n in zip(*np.unique(np.asarray(gaul["Source_id"]), return_counts=True))}
    x, y = wcs.world_to_pixel(coords)
    pb_value = pb[np.clip(np.round(y).astype(int), 0, pb.shape[0] - 1), np.clip(np.round(x).astype(int), 0, pb.shape[1] - 1)]

    out = Table()
    out["status"] = np.where(accepted, "accepted", "dropped")
    out["selection"] = [selection_of.get(int(i), "none") for i in srl["Source_id"]]
    out["reason"] = choice["reason"]
    out["edge_fraction"] = choice["edge_fraction"]
    names = []
    for source_id, ok, position in zip(srl["Source_id"], accepted, position_names):
        if ok:
            names.append(catalogue_name[int(source_id)])
        else:
            # Not a catalogue source: keep the PyBDSF id visible in the name.
            names.append(f"PyBDSF{int(source_id):03d} {position.split(' ', 1)[1]}")
    out["Name"] = names
    out["Source_id"] = np.asarray(srl["Source_id"], dtype=np.int32)
    out["Isl_id"] = np.asarray(srl["Isl_id"], dtype=np.int32)
    out["RA"] = as_float_array(srl["RA"])
    out["DEC"] = as_float_array(srl["DEC"])
    out["Peak_flux_ujy"] = as_float_array(srl["Peak_flux"]) * 1e6
    out["E_Peak_flux_ujy"] = as_float_array(srl["E_Peak_flux"]) * 1e6
    out["Total_flux_ujy"] = as_float_array(srl["Total_flux"]) * 1e6
    out["Isl_rms_ujy"] = as_float_array(srl["Isl_rms"]) * 1e6
    out["snr_scaled"] = snr
    out["snr_peak"] = out["Peak_flux_ujy"] / out["E_Peak_flux_ujy"]
    out["peak_over_isl_rms"] = out["Peak_flux_ujy"] / out["Isl_rms_ujy"]
    out["total_over_peak"] = out["Total_flux_ujy"] / out["Peak_flux_ujy"]
    out["Maj_arcsec"] = as_float_array(srl["Maj"]) * 3600.0
    out["Min_arcsec"] = as_float_array(srl["Min"]) * 3600.0
    out["PA_deg"] = as_float_array(srl["PA"])
    out["S_Code"] = as_clean_strings(srl["S_Code"])
    out["n_gaussians"] = np.array([n_gauss.get(int(s), 0) for s in srl["Source_id"]], dtype=np.int32)
    out["pb_response"] = pb_value
    out["panel_arcsec"] = [panel_size(m) for m in out["Maj_arcsec"]]
    out["file"] = [
        f"{status}/{file_label(name)}.png" for status, name in zip(out["status"], out["Name"])
    ]
    order = np.lexsort((out["RA"], out["status"] != "accepted"))
    return out[order]


def panel_size(major_arcsec: float) -> float:
    """1' unless the source's fitted ellipse would not fit comfortably."""
    for size in PANEL_STEPS:
        if 1.5 * major_arcsec <= size:
            return size
    return PANEL_STEPS[-1]


class Field:
    """The full-band image, rms map and all detections, loaded once."""

    def __init__(self, config: PipelineConfig, layout: StagePaths, srl: Table, gaul: Table, catalogue: Table):
        self.catalogue_ids = {int(i) for i in catalogue["Source_id"]}
        paths = stage01.input_paths(config)
        header = fits.getheader(paths["full_measurement"])
        self.data = np.squeeze(fits.getdata(paths["full_measurement"])).astype(np.float32)
        self.rms = np.squeeze(fits.getdata(stage01.map_paths(layout)["rms"])).astype(np.float32)
        self.wcs = WCS(header).celestial
        self.pixel_arcsec = float(np.mean(proj_plane_pixel_scales(self.wcs)) * 3600.0)
        self.beam = (header["BMAJ"] * 3600.0, header["BMIN"] * 3600.0, header["BPA"])
        self.srl = srl
        self.gaul = gaul
        self.coords = SkyCoord(srl["RA"], srl["DEC"], unit="deg")
        self.gaul_coords = SkyCoord(gaul["RA"], gaul["DEC"], unit="deg")


def offsets(centre: SkyCoord, coords: SkyCoord) -> tuple[np.ndarray, np.ndarray]:
    east, north = centre.spherical_offsets_to(coords)
    return east.to_value(u.arcsec), north.to_value(u.arcsec)


def sky_ellipse(east: float, north: float, major: float, minor: float, pa: float, **style) -> Ellipse:
    """Ellipse in (East, North) arcsec axes, with East increasing to the left.

    The major axis points along (sin PA, cos PA) in (E, N), i.e. at 90 - PA
    degrees from the +E data axis.
    """
    return Ellipse((east, north), width=major, height=minor, angle=90.0 - pa, facecolor="none", **style)


def plot_panel(field: Field, row, status_cut: float, destination: Path | BytesIO, *, review_status: str | None = None) -> None:
    centre = SkyCoord(row["RA"], row["DEC"], unit="deg")
    size = float(row["panel_arcsec"])
    npix = int(math.ceil(size / field.pixel_arcsec))
    cut = Cutout2D(field.data, centre, (npix, npix), wcs=field.wcs, mode="partial", fill_value=np.nan)
    rms_cut = Cutout2D(field.rms, centre, (npix, npix), wcs=field.wcs, mode="partial", fill_value=np.nan)
    local_rms = float(np.nanmedian(rms_cut.data))   # Jy/beam
    snr_map = cut.data / local_rms

    # Image extent in arcsec offsets from the source (East to the left).
    xc, yc = cut.wcs.world_to_pixel(centre)
    p = field.pixel_arcsec
    ny, nx = cut.data.shape
    extent = [(float(xc) + 0.5) * p, (float(xc) - nx + 0.5) * p, (-0.5 - float(yc)) * p, (ny - 0.5 - float(yc)) * p]

    peak_snr = float(np.nanmax(snr_map)) if np.isfinite(snr_map).any() else 5.0
    vmax = float(np.clip(peak_snr, 8.0, 60.0))
    figure, axis = plt.subplots(figsize=(4.4, 4.75))
    im = axis.imshow(snr_map, origin="lower", extent=extent, cmap="inferno", vmin=-3.0, vmax=vmax, interpolation="nearest")
    axis.contour(snr_map, levels=[-3.0], origin="lower", extent=extent, colors="deepskyblue", linewidths=0.6, linestyles="--")
    levels = [lvl for lvl in CONTOUR_LEVELS if lvl < np.nanmax(snr_map)] if np.isfinite(snr_map).any() else []
    if levels:
        axis.contour(snr_map, levels=levels, origin="lower", extent=extent, colors="white", linewidths=0.5)

    half = size / 2.0
    # Other detections in the field.
    near = centre.separation(field.coords).arcsec < half * math.sqrt(2) + 30
    for other in field.srl[near]:
        if int(other["Source_id"]) == int(row["Source_id"]):
            continue
        e, n = offsets(centre, SkyCoord(other["RA"], other["DEC"], unit="deg"))
        colour = "lime" if int(other["Source_id"]) in field.catalogue_ids else "silver"
        axis.add_patch(sky_ellipse(float(e), float(n), other["Maj"] * 3600, other["Min"] * 3600, other["PA"],
                                   edgecolor=colour, linewidth=0.8, linestyle=":"))
    # This source's Gaussians and the source ellipse.
    mine = np.asarray(field.gaul["Source_id"]) == int(row["Source_id"])
    for g in field.gaul[mine]:
        e, n = offsets(centre, SkyCoord(g["RA"], g["DEC"], unit="deg"))
        axis.add_patch(sky_ellipse(float(e), float(n), g["Maj"] * 3600, g["Min"] * 3600, g["PA"], edgecolor="cyan", linewidth=1.0))
        axis.plot(float(e), float(n), marker="+", color="cyan", ms=5, mew=0.8)
    if int(row["n_gaussians"]) > 1:
        axis.add_patch(sky_ellipse(0.0, 0.0, row["Maj_arcsec"], row["Min_arcsec"], row["PA_deg"],
                                   edgecolor="cyan", linewidth=0.8, linestyle="--"))

    # Beam and scale bar.
    bmaj, bmin, bpa = field.beam
    axis.add_patch(sky_ellipse(half - 0.12 * size, -half + 0.12 * size, bmaj, bmin, bpa,
                               edgecolor="white", linewidth=0.8, hatch="////"))
    bar = 10.0
    x0 = -half + 0.06 * size + bar
    axis.plot([x0, x0 - bar], [-half + 0.07 * size] * 2, color="white", lw=1.5)
    axis.text(x0 - bar / 2, -half + 0.09 * size, '10"', color="white", ha="center", va="bottom", fontsize=7)

    axis.set_xlim(half, -half)
    axis.set_ylim(-half, half)
    axis.set_xlabel(r"$\Delta\alpha$ (arcsec, East left)", fontsize=8)
    axis.set_ylabel(r"$\Delta\delta$ (arcsec)", fontsize=8)
    axis.tick_params(labelsize=7, color="white")
    axis.grid(False)
    colorbar = figure.colorbar(im, ax=axis, fraction=0.046, pad=0.02)
    colorbar.set_label(f"Image / panel median rms ({local_rms * 1e6:.1f} µJy/beam)", fontsize=7)
    colorbar.ax.tick_params(labelsize=7)

    if review_status is not None:
        status = review_status
    else:
        status = f"{row['reason']} · PB-scaled S/N {row['snr_scaled']:.3f}"
    ra_dec = centre.to_string("hmsdms", precision=2, sep=":")
    axis.set_title(
        f"{row['Name']}\n{status}\n"
        f"Peak / fit error {row['snr_peak']:.2f}   Peak / island rms {row['peak_over_isl_rms']:.2f}   PB {row['pb_response']:.3f}\n"
        f"Peak {row['Peak_flux_ujy']:.0f} µJy/beam   Total {row['Total_flux_ujy']:.0f} µJy   "
        f"T/P {row['total_over_peak']:.2f}   {row['S_Code']}, {row['n_gaussians']} Gaussian{'s' if row['n_gaussians'] != 1 else ''}"
        f"\nPyBDSF src {row['Source_id']} / isl {row['Isl_id']}",
        fontsize=7, loc="left",
    )
    figure.text(0.01, 0.005, f"{ra_dec}   panel {size / 60:g}'   contours ±3, 5, 10, 20, 40… × rms", fontsize=6, color="0.3")
    if isinstance(destination, Path):
        destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=PANEL_DPI, bbox_inches="tight", format="png")
    plt.close(figure)


def overview_sheets(index: Table, gallery: GalleryPaths) -> list[Path]:
    """Pages of SHEET_COLUMNS x SHEET_ROWS panels per status, for quick inspection."""
    outputs = []
    per_page = SHEET_COLUMNS * SHEET_ROWS
    gallery.sheets.mkdir(parents=True, exist_ok=True)
    for status in ("accepted", "dropped"):
        rows = index[index["status"] == status]
        pages = int(math.ceil(len(rows) / per_page))
        for page in range(pages):
            chunk = rows[page * per_page:(page + 1) * per_page]
            figure, axes = plt.subplots(SHEET_ROWS, SHEET_COLUMNS, figsize=(3.0 * SHEET_COLUMNS, 3.3 * SHEET_ROWS))
            for axis in axes.flat:
                axis.axis("off")
            for axis, row in zip(axes.flat, chunk):
                axis.imshow(plt.imread(gallery.root / row["file"]))
            figure.suptitle(f"{status}: page {page + 1} of {pages} ({len(rows)} sources, sorted by RA)", fontsize=12)
            figure.tight_layout(rect=(0, 0, 1, 0.98))
            out = gallery.sheets / f"overview_{status}_p{page + 1:02d}.png"
            figure.savefig(out, dpi=SHEET_DPI)
            plt.close(figure)
            outputs.append(out)
    return outputs


def run_gallery(config: PipelineConfig) -> int:
    layout = StagePaths.from_root(config.results_dir)
    status = stage01.stage_status(config)
    if status != "current":
        raise RuntimeError(f"Stage 01 is {status}; run --stage detection first")
    catalogs = stage01.catalog_paths(layout, config)
    srl = Table.read(catalogs["srl_fits"])
    gaul = Table.read(catalogs["gaul_fits"])
    catalogue = Table.read(catalogs["catalogue_fits"])

    # The overview map is drawn here too, so figure fixes do not need a PyBDSF rerun.
    stage01.plot_source_map(config, catalogue, layout, srl)

    gallery = GalleryPaths.from_layout(layout, config.selection_tag)
    for directory in (gallery.accepted, gallery.dropped):
        directory.mkdir(parents=True, exist_ok=True)
    field = Field(config, layout, srl, gaul, catalogue)
    pb_path = stage01.input_paths(config)["full_primary_beam"]
    pb = np.squeeze(fits.getdata(pb_path))
    index = detection_table(config, srl, gaul, catalogue, pb, field.wcs)
    expected = {gallery.root / name for name in index["file"]}
    for directory in (gallery.accepted, gallery.dropped):
        if set(directory.glob("*.png")) - expected:
            raise RuntimeError(f"Review obsolete panels in {directory} before regenerating the gallery")
    cut = config.catalog_selection.peak_snr_min
    print(f"Drawing {len(index)} panels ({np.sum(index['status'] == 'accepted')} accepted, "
          f"{np.sum(index['status'] == 'dropped')} dropped) into {config.portable_path(gallery.root)}")
    for k, row in enumerate(index, 1):
        plot_panel(field, row, cut, gallery.root / row["file"])
        if k % 25 == 0:
            print(f"  {k}/{len(index)}")
    index.write(gallery.index_csv, overwrite=True)
    index.write(gallery.index_fits, overwrite=True)
    sheets = overview_sheets(index, gallery)
    write_json(gallery.summary, {
        "panels": len(index),
        "accepted": int(np.sum(index["status"] == "accepted")),
        "dropped": int(np.sum(index["status"] == "dropped")),
        "extended_only_passing": int(np.sum(index["reason"] == "extended only")),
        "default_panel_arcsec": PANEL_ARCSEC,
        "enlarged_panels": int(np.sum(np.asarray(index["panel_arcsec"]) > PANEL_ARCSEC)),
        "image": config.portable_path(stage01.input_paths(config)["full_measurement"]),
        "scale": "PB-corrected image divided by the median PyBDSF rms in the panel",
        "overview_sheets": [config.portable_path(p) for p in sheets],
    })
    print(f"Done: index {config.portable_path(gallery.index_csv)}, {len(sheets)} overview sheets")
    return 0
