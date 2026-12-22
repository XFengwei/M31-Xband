"""Stage 04: one diagnostic figure per catalogue source.

Each figure has three rows:

1. **Image**: the native full band and the four sub-bands (common beam) around
   the source, with S/N contours, the beam, the fitted half-maximum ellipse,
   neighbouring catalogue sources and, for extended sources, the S/N >= 3 mask.
2. **Photometry**: the method A fit of the source's group (data with the
   masked pixels, model with the component ellipses, residual) and the
   aperture growth curve.
3. **Spectrum**: flux density against frequency for every method, the power
   law fitted to the adopted sub-band fluxes, and a summary of the class,
   sizes, fluxes and flags.

The method A fits are recomputed without Monte Carlo refits (the best fit
does not depend on them) and checked against the Stage 02 parameters.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, Ellipse
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table

from . import crowded as cr
from . import stage_02_photometry as stage02
from .common import StagePaths
from .spectral import fit_power_law

SUBBANDS = ("spw1", "spw2", "spw3", "spw4")
METHOD_STYLE = {"tmpl": ("o", "C0", "template fit"), "ap": ("s", "C1", "aperture"), "bdsf": ("^", "C2", "PyBDSF"),
                "adopt": ("*", "k", "adopted")}
CLASS_COLOUR = {"point": "C0", "marginally resolved": "C1", "resolved": "C3"}


def figure_name(name: str) -> str:
    """File-name-safe short name: 'M31X J004107.01+410413.1' -> 'J004107.01p410413.1'."""
    return str(name).replace("M31X ", "").replace("+", "p").replace(" ", "_")


def refit_groups(config, ctx) -> dict[str, Any]:
    """Recompute the Stage 02 method A fits (no Monte Carlo) and the native apertures."""
    from .stage_04_catalogue import without_monte_carlo

    phot = config.photometry
    cfg = without_monte_carlo(config, 0)
    native = ctx.native
    catalogue, gaul, srl_masks, single, source_class, positions = stage02.split_multi_component(ctx.catalogue, ctx.gaul, ctx.srl, native, phot)
    groups, bright = stage02.build_groups(catalogue, cfg)
    neighbours = stage02.neighbour_list(catalogue, srl_masks, bright, cfg, native.beam_geo, float(np.nanmedian(native.rms)))
    jobs = stage02.prepare_method_a(catalogue, gaul, groups, neighbours, native, ctx.kernel, cfg, single, source_class, positions)
    results = stage02.run_method_a(jobs, cfg.workers)
    per_source, _ = stage02.summarise_method_a(catalogue, groups, jobs, results, native)
    for entry in per_source.values():
        entry["native_beam_cov"] = native.beam_cov
    native_meas: dict[int, dict] = {}
    for g in np.unique(groups):
        members = list(np.nonzero(groups == g)[0])
        native_meas.update(stage02.measure_group_in_image(members, catalogue, per_source, neighbours, native, cfg, native=True))
    job_of = {c.source: job for job in jobs for c in job.components}

    # Same best fit as Stage 02?
    s2 = StagePaths.from_root(phot.results_dir, create=False)
    saved = json.loads((s2.metadata / "group_fits.json").read_text())
    max_abs, max_rel = 0.0, 0.0
    for job in jobs:
        before = np.asarray(saved[str(job.group)]["best_parameters"], float)
        after = np.asarray(results[job.group].params, float)
        if before.shape != after.shape:
            raise RuntimeError(f"group {job.group}: {after.size} parameters now, {before.size} in Stage 02")
        diff = np.abs(after - before)
        max_abs = max(max_abs, float(np.max(diff)))
        scale = np.maximum(np.abs(before), 1e-9)
        comps = slice(0, after.size - 3)  # the plane terms can be ~0
        max_rel = max(max_rel, float(np.max(diff[comps] / scale[comps])))
    return {
        "catalogue": catalogue,
        "jobs": jobs, "results": results, "native_meas": native_meas, "job_of": job_of, "neighbours": neighbours,
        "verification": {"n_groups": len(jobs), "max_abs_diff": max_abs, "max_rel_diff": max_rel},
    }


def _band_contexts(config) -> dict[str, Any]:
    phot = config.photometry
    layout = StagePaths.from_root(phot.results_dir, create=False)
    maps = stage02.common_beam_maps(phot, layout)
    return {label: stage02.ImageContext.load(label, maps[label], stage02.band_rms_map(layout, label)) for label in SUBBANDS}


def _segmentation(config) -> np.ndarray | None:
    phot = config.photometry
    layout = StagePaths.from_root(phot.results_dir, create=False)
    path = stage02.output_paths(phot, layout)["segmentation"]
    if not path.exists():
        return None
    with fits.open(path) as hdul:
        return np.asarray(hdul[1].data)


def _beam(axis, cut, beam_cov, colour="w"):
    major, minor, pa = cr.shape(beam_cov)
    e = cut.E.max() - 0.12 * (cut.E.max() - cut.E.min())
    n = cut.N.min() + 0.12 * (cut.N.max() - cut.N.min())
    axis.add_patch(Ellipse((e, n), minor, major, angle=-pa, fill=True, fc="none", ec=colour, hatch="////", lw=0.8))


def _image_panel(axis, ctx, coord, radius, title, row, others, seg, seg_value, beam_cov, show_ellipse):
    cut = ctx.cutout(coord, radius)
    finite = np.isfinite(cut.data)
    sigma = ctx.local_rms(cut, finite)
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = float(np.nanstd(cut.data))
    e0, n0 = ctx.offsets(cut, coord)
    centre = np.hypot(cut.E - float(e0[0]), cut.N - float(n0[0])) < max(6.0, 0.6 * radius)
    peak = float(np.nanmax(np.where(centre & finite, cut.data, np.nan))) if np.any(centre & finite) else 5 * sigma
    vmax = max(peak, 6 * sigma)
    stage02._panel_image(axis, cut, np.where(finite, cut.data, np.nan), title, -3 * sigma, vmax, 3 * sigma)
    levels = [lv * sigma for lv in (3, 5, 10, 20, 40, 80, 160, 320) if lv * sigma < vmax]
    if levels:
        axis.contour(cut.E, cut.N, np.where(finite, cut.data, 0.0), levels=levels, colors="gold", linewidths=0.5)
    if seg is not None and seg_value:
        on_cut = seg[cut.y0 : cut.y0 + cut.data.shape[0], cut.x0 : cut.x0 + cut.data.shape[1]] == seg_value
        if on_cut.any():
            axis.contour(cut.E, cut.N, on_cut.astype(float), levels=[0.5], colors="lime", linewidths=0.9)
    if show_ellipse:
        axis.add_patch(Ellipse((float(e0[0]), float(n0[0])), row["fit_fwhm_minor"], row["fit_fwhm_major"],
                               angle=-row["fit_fwhm_pa"], fill=False, color="C3", lw=1.0))
    if len(others):
        oe, on = ctx.offsets(cut, others)
        inside = (np.abs(oe) < radius) & (np.abs(on) < radius)
        for e, n in zip(np.asarray(oe)[inside], np.asarray(on)[inside]):
            axis.add_patch(Circle((e, n), 2.0, fill=False, color="c", lw=0.7))
    _beam(axis, cut, beam_cov)
    axis.set_xlim(cut.E.max(), cut.E.min())
    axis.set_ylim(cut.N.min(), cut.N.max())
    return sigma


def _photometry_panels(axes, m, row, fits_info, half_width):
    job = fits_info["job_of"][m]
    res = fits_info["results"][job.group]
    ap = fits_info["native_meas"][m]["ap"]
    cut = job.cut
    sigma = res.residual_rms if np.isfinite(res.residual_rms) and res.residual_rms > 0 else job.rms
    vmax = max(np.nanmax(np.where(job.fit_mask, cut.data, np.nan)), 5 * sigma)
    stage02._panel_image(axes[0], cut, np.where(np.isfinite(cut.data), cut.data, np.nan),
                         f"method A data (group of {len({c.source for c in job.components})}); grey = masked", -3 * sigma, vmax, 3 * sigma)
    axes[0].contourf(cut.E, cut.N, (~job.fit_mask).astype(float), levels=[0.5, 1.5], colors=["0.6"], alpha=0.45)
    roles = res.roles or ["main"] * len(job.components)
    stage02._panel_image(axes[1], cut, np.where(job.fit_mask, res.model, np.nan),
                         f"model: {row['fit_model']}, chi2r {res.chi2_red:.2f}", -3 * sigma, vmax, 3 * sigma)
    for k, (comp, role) in enumerate(zip(res.components or job.components, roles)):
        _, e, n, major, minor, pa = res.params[6 * k : 6 * k + 6]
        fmaj, fmin, fpa = cr.shape(cr.covariance(major, minor, pa))
        mine = comp.source == m
        axes[1].add_patch(Ellipse((e, n), fmin, fmaj, angle=-fpa, fill=False, lw=0.9 if mine else 0.6,
                                  color=("C9" if role == "diffuse" else "C3") if mine else "0.5",
                                  ls="--" if role == "diffuse" else "-"))
    resid = np.where(job.fit_mask, cut.data - res.model, np.nan)
    stage02._panel_image(axes[2], cut, resid, f"residual, rms {sigma * 1e6:.1f} µJy/beam", -5 * sigma, 5 * sigma)
    if ap.ok:
        for radius, style in ((ap.radius, "-"), (1.4 * ap.radius, ":"), (2.2 * ap.radius, ":")):
            axes[0].add_patch(Circle((ap.e, ap.n), radius, fill=False, color="C1", ls=style, lw=0.8))
    # Zoom onto the source: a group's fit window can be much larger than the source.
    ce, cn = (ap.e, ap.n) if ap.ok else (0.0, 0.0)
    w = max(half_width, 1.6 * ap.radius if ap.ok else 0.0)
    for axis in axes[:3]:
        axis.set_xlim(min(cut.E.max(), ce + w), max(cut.E.min(), ce - w))
        axis.set_ylim(max(cut.N.min(), cn - w), min(cut.N.max(), cn + w))
        axis.set_xlabel("ΔE [arcsec]", fontsize=6)
    axes[0].set_ylabel("ΔN [arcsec]", fontsize=6)
    ax = axes[3]
    if ap.ok and ap.growth_r is not None and len(ap.growth_r):
        norm = ap.flux_raw if ap.flux_raw else 1.0
        ax.plot(ap.growth_r, np.asarray(ap.growth_s) / norm, color="C1")
        ax.axvline(ap.radius, color="C1", lw=0.8)
        if np.isfinite(ap.r50):
            ax.axvline(ap.r50, color="0.5", lw=0.6, ls=":")
        ax.axhline(1.0, color="0.5", lw=0.6)
        ax.axhline(0.5, color="0.5", lw=0.6, ls=":")
        ax.set_title(f"aperture: r = {ap.radius:.1f}\", correction {ap.correction:.2f}", fontsize=7)
    else:
        ax.text(0.5, 0.5, "no valid aperture", ha="center", va="center", transform=ax.transAxes, fontsize=8)
    ax.set_xlabel("radius [arcsec]", fontsize=7)
    ax.set_ylabel("S(<r) / S(aperture)", fontsize=7)
    ax.tick_params(labelsize=6)


def _spectrum_panel(ax, row):
    nu_sub = np.array([row[f"nu_{b}"] for b in SUBBANDS], float)
    for k, (method, (marker, colour, label)) in enumerate(METHOD_STYLE.items()):
        s = np.array([row[f"{b}_{method}_flux"] for b in SUBBANDS], float) * 1e3
        e = np.array([row[f"{b}_{method}_err"] for b in SUBBANDS], float) * 1e3
        ok = np.isfinite(s) & (s > 0)
        if ok.any():
            ax.errorbar(nu_sub[ok] * (1 + 0.006 * (k - 1.5)), s[ok], yerr=e[ok], fmt=marker, color=colour, ms=6 if method == "adopt" else 4,
                        capsize=2, lw=0.8, label=label, zorder=3 if method == "adopt" else 2)
        sf, ef = float(row[f"fullband_{method}_flux"]) * 1e3, float(row[f"fullband_{method}_err"]) * 1e3
        if np.isfinite(sf) and sf > 0:
            ax.errorbar(float(row["nu_fullband"]) * (1 + 0.006 * (k - 1.5)), sf, yerr=ef, fmt=marker, mfc="none", color=colour,
                        ms=6 if method == "adopt" else 4, capsize=2, lw=0.6, alpha=0.8)
    s = np.array([row[f"{b}_adopt_flux"] for b in SUBBANDS], float)
    e = np.array([row[f"{b}_adopt_err"] for b in SUBBANDS], float)
    fit = fit_power_law(nu_sub, s, e)
    if np.isfinite(fit.alpha):
        grid = np.linspace(8.0, 12.0, 50)
        ax.plot(grid, np.exp(fit.intercept) * grid**fit.alpha * 1e3, "k-", lw=1,
                label=f"power law, α = {row['adopt_alpha_all_8p5_11p5']:.2f} ± {row['adopt_E_alpha_all_8p5_11p5']:.2f}")
    ax.set_xlim(7.9, 12.3)
    low, high = ax.get_ylim()
    ax.set_ylim(min(0.0, low), high)
    ax.set_xlabel("frequency [GHz] (open symbols: full band)", fontsize=8)
    ax.set_ylabel("flux density [mJy]", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5, loc="best")
    ax.set_title("Spectrum: sub-bands at the common 4.2\" beam", fontsize=8)


def _fmt(value, digits=2, scale=1.0):
    value = float(value) * scale
    return "—" if not np.isfinite(value) else f"{value:.{digits}f}"


def _text_panel(ax, row, cls):
    ax.axis("off")
    morph = [name for flag, name in (("morph_extended", "extended (visual, S/N mask)"), ("in_cluster", f"cluster member, {int(cls['n_in_cluster'])} in {cls['cluster_name']}"),
                                     ("morph_core_diffuse", "core + diffuse"), ("near_bright_source", "near bright source"))
             if bool(cls[flag])]
    lines = [
        ("Size class", str(cls["size_class"])),
        ("Morphology", ", ".join(morph) or "—"),
        ("Observed size", f"{_fmt(cls['size_obs_arcsec'], 1)}\" = {_fmt(cls['size_obs_beams'], 2)} beams ({cls['size_obs_basis']})"),
        ("Area / beam", f"{_fmt(cls['area_ratio'])} (point-source limit {_fmt(cls['area_ratio_point_limit'])})"
         if np.isfinite(float(cls["area_ratio"])) else "— (not a single Gaussian)"),
        ("Deconvolved", f"{_fmt(row['fit_dc_major'], 1)} ± {_fmt(row['fit_dc_major_err'], 1)}\" × {_fmt(row['fit_dc_minor'], 1)} ± {_fmt(row['fit_dc_minor_err'], 1)}\""),
        ("S/N, PB", f"{_fmt(row['snr_peak'], 1)}, {_fmt(row['pb_response'])}  ({row['selection']})"),
        ("S 10 GHz", f"{_fmt(row['fullband_adopt_flux'], 3, 1e3)} ± {_fmt(row['fullband_adopt_err'], 3, 1e3)} mJy "
         f"(methods {_fmt(row['fullband_methods_lo'], 3, 1e3)}–{_fmt(row['fullband_methods_hi'], 3, 1e3)})"),
        ("Fit (native)", f"{_fmt(row['fit_flux'], 3, 1e3)} ± {_fmt(row['fit_flux_err'], 3, 1e3)} mJy, {row['n_components']} comp., {row['fit_model']}"),
        ("α (8.5–11.5)", f"{_fmt(row['adopt_alpha_all_8p5_11p5'])} ± {_fmt(row['adopt_E_alpha_all_8p5_11p5'])}, "
         f"χ²r {_fmt(row['adopt_chi2red_alpha_all_8p5_11p5'], 1)}"),
    ]
    flags = []
    if bool(row["fit_size_at_limit"]):
        flags.append("size at fit limit")
    if bool(row["adopt_passes_upturn_level_1"]):
        flags.append("11.5 GHz upturn")
    if bool(row["adopt_AME_candidate"]):
        flags.append("AME candidate")
    if float(row["edge_fraction"]) > 0:
        flags.append(f"edge {float(row['edge_fraction']):.0%}")
    lines.append(("Flags", ", ".join(flags) or "—"))
    if bool(row["has_diffuse"]):
        lines.append(("Diffuse", f"{_fmt(row['diffuse_fit_flux'], 3, 1e3)} mJy, FWHM {_fmt(row['diffuse_fit_fwhm_major'], 1)}\""))
    if bool(row["has_mask"]):
        lines.append(("S/N ≥ 3 mask", f"{_fmt(row['mask_flux'], 3, 1e3)} mJy, {_fmt(row['mask_area'], 0)} arcsec²"))
    y = 0.98
    for key, value in lines:
        ax.text(0.0, y, key, fontsize=7.5, fontweight="bold", va="top", transform=ax.transAxes)
        ax.text(0.27, y, value, fontsize=7.5, va="top", transform=ax.transAxes, wrap=True)
        y -= 0.085


def source_figure(config, row, cls, m, fits_info, native, bands, catalogue_coords, seg) -> plt.Figure:
    coord = SkyCoord(float(row["RA"]), float(row["DEC"]), unit="deg")
    size = float(cls["size_obs_arcsec"]) if np.isfinite(float(cls["size_obs_arcsec"])) else 5.0
    radius = float(np.clip(max(config.diagnostics["min_radius_arcsec"], config.diagnostics["size_factor"] * size), 10, 90))
    others = catalogue_coords[np.arange(len(catalogue_coords)) != m]
    seg_value = m + 1 if bool(row["has_mask"]) else 0

    fig = plt.figure(figsize=(13, 10))
    gs = GridSpec(3, 5, figure=fig, height_ratios=[1, 1, 1.15], hspace=0.38, wspace=0.28, top=0.91, bottom=0.05, left=0.05, right=0.98)
    native_beam = cr.shape(native.beam_cov)
    _image_panel(fig.add_subplot(gs[0, 0]), native, coord, radius,
                 f"full band 10.0 GHz, native {native_beam[0]:.2f}\"×{native_beam[1]:.2f}\"", row, others, seg, seg_value, native.beam_cov, True)
    for k, label in enumerate(SUBBANDS, start=1):
        ctx = bands[label]
        _image_panel(fig.add_subplot(gs[0, k]), ctx, coord, radius, f"{label} {ctx.frequency_ghz:.1f} GHz, 4.2\" beam",
                     row, others, seg, seg_value, ctx.beam_cov, False)
    _photometry_panels([fig.add_subplot(gs[1, k]) for k in range(4)], m, row, fits_info, max(12.0, 1.2 * size))
    _spectrum_panel(fig.add_subplot(gs[2, 0:3]), row)
    _text_panel(fig.add_subplot(gs[2, 3:5]), row, cls)
    colour = CLASS_COLOUR.get(str(cls["size_class"]), "k")
    fig.suptitle(f"{row['Name']}    RA {float(row['RA']):.5f}  Dec {float(row['DEC']):.5f}    ", fontsize=12, x=0.02, ha="left", y=0.995)
    fig.text(0.98, 0.985, str(cls["size_class"]), color=colour, fontsize=12, fontweight="bold", ha="right", va="top")
    fig.text(0.02, 0.962, "Row 1: images (asinh; contours 3, 5, 10, 20… σ; red: fitted half-maximum ellipse; cyan: other catalogue sources; "
             "green: S/N ≥ 3 mask).  Row 2: method A fit and aperture (orange: aperture and background annulus).  Row 3: spectrum.",
             fontsize=7, color="0.3")
    return fig


def make_diagnostics(config, ctx, table: Table, components: Table, classes: Table, env: dict, layout: StagePaths) -> tuple[dict, list[Path]]:
    fits_info = refit_groups(config, ctx)
    print(f"  refit: {fits_info['verification']}", flush=True)
    bands = _band_contexts(config)
    seg = _segmentation(config)
    catalogue = fits_info["catalogue"]  # the photometry catalogue (multi-component sources split)
    row_of = {str(n): i for i, n in enumerate(catalogue["Name"])}
    catalogue_coords = SkyCoord(catalogue["RA"], catalogue["DEC"], unit="deg")
    out_dir = layout.figures / "sources"
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = config.diagnostics.get("format", "jpg")
    # Remove figures of sources no longer in the catalogue (e.g. split parents).
    current = {f"{figure_name(n)}.{fmt}" for n in table["Name"]}
    for stale in out_dir.glob(f"*.{fmt}"):
        if stale.name not in current:
            stale.unlink()
    dpi = int(config.diagnostics.get("dpi", 100))
    check = (np.asarray(classes["size_class"]) == "resolved") & ~np.asarray(classes["morph_extended"], bool)
    paths: list[Path] = []
    qa_path = layout.figures / "qa_resolved_not_extended.pdf"
    with PdfPages(qa_path) as pdf:
        for i, row in enumerate(table):
            m = row_of[str(row["Name"])]
            fig = source_figure(config, row, classes[i], m, fits_info, ctx.native, bands, catalogue_coords, seg)
            path = out_dir / f"{figure_name(row['Name'])}.{fmt}"
            kwargs = {"pil_kwargs": {"quality": 85, "optimize": True}} if fmt in ("jpg", "jpeg") else {}
            fig.savefig(path, dpi=dpi, **kwargs)
            if check[i]:
                pdf.savefig(fig)
            plt.close(fig)
            paths.append(path)
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(table)} figures", flush=True)
    return fits_info["verification"], paths + [qa_path]
