"""Injection-recovery test of the Stage 02 photometry.

Gaussian sources of known flux density, intrinsic size, position angle and
spectral index are added to copies of the real native full-band and
common-beam images, in empty areas.  A fraction are placed as pairs one to
two common beams apart to test the deblending.  Each injected source gets
initial guesses perturbed from the truth (as PyBDSF would supply them), and
the full Stage 02 measurement chain (grouping, method A with Monte Carlo
errors, method B, templates in every band) is run on them.  Detection is
not tested here; that is Stage 03.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
import astropy.units as u

from . import crowded as cr


def _draw_positions(rng, valid: np.ndarray, ctx, avoid: SkyCoord, n: int, min_sep_real: float, min_sep_inj: float) -> SkyCoord:
    ys, xs = np.nonzero(valid)
    chosen: list[SkyCoord] = []
    attempts = 0
    while len(chosen) < n:
        attempts += 1
        if attempts > 500 * n:
            raise RuntimeError("Could not place the requested injected sources")
        k = rng.integers(xs.size)
        coord = ctx.wcs.pixel_to_world(xs[k] + rng.uniform(-0.5, 0.5), ys[k] + rng.uniform(-0.5, 0.5))
        if len(avoid) and np.min(coord.separation(avoid).arcsec) < min_sep_real:
            continue
        if chosen and np.min(coord.separation(SkyCoord(chosen)).arcsec) < min_sep_inj:
            continue
        chosen.append(coord)
    return SkyCoord(chosen)


def run_injection_test(stage, config, native, bands: dict, kernel: np.ndarray, real_srl: Table, settings: dict[str, Any]) -> tuple[Table, dict]:
    """Inject, measure with the Stage 02 functions, and compare with the truth.

    ``stage`` is the stage_02_photometry module (passed in to avoid an import
    cycle); ``native`` and ``bands`` are its ImageContext objects.
    """
    rng = np.random.default_rng(settings["seed"])
    n_single, n_pairs = int(settings["n_single"]), int(settings["n_pairs"])
    lo, hi = settings["flux_range_ujy"]
    size_lo, size_hi = settings["intrinsic_fwhm_range_arcsec"]
    sep_lo, sep_hi = settings["pair_separation_beams"]
    alpha_lo, alpha_hi = settings["alpha_range"]
    nu0 = 10.0
    beam = config.target_major_arcsec

    # Usable area: finite in every image, away from the mosaic edge.
    valid = np.isfinite(native.data)
    for ctx in bands.values():
        valid &= np.isfinite(ctx.data)
    from scipy.ndimage import distance_transform_edt

    valid = distance_transform_edt(valid) * math.sqrt(abs(np.linalg.det(native.matrix))) > 40.0
    real = SkyCoord(real_srl["RA"], real_srl["DEC"], unit="deg")
    anchors = _draw_positions(rng, valid, native, real, n_single + n_pairs, 40.0, 60.0)

    truth = []
    for k, anchor in enumerate(anchors):
        members = [anchor]
        if k >= n_single:
            sep = rng.uniform(sep_lo, sep_hi) * beam
            angle = rng.uniform(0, 2 * math.pi)
            members.append(anchor.spherical_offsets_by(sep * math.sin(angle) * u.arcsec, sep * math.cos(angle) * u.arcsec))
        for coord in members:
            major = rng.uniform(size_lo, size_hi)
            minor = major * rng.uniform(0.4, 1.0)
            truth.append({
                "coord": coord,
                "flux": 10 ** rng.uniform(math.log10(lo), math.log10(hi)) * 1e-6,
                "major": major,
                "minor": minor,
                "pa": rng.uniform(-90, 90),
                "alpha": rng.uniform(alpha_lo, alpha_hi),
                "pair": k >= n_single,
                "group_truth": k,
            })

    # Inject into copies of every image.
    def injected(ctx, nu_ghz: float | None):
        data = ctx.data.copy()
        for t in truth:
            intrinsic = cr.covariance(t["major"], t["minor"], t["pa"]) if t["major"] > 0 else np.zeros((2, 2))
            cov = intrinsic + ctx.beam_cov
            flux = t["flux"] * ((nu_ghz / nu0) ** t["alpha"] if nu_ghz else 1.0)
            cut = ctx.cutout(t["coord"], 4 * cr.shape(cov)[0] + 5)
            e, n = ctx.offsets(cut, t["coord"])
            model = cr.gaussian(cut.E, cut.N, flux / cr.flux_per_peak(cov, ctx.beam_cov), float(e[0]), float(n[0]), cov)
            ys = slice(cut.y0, cut.y0 + model.shape[0])
            xs = slice(cut.x0, cut.x0 + model.shape[1])
            data[ys, xs] += model
        return replace(ctx, data=data)

    native_inj = injected(native, None)
    bands_inj = {label: injected(ctx, ctx.frequency_ghz) for label, ctx in bands.items()}

    # Catalogue and component list as PyBDSF would give them: perturbed truth.
    rows, gaul_rows = [], []
    beam_major, beam_minor, _ = cr.shape(native.beam_cov)
    for i, t in enumerate(truth):
        intrinsic = cr.covariance(t["major"], t["minor"], t["pa"]) if t["major"] > 0 else np.zeros((2, 2))
        fmaj, fmin, fpa = cr.shape(intrinsic + native.beam_cov)
        peak = t["flux"] / cr.flux_per_peak(intrinsic + native.beam_cov, native.beam_cov)
        jitter = SkyCoord(t["coord"].ra.deg + rng.normal(0, 0.3) / 3600 / math.cos(t["coord"].dec.rad), t["coord"].dec.deg + rng.normal(0, 0.3) / 3600, unit="deg")
        guess_maj = fmaj * rng.uniform(0.8, 1.25)
        guess_min = min(fmin * rng.uniform(0.8, 1.25), guess_maj)
        rows.append({"Name": f"INJ{i:03d}", "Source_id": i, "RA": jitter.ra.deg, "DEC": jitter.dec.deg,
                     "Peak_flux": peak * rng.uniform(0.7, 1.3), "Maj": guess_maj, "Min": guess_min, "PA": fpa,
                     "DC_Maj": t["major"], "S_Code": "S", "snr_peak": 0.0, "pb_response": 1.0, "Isl_id": i})
        gaul_rows.append({"Source_id": i, "RA": jitter.ra.deg, "DEC": jitter.dec.deg, "Peak_flux": peak * rng.uniform(0.7, 1.3),
                          "Maj": guess_maj / 3600, "Min": guess_min / 3600, "PA": fpa})
    catalogue = Table(rows=rows)
    gaul = Table(rows=gaul_rows)
    empty_srl = Table(names=("RA", "DEC"), dtype=(float, float))

    fit_cfg = replace(config.gaussian_fit, n_monte_carlo=int(settings["n_monte_carlo"]), seed=int(settings["seed"]))
    cfg = replace(config, gaussian_fit=fit_cfg)
    groups, bright = stage.build_groups(catalogue, cfg)
    neighbours = stage.neighbour_list(catalogue, empty_srl, bright, cfg, native.beam_geo, float(np.nanmedian(native.rms)))
    jobs = stage.prepare_method_a(catalogue, gaul, groups, neighbours, native_inj, kernel, cfg)
    results = stage.run_method_a(jobs, cfg.workers)
    per_source, _ = stage.summarise_method_a(catalogue, groups, jobs, results, native_inj)
    for entry in per_source.values():
        entry["native_beam_cov"] = native.beam_cov
    native_meas, band_meas = {}, {label: {} for label in bands_inj}
    for g in np.unique(groups):
        members = list(np.nonzero(groups == g)[0])
        native_meas.update(stage.measure_group_in_image(members, catalogue, per_source, neighbours, native_inj, cfg, native=True))
        for label, ctx in bands_inj.items():
            band_meas[label].update(stage.measure_group_in_image(members, catalogue, per_source, neighbours, ctx, cfg, native=False))

    out = Table()
    out["Name"] = catalogue["Name"]
    out["pair"] = [t["pair"] for t in truth]
    out["group_size"] = [per_source[i]["group_size"] for i in range(len(truth))]
    out["true_flux"] = [t["flux"] for t in truth]
    out["true_dc_major"] = [t["major"] for t in truth]
    out["true_dc_minor"] = [t["minor"] for t in truth]
    out["true_alpha"] = [t["alpha"] for t in truth]
    out["fit_flux"] = [per_source[i]["best"]["flux"] for i in range(len(truth))]
    out["fit_flux_err"] = [per_source[i]["errors"]["flux"] for i in range(len(truth))]
    out["fit_dc_major"] = [per_source[i]["best"]["dc_major"] for i in range(len(truth))]
    out["fit_dc_major_err"] = [per_source[i]["errors"]["dc_major"] for i in range(len(truth))]
    out["apn_flux"] = [native_meas[i]["ap"].flux for i in range(len(truth))]
    out["apn_flux_err"] = [native_meas[i]["ap"].error for i in range(len(truth))]
    labels = list(bands_inj)
    sub = [label for label in labels if label != "fullband"]
    nus = np.array([bands_inj[label].frequency_ghz for label in sub])
    for method in ("tmpl", "ap"):
        fluxes = np.array([[band_meas[label][i][f"{method}_flux"] if method == "tmpl" else band_meas[label][i]["ap"].flux for label in sub] for i in range(len(truth))])
        errors = np.array([[band_meas[label][i]["tmpl_err"] if method == "tmpl" else band_meas[label][i]["ap"].error for label in sub] for i in range(len(truth))])
        true_band = np.array([[t["flux"] * (nu / nu0) ** t["alpha"] for nu in nus] for t in truth])
        out[f"{method}_band_ratio_median"] = np.nanmedian(fluxes / true_band, axis=1)
        out[f"{method}_band_pull_median"] = np.nanmedian((fluxes - true_band) / errors, axis=1)
        from .spectral import fit_power_law

        alphas = [fit_power_law(nus, fluxes[i], errors[i]) for i in range(len(truth))]
        out[f"{method}_alpha"] = [a.alpha for a in alphas]
        out[f"{method}_alpha_err"] = [a.alpha_error for a in alphas]

    def stats(values):
        v = np.asarray(values, float)
        v = v[np.isfinite(v)]
        return {"n": int(v.size), "median": float(np.median(v)) if v.size else np.nan,
                "p16": float(np.percentile(v, 16)) if v.size else np.nan, "p84": float(np.percentile(v, 84)) if v.size else np.nan}

    summary: dict[str, Any] = {"n_injected": len(out), "n_in_pairs": int(np.sum(out["pair"])), "settings": settings}
    for subset, sel in (("isolated", ~np.asarray(out["pair"])), ("pairs", np.asarray(out["pair"]))):
        t = out[sel]
        summary[subset] = {
            "fit_flux_ratio": stats(t["fit_flux"] / t["true_flux"]),
            "fit_flux_pull": stats((t["fit_flux"] - t["true_flux"]) / t["fit_flux_err"]),
            "apn_flux_ratio": stats(t["apn_flux"] / t["true_flux"]),
            "apn_flux_pull": stats((t["apn_flux"] - t["true_flux"]) / t["apn_flux_err"]),
            "dc_major_diff_arcsec": stats(t["fit_dc_major"] - t["true_dc_major"]),
            "dc_major_pull": stats((t["fit_dc_major"] - t["true_dc_major"]) / t["fit_dc_major_err"]),
            "tmpl_band_ratio": stats(t["tmpl_band_ratio_median"]),
            "tmpl_band_pull": stats(t["tmpl_band_pull_median"]),
            "ap_band_ratio": stats(t["ap_band_ratio_median"]),
            "tmpl_alpha_diff": stats(t["tmpl_alpha"] - t["true_alpha"]),
            "tmpl_alpha_pull": stats((t["tmpl_alpha"] - t["true_alpha"]) / t["tmpl_alpha_err"]),
            "ap_alpha_diff": stats(t["ap_alpha"] - t["true_alpha"]),
        }
    return out, summary

