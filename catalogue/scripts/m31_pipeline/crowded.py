"""Photometry of overlapping, mildly resolved sources.

Adapted from the method used for the MeerKAT knots of IRAS 16060-5146 and
made automatic for a whole catalogue:

* sources closer than a few beams, or inside each other's background
  annulus, form a *group* and are always measured together; every other
  source, every faint PyBDSF detection and the bright sources are masked;
* method A: joint fit of one elliptical Gaussian per PyBDSF component plus a
  planar background, with Monte Carlo errors from beam-correlated noise;
* method B: aperture photometry with iterative re-centring, a ramped edge,
  a masked background annulus at 1.4-2.2 aperture radii, a growth curve and
  an aperture correction computed from the method A model;
* in other bands: fixed-shape templates (method A intrinsic shapes convolved
  with the band beam) fitted by linear least squares, all templates of a
  group together with a plane.

Conventions: geometry is done in tangent-plane offsets (East, North) in
arcsec; sizes are FWHM; position angles run from North through East;
the integrated flux of a Gaussian of peak A (Jy/beam) is
S = A * sqrt(det C_source) / sqrt(det C_beam) = A * maj * min / (bmaj * bmin).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
from astropy.stats import sigma_clipped_stats
from scipy.optimize import least_squares
from scipy.signal import oaconvolve

FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
PLANE_SCALE_ARCSEC = 30.0


# ---------------------------------------------------------------------------
# Gaussian geometry
# ---------------------------------------------------------------------------


def covariance(major: float, minor: float, pa_deg: float) -> np.ndarray:
    """Covariance (arcsec^2) in (East, North) of a Gaussian with FWHM axes."""
    pa = math.radians(pa_deg)
    u = np.array([math.sin(pa), math.cos(pa)])
    v = np.array([-math.cos(pa), math.sin(pa)])
    return (major * FWHM_TO_SIGMA) ** 2 * np.outer(u, u) + (minor * FWHM_TO_SIGMA) ** 2 * np.outer(v, v)


def shape(cov: np.ndarray) -> tuple[float, float, float]:
    """FWHM major, minor and PA (North through East, in [-90, 90)) of a covariance.

    Negative eigenvalues (an unresolved axis after deconvolution) give zero.
    """
    values, vectors = np.linalg.eigh(cov)
    major_vector = vectors[:, 1]
    pa = math.degrees(math.atan2(major_vector[0], major_vector[1]))
    pa = (pa + 90.0) % 180.0 - 90.0
    to_fwhm = 1.0 / FWHM_TO_SIGMA
    return (
        float(math.sqrt(max(values[1], 0.0)) * to_fwhm),
        float(math.sqrt(max(values[0], 0.0)) * to_fwhm),
        float(pa),
    )


def deconvolve(fitted: np.ndarray, beam: np.ndarray) -> tuple[float, float, float, bool, bool]:
    """Intrinsic size: subtract the beam covariance (exact for any PAs).

    Returns major, minor, PA and whether each axis is resolved (positive
    eigenvalue after subtraction).
    """
    intrinsic = fitted - beam
    values = np.linalg.eigvalsh(intrinsic)
    major, minor, pa = shape(intrinsic)
    return major, minor, pa, bool(values[1] > 0), bool(values[0] > 0)


def intrinsic_covariance(fitted: np.ndarray, beam: np.ndarray) -> np.ndarray:
    """Deconvolved covariance with unresolved axes set to zero."""
    values, vectors = np.linalg.eigh(fitted - beam)
    return vectors @ np.diag(np.clip(values, 0.0, None)) @ vectors.T


def gaussian(E: np.ndarray, N: np.ndarray, peak: float, e0: float, n0: float, cov: np.ndarray) -> np.ndarray:
    inverse = np.linalg.inv(cov)
    dE = E - e0
    dN = N - n0
    q = inverse[0, 0] * dE * dE + 2.0 * inverse[0, 1] * dE * dN + inverse[1, 1] * dN * dN
    return peak * np.exp(-0.5 * q)


def flux_per_peak(cov: np.ndarray, beam: np.ndarray) -> float:
    """Integrated flux (Jy) of a Gaussian with peak 1 Jy/beam."""
    return float(math.sqrt(np.linalg.det(cov) / np.linalg.det(beam)))


# ---------------------------------------------------------------------------
# Cutouts in (East, North)
# ---------------------------------------------------------------------------


@dataclass
class Cutout:
    """A square image section with East/North offsets about a centre pixel."""

    data: np.ndarray
    E: np.ndarray
    N: np.ndarray
    x0: int
    y0: int
    center_pix: tuple[float, float]
    matrix: np.ndarray  # arcsec per pixel: (E, N) = matrix @ (dx, dy)
    pixel_area_arcsec2: float
    beam_cov: np.ndarray
    beam_area_pix: float

    def offsets(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = np.vstack([np.asarray(x, float) - self.center_pix[0], np.asarray(y, float) - self.center_pix[1]])
        e, n = self.matrix @ d
        return e, n

    def pixels(self, E: np.ndarray, N: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dx, dy = np.linalg.solve(self.matrix, np.vstack([np.atleast_1d(E), np.atleast_1d(N)]))
        return dx + self.center_pix[0], dy + self.center_pix[1]


def make_cutout(image: np.ndarray, wcs_matrix_arcsec: np.ndarray, beam_cov: np.ndarray, center_xy: tuple[float, float], radius_arcsec: float) -> Cutout:
    pixel_arcsec = math.sqrt(abs(np.linalg.det(wcs_matrix_arcsec)))
    half = int(math.ceil(radius_arcsec / pixel_arcsec)) + 2
    xc, yc = center_xy
    x0 = max(int(round(xc)) - half, 0)
    y0 = max(int(round(yc)) - half, 0)
    x1 = min(int(round(xc)) + half + 1, image.shape[1])
    y1 = min(int(round(yc)) + half + 1, image.shape[0])
    data = np.array(image[y0:y1, x0:x1], dtype=float)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.vstack([(xx - xc).ravel(), (yy - yc).ravel()])
    E, N = (wcs_matrix_arcsec @ d).reshape(2, *data.shape)
    beam_area_arcsec2 = 2.0 * math.pi * math.sqrt(np.linalg.det(beam_cov))
    return Cutout(
        data=data,
        E=E,
        N=N,
        x0=x0,
        y0=y0,
        center_pix=(float(xc), float(yc)),
        matrix=wcs_matrix_arcsec,
        pixel_area_arcsec2=pixel_arcsec**2,
        beam_cov=beam_cov,
        beam_area_pix=beam_area_arcsec2 / pixel_arcsec**2,
    )


def circle_mask(cut: Cutout, centers: list[tuple[float, float]], radii: list[float]) -> np.ndarray:
    """True inside any of the circles (East/North centre, radius in arcsec)."""
    mask = np.zeros(cut.data.shape, dtype=bool)
    for (e, n), r in zip(centers, radii):
        mask |= (cut.E - e) ** 2 + (cut.N - n) ** 2 < r * r
    return mask


# ---------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------


def friends_of_friends(n: int, linked) -> np.ndarray:
    """Group labels from a symmetric ``linked(i, j)`` predicate."""
    labels = -np.ones(n, dtype=int)
    current = 0
    for start in range(n):
        if labels[start] >= 0:
            continue
        stack = [start]
        labels[start] = current
        while stack:
            i = stack.pop()
            for j in range(n):
                if labels[j] < 0 and linked(i, j):
                    labels[j] = current
                    stack.append(j)
        current += 1
    return labels


# ---------------------------------------------------------------------------
# Method A: joint Gaussian fit with Monte Carlo errors
# ---------------------------------------------------------------------------


@dataclass
class ComponentGuess:
    source: int
    peak: float
    e: float
    n: float
    major: float
    minor: float
    pa: float
    fixed_geometry: bool = False
    beam_shape: bool = False
    intrinsic_limit: float | None = None
    diffuse: bool = False


@dataclass
class GroupFitInput:
    group: int
    cut: Cutout
    fit_mask: np.ndarray  # True = pixel used
    rms: float
    components: list[ComponentGuess]
    centroid_bound_arcsec: list[float]
    min_fwhm: float
    max_fwhm: list[float]  # per component
    n_monte_carlo: int
    seed: int
    noise_kernel: np.ndarray
    restart_shape: tuple[float, float, float] | None = None  # (major, minor, pa) of the second start
    # Compact + diffuse decomposition (see _decompose).  ``decompose`` maps a
    # source index to the (E, N) offset of its catalogue position; only
    # single-component, non-extended sources are listed.
    decompose: dict = field(default_factory=dict)
    given_sources: tuple = ()  # sources whose components were given by position (overrides)
    beam_cov: np.ndarray | None = None
    peak_capture_sigma: float = 2.0
    peak_search_radius: float = 1.5  # arcsec
    compact_max_fwhm: float = 4.6  # arcsec
    window_max_fwhm: float = 20.0  # arcsec
    diffuse_snr_min: float = 3.0
    noise_area_pix: float = 1.0  # pixels per independent noise sample


@dataclass
class GroupFitResult:
    group: int
    params: np.ndarray
    plane: np.ndarray
    samples: np.ndarray  # (n_mc, n_params incl. plane)
    residual_rms: float
    chi2_red: float
    n_pix: int
    success: bool
    message: str
    model: np.ndarray = field(repr=False, default=None)
    size_at_limit: list = field(default_factory=list)  # per component: major axis at its upper bound
    components: list = field(default_factory=list)  # final components (a diffuse one may be added)
    roles: list = field(default_factory=list)  # per component: "main", "compact" or "diffuse"
    choice: dict = field(default_factory=dict)  # per decomposed source: chosen model and diagnostics


def _unpack(theta: np.ndarray, n_comp: int) -> tuple[np.ndarray, np.ndarray]:
    return theta[: 6 * n_comp].reshape(n_comp, 6), theta[6 * n_comp :]


def group_model(theta: np.ndarray, n_comp: int, E: np.ndarray, N: np.ndarray) -> np.ndarray:
    comps, plane = _unpack(theta, n_comp)
    model = plane[0] + plane[1] * E / PLANE_SCALE_ARCSEC + plane[2] * N / PLANE_SCALE_ARCSEC
    for peak, e0, n0, major, minor, pa in comps:
        model = model + gaussian(E, N, peak, e0, n0, covariance(major, minor, pa))
    return model


def _fit_once(theta0, lower, upper, n_comp, E, N, data, rms, intrinsic=(), beam=None):
    # Optimise intrinsic axes, but expose observed shapes to all measurements.
    def observed(theta):
        if not intrinsic:
            return theta
        result = theta.copy()
        for j in intrinsic:
            result[j:j+3] = shape(beam + covariance(*theta[j:j+3]))
        return result
    def residual(theta):
        return (group_model(observed(theta), n_comp, E, N) - data) / rms

    free = lower != upper
    if not free.all():
        def expand(values):
            theta = lower.copy()
            theta[free] = values
            return theta
        fit = least_squares(lambda values: residual(expand(values)), theta0[free],
                            bounds=(lower[free], upper[free]), x_scale="jac", max_nfev=400 * len(theta0))
        fit.x = expand(fit.x)
    else:
        fit = least_squares(residual, theta0, bounds=(lower, upper), x_scale="jac", method="trf", max_nfev=400 * len(theta0))
    fit.raw = fit.x
    fit.x = observed(fit.x)
    return fit


def fit_group(job: GroupFitInput) -> GroupFitResult:
    """Joint fit of all components of one group; ``n_monte_carlo`` refits on
    the best model plus beam-correlated noise give the parameter scatter."""
    cut = job.cut
    used = job.fit_mask & np.isfinite(cut.data)
    E, N, data = cut.E[used], cut.N[used], cut.data[used]
    n_comp = len(job.components)
    limits = list(job.max_fwhm) if np.ndim(job.max_fwhm) else [float(job.max_fwhm)] * n_comp
    theta0, lower, upper, compact = [], [], [], []
    for comp, bound, limit in zip(job.components, job.centroid_bound_arcsec, limits):
        limit = max(limit, job.min_fwhm * 1.05)
        major = float(np.clip(comp.major, job.min_fwhm * 1.01, limit * 0.99))
        minor = float(np.clip(comp.minor, job.min_fwhm * 1.01, major))
        theta0 += [max(comp.peak, job.rms), comp.e, comp.n, major, minor, comp.pa]
        lower += [0.0, comp.e - bound, comp.n - bound, job.min_fwhm, job.min_fwhm, -180.0]
        upper += [np.inf, comp.e + bound, comp.n + bound, limit, limit, 180.0]
        if comp.fixed_geometry:
            lower[-5:] = upper[-5:] = [comp.e, comp.n, comp.major, comp.minor, comp.pa]
        if job.restart_shape is not None:
            r_major = float(np.clip(job.restart_shape[0], job.min_fwhm * 1.01, limit * 0.99))
            r_minor = float(np.clip(job.restart_shape[1], job.min_fwhm * 1.01, r_major))
            compact += [max(comp.peak, job.rms), comp.e, comp.n, r_major, r_minor, job.restart_shape[2]]
    theta0 += [0.0, 0.0, 0.0]
    compact += [0.0, 0.0, 0.0]
    lower += [-np.inf] * 3
    upper += [np.inf] * 3
    theta0, lower, upper = map(np.asarray, (theta0, lower, upper))

    # Two starts: the PyBDSF shapes, and every component beam-shaped.  The
    # lower cost wins; this avoids broad or stripe-like local minima that a
    # faint source's PyBDSF shape can lead into.
    intrinsic = []
    compact = np.asarray(compact)
    for i, comp in enumerate(job.components):
        j = 6*i + 3
        if comp.diffuse:
            lower[j:j+2] = 5.
            theta0[j:j+2] = np.maximum(5., theta0[j:j+2])
            compact[j:j+3] = theta0[j:j+3]
        elif comp.beam_shape:
            lower[j:j+3] = upper[j:j+3] = job.restart_shape
        elif comp.intrinsic_limit:
            intrinsic.append(j)
            lower[j:j+2], upper[j:j+2] = 0., comp.intrinsic_limit
            theta0[j:j+3], compact[j:j+3] = [1., .6, 60.], [2., 1., -30.]
    best = _fit_once(theta0, lower, upper, n_comp, E, N, data, job.rms, intrinsic, job.beam_cov)
    start = "pybdsf"
    if job.restart_shape is not None:
        second = _fit_once(compact, lower, upper, n_comp, E, N, data, job.rms, intrinsic, job.beam_cov)
        if second.cost < best.cost:
            best, start = second, "beam"

    components = list(job.components)
    roles = ["diffuse" if c.diffuse else "main" for c in components]
    choice: dict = {}
    for i, comp in enumerate(components):
        if comp.diffuse:
            _, snr = _component_flux_snr(job, best.x[6*i:6*i+6])
            choice[comp.source] = dict(model="compact+diffuse", diffuse_snr=snr, flagged=snr < job.diffuse_snr_min)
        elif comp.fixed_geometry or comp.beam_shape:
            choice[comp.source] = dict(model="fixed beam" if comp.fixed_geometry else "beam")
        elif comp.intrinsic_limit:
            choice[comp.source] = dict(model="compact")
    if job.decompose and job.beam_cov is not None:
        best, lower, upper, components, roles, choice = _decompose(job, best, lower, upper, components, roles, used)
        n_comp = len(components)

    # Components whose major axis ends at its upper limit: the size is not
    # constrained by the data and the fitted flux of such a component is
    # unreliable.  A diffuse component may legitimately reach the window.
    raw = best.raw if intrinsic else best.x
    at_limit = [bool(roles[i] != "diffuse" and not (c.fixed_geometry or c.beam_shape)
                     and max(raw[6*i+3:6*i+5]) >= .98 * upper[6*i+3])
                for i, c in enumerate(components)]
    model_full = group_model(best.x, n_comp, cut.E, cut.N)
    residual = (data - group_model(best.x, n_comp, E, N))
    residual_rms = float(1.4826 * np.median(np.abs(residual - np.median(residual))))
    chi2_red = float(np.sum((residual / job.rms) ** 2) / max(len(data) - np.count_nonzero(lower != upper), 1))

    rng = np.random.default_rng([job.seed, job.group])
    samples = np.full((job.n_monte_carlo, len(best.x)), np.nan)
    for k in range(job.n_monte_carlo):
        white = rng.standard_normal(cut.data.shape)
        noise = oaconvolve(white, job.noise_kernel, mode="same")
        noise *= residual_rms / np.std(noise[used])
        trial = _fit_once(raw, lower, upper, n_comp, E, N, model_full[used] + noise[used], job.rms, intrinsic, job.beam_cov)
        samples[k] = trial.x
    return GroupFitResult(
        group=job.group,
        params=best.x,
        plane=best.x[6 * n_comp :],
        samples=samples,
        residual_rms=residual_rms,
        chi2_red=chi2_red,
        n_pix=int(used.sum()),
        success=bool(best.success),
        message=f"start={start}; {best.message}",
        size_at_limit=at_limit,
        model=model_full,
        components=components,
        roles=roles,
        choice=choice,
    )


def _peak_residual(job: GroupFitInput, theta: np.ndarray, n_comp: int, used: np.ndarray, e0: float, n0: float) -> tuple[float, float, float, float]:
    """Data peak near (e0, n0) and the residual there, in units of the rms.

    Returns (residual_sigma, data_peak, e_peak, n_peak).
    """
    cut = job.cut
    near = used & (np.hypot(cut.E - e0, cut.N - n0) <= job.peak_search_radius)
    if not near.any():
        return np.nan, np.nan, e0, n0
    values = np.where(near, cut.data, -np.inf)
    k = np.unravel_index(int(np.argmax(values)), values.shape)
    model = group_model(theta, n_comp, cut.E[k], cut.N[k])
    return float((cut.data[k] - model) / job.rms), float(cut.data[k]), float(cut.E[k]), float(cut.N[k])


def _component_flux_snr(job: GroupFitInput, row: np.ndarray) -> tuple[float, float]:
    """Flux of one component and its approximate noise-limited S/N.

    The flux is summed over the ellipse whose semi-axes equal the FWHM (94 %
    of a Gaussian); with correlated noise the variance of a sum over N pixels
    is N x (pixels per noise sample) x rms^2, divided by the beam area.
    """
    peak, _, _, major, minor, pa = row
    cov = covariance(major, minor, pa)
    flux = float(peak * flux_per_peak(cov, job.beam_cov))
    n_pix = math.pi * major * minor / job.cut.pixel_area_arcsec2
    sigma = job.rms * math.sqrt(n_pix * job.noise_area_pix) / job.cut.beam_area_pix
    return flux, flux / sigma if sigma > 0 else np.nan


def _decompose(job, best, lower, upper, components, roles, used):
    """Compact + diffuse decomposition of faint single-component sources.

    A listed source is examined when its component ends at its size limit or
    when the model misses the data peak (residual at the brightest pixel near
    the source above ``peak_capture_sigma``).  Two alternatives are fitted,
    keeping all other components free:

    (a) compact: one Gaussian no larger than ``compact_max_fwhm``, started at
        the data peak;
    (b) compact + diffuse: the compact Gaussian plus a broad Gaussian between
        ``compact_max_fwhm`` and the fit window.

    (b) is kept if it captures the peak and the diffuse component is
    significant (flux S/N >= ``diffuse_snr_min``); otherwise (a) if it
    captures the peak; otherwise the alternative with the smallest peak
    residual.  The original fit is kept only when the source was not flagged.
    """
    cut = job.cut
    E, N, data = cut.E[used], cut.N[used], cut.data[used]
    b_major, b_minor, b_pa = shape(job.beam_cov)
    choice = {}
    for source, (e0, n0) in job.decompose.items():
        idx = [i for i, c in enumerate(components) if c.source == source]
        if len(idx) != 1:
            continue
        i = idx[0]
        n_comp = len(components)
        x = best.x
        resid0, peak0, ep, np_ = _peak_residual(job, x, n_comp, used, e0, n0)
        limit_hit = max(x[6 * i + 3], x[6 * i + 4]) >= 0.98 * upper[6 * i + 3]
        record = {"flagged": bool(limit_hit or resid0 > job.peak_capture_sigma), "peak_residual_original": resid0,
                  "size_at_limit_original": bool(limit_hit), "model": "single"}
        if not record["flagged"]:
            record["peak_residual"] = resid0
            choice[source] = record
            continue
        start_peak = max(peak0 if np.isfinite(peak0) else x[6 * i], job.rms)
        compact_hi = max(job.compact_max_fwhm, job.min_fwhm * 1.1)
        c_major = float(np.clip(b_major, job.min_fwhm * 1.01, compact_hi * 0.99))
        c_minor = float(np.clip(b_minor, job.min_fwhm * 1.01, c_major))
        compact_row = [start_peak, ep, np_, c_major, c_minor, b_pa]

        # (a) compact only
        th_a = x.copy()
        lo_a, up_a = lower.copy(), upper.copy()
        th_a[6 * i : 6 * i + 6] = compact_row
        up_a[6 * i + 3 : 6 * i + 5] = compact_hi
        fit_a = _fit_once(th_a, lo_a, up_a, n_comp, E, N, data, job.rms)
        resid_a = _peak_residual(job, fit_a.x, n_comp, used, e0, n0)[0]

        # (b) compact + diffuse: append a broad component after the plane-free part
        comps_x = x[: 6 * n_comp].tolist()
        comps_x[6 * i : 6 * i + 6] = compact_row
        d_major = float(np.clip(max(x[6 * i + 3], compact_hi * 1.5), compact_hi * 1.01, job.window_max_fwhm * 0.99))
        d_minor = float(np.clip(max(x[6 * i + 4], compact_hi * 1.2), compact_hi * 1.01, d_major))
        # The diffuse component is emission underneath the compact source:
        # its centre stays within one compact-size limit of the data peak, so
        # it cannot wander off to fit a neighbouring blob or lobe.
        diffuse_row = [max(0.3 * x[6 * i], 0.5 * job.rms), ep, np_, d_major, d_minor, x[6 * i + 5]]
        bound_d = compact_hi
        th_b = np.asarray(comps_x + diffuse_row + list(x[6 * n_comp :]))
        lo_b = np.concatenate([lower[: 6 * n_comp], [0.0, ep - bound_d, np_ - bound_d, compact_hi, compact_hi, -180.0], lower[6 * n_comp :]])
        up_b = np.concatenate([upper[: 6 * n_comp], [np.inf, ep + bound_d, np_ + bound_d, job.window_max_fwhm, job.window_max_fwhm, 180.0], upper[6 * n_comp :]])
        up_b[6 * i + 3 : 6 * i + 5] = compact_hi
        fit_b = _fit_once(th_b, lo_b, up_b, n_comp + 1, E, N, data, job.rms)
        resid_b = _peak_residual(job, fit_b.x, n_comp + 1, used, e0, n0)[0]
        d_flux, d_snr = _component_flux_snr(job, fit_b.x[6 * n_comp : 6 * n_comp + 6])

        cap_a = resid_a <= job.peak_capture_sigma
        cap_b = resid_b <= job.peak_capture_sigma
        record.update({"peak_residual_compact": resid_a, "peak_residual_compact_diffuse": resid_b,
                       "diffuse_flux_trial": d_flux, "diffuse_snr": d_snr})
        if cap_b and d_snr >= job.diffuse_snr_min:
            pick = "b"
        elif cap_a:
            pick = "a"
        else:
            pick = "b" if (d_snr >= job.diffuse_snr_min and resid_b < resid_a) else "a"
        if pick == "a":
            best, lower, upper = fit_a, lo_a, up_a
            roles[i] = "compact"
            record.update(model="compact", peak_residual=resid_a)
        else:
            best, lower, upper = fit_b, lo_b, up_b
            roles[i] = "compact"
            components = components + [ComponentGuess(source, *fit_b.x[6 * n_comp : 6 * n_comp + 6])]
            roles = roles + ["diffuse"]
            record.update(model="compact+diffuse", peak_residual=resid_b)
        record["peak_captured"] = bool(record["peak_residual"] <= job.peak_capture_sigma)
        choice[source] = record
    return best, lower, upper, components, roles, choice


def component_quantities(theta_row: np.ndarray, beam_cov: np.ndarray) -> dict[str, float]:
    """Derived quantities of one component parameter vector."""
    peak, e, n, major, minor, pa = theta_row
    cov = covariance(major, minor, pa)
    fmaj, fmin, fpa = shape(cov)
    dmaj, dmin, dpa, res_major, res_minor = deconvolve(cov, beam_cov)
    return {
        "peak": float(peak),
        "e": float(e),
        "n": float(n),
        "flux": float(peak * flux_per_peak(cov, beam_cov)),
        "fwhm_major": fmaj,
        "fwhm_minor": fmin,
        "fwhm_pa": fpa,
        "dc_major": dmaj,
        "dc_minor": dmin,
        "dc_pa": dpa,
        "dc_theta": float(math.sqrt(dmaj * dmin)),
        "resolved_major": float(res_major),
        "resolved_minor": float(res_minor),
    }


def noise_kernel_from_acf(acf_cov_arcsec2: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Smoothing kernel whose self-convolution has the given autocorrelation.

    White noise smoothed by K has autocorrelation K (x) K, so K gets half the
    covariance of the measured noise autocorrelation.
    """
    cov_pix = np.linalg.inv(matrix) @ (acf_cov_arcsec2 / 2.0) @ np.linalg.inv(matrix).T
    sig = math.sqrt(np.max(np.linalg.eigvalsh(cov_pix)))
    half = int(math.ceil(4 * sig)) + 1
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    inverse = np.linalg.inv(cov_pix)
    kernel = np.exp(-0.5 * (inverse[0, 0] * xx * xx + 2 * inverse[0, 1] * xx * yy + inverse[1, 1] * yy * yy))
    return kernel / np.sqrt(np.sum(kernel**2))


def measure_noise_acf(residual: np.ndarray, matrix: np.ndarray, size: int = 128) -> np.ndarray:
    """Covariance (arcsec^2) of the central lobe of the noise autocorrelation.

    Uses the largest fully finite square of ``residual`` near the image centre.
    """
    ny, nx = residual.shape
    best = None
    for yc in range(size, ny - size, size):
        for xc in range(size, nx - size, size):
            box = residual[yc - size // 2 : yc + size // 2, xc - size // 2 : xc + size // 2]
            if np.isfinite(box).all():
                best = box
                break
        if best is not None:
            break
    if best is None:
        raise RuntimeError("No fully finite region found for the noise autocorrelation")
    box = best - np.mean(best)
    spectrum = np.fft.fft2(box)
    acf = np.fft.fftshift(np.real(np.fft.ifft2(spectrum * np.conj(spectrum))))
    acf /= acf.max()
    cy, cx = np.array(acf.shape) // 2
    win = acf[cy - 12 : cy + 13, cx - 12 : cx + 13]
    win = np.where(win > 0.2, win, 0.0)  # central lobe only
    yy, xx = np.mgrid[-12:13, -12:13]
    total = win.sum()
    cxx = np.sum(win * xx * xx) / total
    cyy = np.sum(win * yy * yy) / total
    cxy = np.sum(win * xx * yy) / total
    # Moments of a truncated Gaussian underestimate the width; correct the
    # 0.2 truncation (variance factor for a 2-D Gaussian cut at level t).
    t = 0.2
    factor = (1 - t) / (1 - t + t * math.log(t))
    cov_pix = np.array([[cxx, cxy], [cxy, cyy]]) * factor
    return matrix @ cov_pix @ matrix.T


# ---------------------------------------------------------------------------
# Method B: aperture with growth curve
# ---------------------------------------------------------------------------


@dataclass
class ApertureResult:
    flux: float
    error: float
    flux_raw: float
    correction: float
    background: float
    e: float
    n: float
    radius: float
    n_ap: float
    n_ann: int
    peak: float
    r50: float
    fwhm_growth: float
    fwhm_peak_ratio: float
    growth_r: np.ndarray
    growth_s: np.ndarray
    ok: bool


def ramp(distance: np.ndarray, radius: float, pixel: float) -> np.ndarray:
    """Linear edge weight: 1 inside, 0 outside, ramp over one pixel."""
    return np.clip((radius - distance) / pixel + 0.5, 0.0, 1.0)


def aperture_photometry(
    cut: Cutout,
    excluded: np.ndarray,
    rms: float,
    e0: float,
    n0: float,
    radius: float,
    annulus: tuple[float, float],
    recentre_iterations: int,
    template: np.ndarray | None,
    min_annulus_pixels: int,
) -> ApertureResult:
    """Background-subtracted aperture flux (Jy) with ramped edge and masks.

    ``template`` is this source's model in the same image (Jy/beam); when
    given, the aperture correction is the fraction of the template's flux
    that the masked, ramped aperture recovers after the same background
    subtraction, which accounts for masks and non-circular shapes.
    """
    pixel = math.sqrt(cut.pixel_area_arcsec2)
    good = np.isfinite(cut.data) & ~excluded
    data = np.where(good, cut.data, 0.0)
    to_jy = 1.0 / cut.beam_area_pix
    for _ in range(recentre_iterations):
        d = np.hypot(cut.E - e0, cut.N - n0)
        w = ramp(d, radius, pixel) * good * (data > 0)
        if w.sum() <= 0:
            break
        e0 = float(np.sum(w * data * cut.E) / np.sum(w * data))
        n0 = float(np.sum(w * data * cut.N) / np.sum(w * data))
    d = np.hypot(cut.E - e0, cut.N - n0)
    w = ramp(d, radius, pixel) * good
    ann = good & (d >= annulus[0] * radius) & (d <= annulus[1] * radius)
    n_ann = int(ann.sum())
    if n_ann < min_annulus_pixels or w.sum() <= 0:
        return ApertureResult(*([np.nan] * 14), np.array([]), np.array([]), False)
    _, background, _ = sigma_clipped_stats(cut.data[ann], sigma=3.0)
    n_ap = float(w.sum())
    flux_raw = float(np.sum(w * (data - background)) * to_jy)
    n_beam = cut.beam_area_pix
    error = float(math.hypot(rms * math.sqrt(n_ap / n_beam), rms * n_ap / math.sqrt(n_beam * n_ann)))

    correction = np.nan
    if template is not None:
        t_total = float(np.sum(template) * to_jy)
        t_bkg = float(np.median(template[ann]))
        recovered = float(np.sum(w * (template - t_bkg)) * to_jy)
        correction = recovered / t_total if t_total > 0 else np.nan
    flux = flux_raw / correction if np.isfinite(correction) and correction > 0 else flux_raw
    error_corr = error / correction if np.isfinite(correction) and correction > 0 else error

    inner = good & (d <= max(radius / 2.0, pixel))
    peak = float(np.max(cut.data[inner] - background)) if inner.any() else np.nan
    radii = np.linspace(pixel, radius, 40)
    growth = np.array([np.sum(ramp(d, r, pixel) * good * (data - background)) * to_jy for r in radii])
    r50 = float(np.interp(0.5 * flux_raw, growth, radii)) if np.all(np.diff(growth) > -abs(flux_raw)) and flux_raw > 0 else np.nan
    beam_major, beam_minor, _ = shape(cut.beam_cov)
    fwhm_ratio = float(math.sqrt(flux_raw / peak * beam_major * beam_minor)) if peak > 0 and flux_raw > 0 else np.nan
    return ApertureResult(
        flux=float(flux),
        error=float(error_corr),
        flux_raw=flux_raw,
        correction=float(correction),
        background=float(background),
        e=float(e0),
        n=float(n0),
        radius=float(radius),
        n_ap=n_ap,
        n_ann=n_ann,
        peak=peak,
        r50=r50,
        fwhm_growth=2.0 * r50 if np.isfinite(r50) else np.nan,
        fwhm_peak_ratio=fwhm_ratio,
        growth_r=radii,
        growth_s=growth,
        ok=True,
    )


# ---------------------------------------------------------------------------
# Fixed-shape templates in other bands
# ---------------------------------------------------------------------------


SourceTemplate = list  # list of (east, north, intrinsic covariance, relative flux)


def source_template(cut: Cutout, parts: SourceTemplate) -> np.ndarray:
    """Model image (Jy/beam) of a source with 1 Jy total flux.

    Each part is a component's intrinsic shape convolved with the cutout's
    beam, weighted by its relative flux, so a multi-component source keeps
    its fixed shape and needs a single amplitude.
    """
    weights = np.array([max(w, 0.0) for *_, w in parts], dtype=float)
    if weights.sum() <= 0:
        weights = np.ones(len(parts))
    weights = weights / weights.sum()
    image = np.zeros(cut.data.shape)
    for (e, n, intrinsic, _), w in zip(parts, weights):
        cov = intrinsic + cut.beam_cov
        image += gaussian(cut.E, cut.N, w / flux_per_peak(cov, cut.beam_cov), e, n, cov)
    return image


def template_fit(
    cut: Cutout,
    used: np.ndarray,
    sources: list[SourceTemplate],
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Linear least-squares amplitudes of fixed-shape source templates plus a plane.

    Each template has 1 Jy integrated flux, so the amplitudes are flux
    densities. Sources whose template has (almost) no weight on the used
    pixels, e.g. lying inside a mask, get NaN. The covariance is scaled by the
    residual variance and by the number of pixels per beam (correlated pixels).
    """
    good = used & np.isfinite(cut.data)
    templates = np.array([source_template(cut, parts) for parts in sources])
    n_src = len(sources)
    peak_in = np.array([np.max(t[good]) if good.any() else 0.0 for t in templates])
    peak_all = np.array([np.max(t) for t in templates])
    fit = peak_in > 0.1 * peak_all
    columns = [t[good] for t, f in zip(templates, fit) if f]
    columns += [np.ones(good.sum()), cut.E[good] / PLANE_SCALE_ARCSEC, cut.N[good] / PLANE_SCALE_ARCSEC]
    X = np.column_stack(columns)
    y = cut.data[good]
    coef_fit, *_ = np.linalg.lstsq(X, y, rcond=None)
    residual = y - X @ coef_fit
    dof = max(len(y) - X.shape[1], 1)
    sigma2 = float(np.sum(residual**2) / dof)
    cov_fit = sigma2 * np.linalg.pinv(X.T @ X) * cut.beam_area_pix
    n_fit = int(fit.sum())
    coef = np.full(n_src + 3, np.nan)
    cov = np.full((n_src + 3, n_src + 3), np.nan)
    index = np.concatenate([np.nonzero(fit)[0], np.arange(n_src, n_src + 3)])
    coef[index] = coef_fit
    cov[np.ix_(index, index)] = cov_fit
    del n_fit
    return coef, cov, math.sqrt(sigma2), templates


def summarise_samples(values: np.ndarray) -> dict[str, float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return {"std": np.nan, "p16": np.nan, "p84": np.nan}
    return {"std": float(np.std(v, ddof=1)), "p16": float(np.percentile(v, 16)), "p84": float(np.percentile(v, 84))}


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value
