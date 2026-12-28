"""Weighted power laws fitted to signed fluxes. Frequencies in GHz."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar


@dataclass(frozen=True)
class PowerLawFit:
    alpha: float = np.nan
    alpha_error: float = np.nan
    intercept: float = np.nan  # log normalization at 1 GHz for diagnostic plots
    reduced_chi2: float = np.nan


def fit_power_law(frequency, flux, flux_error, *, scale_by_reduced_chi2=False):
    """Profile out non-negative S10 at each slope, retaining negative data."""
    nu, s, err = map(lambda x: np.asarray(x, float), (frequency, flux, flux_error))
    ok = np.isfinite(nu) & (nu > 0) & np.isfinite(s) & np.isfinite(err) & (err > 0)
    if np.unique(nu[ok]).size < 3:
        return PowerLawFit()
    x = np.log(nu[ok] / 10)
    y = s[ok] / err[ok]
    w = 1 / err[ok]

    def chi2(alpha):
        t = np.exp(alpha * x) * w
        residual = y - t * max(0., (t @ y) / (t @ t))
        return residual @ residual

    # Bracket the best minimum. Reject runaway solutions at the numerical limits.
    grid = np.arange(-50., 51.)
    k = np.argmin([chi2(a) for a in grid])
    if k in (0, len(grid)-1):
        return PowerLawFit()
    opt = minimize_scalar(chi2, bounds=(grid[k-1],grid[k+1]), method="bounded")
    alpha = opt.x
    t = np.exp(alpha*x) * w
    norm = (t @ y) / (t @ t)
    if not opt.success or norm <= 0:
        return PowerLawFit()
    red = opt.fun / (len(x)-2)
    # Slope information after projecting out the fitted amplitude.
    information = np.sum((norm*t*(x-np.average(x, weights=t*t)))**2)
    if information <= 0:
        return PowerLawFit()
    scale = max(1., red) if scale_by_reduced_chi2 else 1.
    return PowerLawFit(alpha, np.sqrt(scale/information), np.log(norm)-alpha*np.log(10), red)


def spectral_index_columns(frequencies, flux, stat, valid, systematic):
    good = valid & np.isfinite(flux) & np.isfinite(stat) & (stat > 0)
    fits = [fit_power_law(frequencies[m], s[m], e[m], scale_by_reduced_chi2=True)
            for m,s,e in zip(good,flux,stat)]
    error = np.array([f.alpha_error for f in fits])
    total = np.hypot(error, systematic)
    return dict(n_valid_subbands=good.sum(axis=1), alpha_all_8p5_11p5=[f.alpha for f in fits],
                E_alpha_stat=error, E_alpha_all_8p5_11p5=total,
                chi2red_alpha_all_8p5_11p5=[f.reduced_chi2 for f in fits],
                alpha_uncertain=~np.isfinite(total) | (total >= 1.))
