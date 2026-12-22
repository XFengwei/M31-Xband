"""Generic power-law spectral-index calculations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PowerLawFit:
    """Weighted fit to ``flux = exp(intercept) * frequency**alpha``."""

    alpha: float = np.nan
    alpha_error: float = np.nan
    intercept: float = np.nan
    intercept_error: float = np.nan
    alpha_intercept_covariance: float = np.nan
    predicted_flux: float = np.nan
    predicted_flux_error: float = np.nan
    reduced_chi2: float = np.nan


def fit_power_law(
    frequency: np.ndarray,
    flux: np.ndarray,
    flux_error: np.ndarray,
    *,
    predict_at: float | None = None,
    scale_by_reduced_chi2: bool = False,
) -> PowerLawFit:
    """Fit a power law in log space using fractional flux errors as weights.

    At least two finite, positive measurements are required. If ``predict_at``
    is given, the fitted covariance is propagated to the predicted flux. With
    ``scale_by_reduced_chi2`` the covariance is multiplied by the reduced
    chi-square when that exceeds one (needs at least three points).
    """
    frequency = np.asarray(frequency, dtype=float)
    flux = np.asarray(flux, dtype=float)
    flux_error = np.asarray(flux_error, dtype=float)
    valid = (
        np.isfinite(frequency)
        & np.isfinite(flux)
        & np.isfinite(flux_error)
        & (frequency > 0)
        & (flux > 0)
        & (flux_error > 0)
    )
    if valid.sum() < 2:
        return PowerLawFit()

    log_frequency = np.log(frequency[valid])
    log_flux = np.log(flux[valid])
    log_flux_error = flux_error[valid] / flux[valid]
    weights = 1.0 / log_flux_error**2
    design = np.column_stack((log_frequency, np.ones_like(log_frequency)))
    weighted_design_transpose = design.T * weights

    try:
        covariance = np.linalg.inv(weighted_design_transpose @ design)
    except np.linalg.LinAlgError:
        return PowerLawFit()

    alpha, intercept = covariance @ (weighted_design_transpose @ log_flux)
    dof = int(valid.sum()) - 2
    reduced_chi2 = np.nan
    if dof > 0:
        model = alpha * log_frequency + intercept
        reduced_chi2 = float(np.sum(weights * (log_flux - model) ** 2) / dof)
        if scale_by_reduced_chi2 and reduced_chi2 > 1:
            covariance = covariance * reduced_chi2
    predicted_flux = np.nan
    predicted_flux_error = np.nan
    if predict_at is not None:
        prediction_x = np.log(predict_at)
        prediction_log_flux = alpha * prediction_x + intercept
        prediction_variance = (
            covariance[0, 0] * prediction_x**2
            + covariance[1, 1]
            + 2.0 * covariance[0, 1] * prediction_x
        )
        predicted_flux = np.exp(prediction_log_flux)
        predicted_flux_error = predicted_flux * np.sqrt(
            max(prediction_variance, 0.0)
        )

    return PowerLawFit(
        alpha=float(alpha),
        alpha_error=float(np.sqrt(covariance[0, 0])),
        intercept=float(intercept),
        intercept_error=float(np.sqrt(covariance[1, 1])),
        alpha_intercept_covariance=float(covariance[0, 1]),
        predicted_flux=float(predicted_flux),
        predicted_flux_error=float(predicted_flux_error),
        reduced_chi2=reduced_chi2,
    )


def two_point_spectral_index(
    frequency_1: float,
    flux_1: float,
    frequency_2: float,
    flux_2: float,
) -> float:
    """Return alpha for the convention ``flux proportional to frequency**alpha``."""
    if not np.isfinite(flux_1) or not np.isfinite(flux_2) or flux_1 <= 0 or flux_2 <= 0:
        return np.nan
    return float(np.log(flux_2 / flux_1) / np.log(frequency_2 / frequency_1))


def two_point_spectral_index_error(
    frequency_1: float,
    flux_1: float,
    error_1: float,
    frequency_2: float,
    flux_2: float,
    error_2: float,
) -> float:
    """Propagate independent flux errors to a two-point spectral index."""
    values = (flux_1, error_1, flux_2, error_2)
    if not all(np.isfinite(value) and value > 0 for value in values):
        return np.nan
    frequency_leverage = abs(np.log(frequency_2 / frequency_1))
    return float(
        np.hypot(error_1 / flux_1, error_2 / flux_2) / frequency_leverage
    )


def spectral_index_columns(
    frequencies: np.ndarray,
    flux_matrix: np.ndarray,
    error_matrix: np.ndarray,
    ok_matrix: np.ndarray,
    candidate_config: Any,
    *,
    scale_by_reduced_chi2: bool = False,
) -> dict[str, np.ndarray]:
    """Spectral indices and 11.5 GHz upturn/excess flags for four sub-bands.

    Inputs are (n_source, 4) arrays ordered by frequency (the four sub-bands
    at the common beam, Stage 02), one set per photometry method.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    flux_matrix = np.asarray(flux_matrix, dtype=float)
    error_matrix = np.asarray(error_matrix, dtype=float)
    ok_matrix = np.asarray(ok_matrix, dtype=bool)
    count = flux_matrix.shape[0]
    output: dict[str, np.ndarray] = {}

    alpha_all = np.full(count, np.nan)
    alpha_all_error = np.full(count, np.nan)
    alpha_all_chi2 = np.full(count, np.nan)
    alpha_123 = np.full(count, np.nan)
    alpha_123_error = np.full(count, np.nan)
    alpha_34 = np.full(count, np.nan)
    alpha_34_error = np.full(count, np.nan)
    predicted_4 = np.full(count, np.nan)
    predicted_4_error = np.full(count, np.nan)
    excess_4 = np.full(count, np.nan)
    excess_4_error = np.full(count, np.nan)
    excess_4_sigma = np.full(count, np.nan)
    excess_4_ratio = np.full(count, np.nan)
    difference_43 = np.full(count, np.nan)
    difference_43_error = np.full(count, np.nan)
    difference_43_sigma = np.full(count, np.nan)
    ratio_43 = np.full(count, np.nan)
    valid_count = np.zeros(count, dtype=int)

    for index in range(count):
        flux = flux_matrix[index]
        error = error_matrix[index]
        ok = ok_matrix[index]
        valid = (
            ok
            & np.isfinite(flux)
            & np.isfinite(error)
            & (flux > 0)
            & (error > 0)
        )
        valid_count[index] = int(valid.sum())

        all_fit = fit_power_law(
            frequencies[valid], flux[valid], error[valid], scale_by_reduced_chi2=scale_by_reduced_chi2
        )
        alpha_all_chi2[index] = all_fit.reduced_chi2
        alpha_all[index] = all_fit.alpha
        alpha_all_error[index] = all_fit.alpha_error

        lower_fit = fit_power_law(
            frequencies[:3][valid[:3]],
            flux[:3][valid[:3]],
            error[:3][valid[:3]],
            predict_at=frequencies[3],
        )
        alpha_123[index] = lower_fit.alpha
        alpha_123_error[index] = lower_fit.alpha_error
        predicted_4[index] = lower_fit.predicted_flux
        predicted_4_error[index] = lower_fit.predicted_flux_error

        alpha_34[index] = two_point_spectral_index(
            frequencies[2], flux[2], frequencies[3], flux[3]
        )
        alpha_34_error[index] = two_point_spectral_index_error(
            frequencies[2], flux[2], error[2], frequencies[3], flux[3], error[3]
        )

        if (
            np.isfinite(predicted_4[index])
            and np.isfinite(flux[3])
            and np.isfinite(error[3])
        ):
            excess_4[index] = flux[3] - predicted_4[index]
            excess_4_error[index] = np.hypot(error[3], predicted_4_error[index])
            if excess_4_error[index] > 0:
                excess_4_sigma[index] = excess_4[index] / excess_4_error[index]
            if predicted_4[index] > 0:
                excess_4_ratio[index] = flux[3] / predicted_4[index]

        if valid[2] and valid[3]:
            difference_43[index] = flux[3] - flux[2]
            difference_43_error[index] = np.hypot(error[3], error[2])
            if difference_43_error[index] > 0:
                difference_43_sigma[index] = (
                    difference_43[index] / difference_43_error[index]
                )
            if flux[2] > 0:
                ratio_43[index] = flux[3] / flux[2]

    output["n_valid_subbands"] = valid_count
    output["alpha_all_8p5_11p5"] = alpha_all
    output["E_alpha_all_8p5_11p5"] = alpha_all_error
    output["chi2red_alpha_all_8p5_11p5"] = alpha_all_chi2
    output["alpha_8p5_10p5"] = alpha_123
    output["E_alpha_8p5_10p5"] = alpha_123_error
    output["alpha_10p5_11p5"] = alpha_34
    output["E_alpha_10p5_11p5"] = alpha_34_error
    output["pred_11p5_from_8p5_10p5_Jy"] = predicted_4
    output["E_pred_11p5_from_8p5_10p5_Jy"] = predicted_4_error
    output["excess_11p5_Jy"] = excess_4
    output["E_excess_11p5_Jy"] = excess_4_error
    output["excess_11p5_sigma"] = excess_4_sigma
    output["excess_11p5_ratio"] = excess_4_ratio
    output["diff_11p5_minus_10p5_Jy"] = difference_43
    output["E_diff_11p5_minus_10p5_Jy"] = difference_43_error
    output["diff_11p5_minus_10p5_sigma"] = difference_43_sigma
    output["ratio_11p5_over_10p5"] = ratio_43
    output["is_11p5_gt_10p5"] = difference_43 > 0
    passes_upturn_inspection = (
        difference_43_sigma >= candidate_config.upturn_inspection_sigma
    )
    passes_upturn_level_1 = (
        difference_43_sigma >= candidate_config.upturn_level_1_sigma
    )
    passes_upturn_level_2 = (
        difference_43_sigma >= candidate_config.upturn_level_2_sigma
    )
    passes_excess_level_1 = (
        (excess_4_sigma >= candidate_config.excess_level_1_sigma)
        & (excess_4 > 0)
    )
    passes_excess_level_2 = (
        (excess_4_sigma >= candidate_config.excess_level_2_sigma)
        & (excess_4 > 0)
    )
    output["passes_upturn_inspection"] = passes_upturn_inspection
    output["passes_upturn_level_1"] = passes_upturn_level_1
    output["passes_upturn_level_2"] = passes_upturn_level_2
    output["passes_excess_level_1"] = passes_excess_level_1
    output["passes_excess_level_2"] = passes_excess_level_2

    # Keep the notebook-era columns when their names remain scientifically exact.
    if np.isclose(candidate_config.upturn_inspection_sigma, 0.7):
        output["is_11p5_gt_10p5_0p7sigma"] = passes_upturn_inspection
    if np.isclose(candidate_config.upturn_level_1_sigma, 1.0):
        output["is_11p5_gt_10p5_1sigma"] = passes_upturn_level_1
    if np.isclose(candidate_config.upturn_level_2_sigma, 2.0):
        output["is_11p5_gt_10p5_2sigma"] = passes_upturn_level_2
    if np.isclose(candidate_config.excess_level_1_sigma, 2.0):
        output["is_11p5_excess_2sigma"] = passes_excess_level_1
    if np.isclose(candidate_config.excess_level_2_sigma, 3.0):
        output["is_11p5_excess_3sigma"] = passes_excess_level_2
    output["AME_candidate"] = (
        (valid_count == 4)
        & (excess_4_sigma >= candidate_config.ame_min_excess_sigma)
        & (excess_4_ratio >= candidate_config.ame_min_excess_ratio)
        & np.isfinite(alpha_123)
        & np.isfinite(alpha_34)
        & (alpha_34 > alpha_123)
    )
    return output
