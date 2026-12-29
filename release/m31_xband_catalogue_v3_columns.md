# M31 X-band v3 release

Fluxes are in µJy, peaks in µJy/beam, coordinates and angles in degrees, sizes in arcsec.
Blank values are unavailable. Flags use 1 for true and 0 for false. No flag rejects a source.
The Gaussian fit gives observed FWHM. GM uses second moments. Deconvolved fit axes (dc) are omitted for unresolved entries and nonpositive minor axes are blank. PA is east of north.
SPW1–4 follow increasing frequency. Signed template or aperture fluxes are retained. Errors include calibration unless labelled statistical. The disagree flags mark a difference exceeding three combined statistical errors between photometry methods.
AP spectra use signed sums at 3.4 arcsec and the covariance of paired blank apertures. Band errors include 5% calibration. Slope errors include 0.03 for relative calibration. Uncertain slope marks an error of at least one. Background and filtering effects are separate. AP rows use the inner sky annulus (1.25–1.65 R). Outer (1.65–2.05 R) tests background sensitivity. D50 and D90 are observed diameters enclosing 50% and 90% of the aperture flux. p16 and p84 are percentile endpoints at fixed radius.

## catalogue (206 rows)

| Column | Unit | Meaning |
|---|---|---|
| `entry` | — | Unique source ID in the main table. Links the supplementary measurements. |
| `parent` | — | Original PyBDSF detection ID. Selection applies here. |
| `RA` | deg | J2000 right ascension. AP uses the aperture centre. |
| `DEC` | deg | J2000 declination. AP uses the aperture centre. |
| `method` | — | G1 single Gaussian, GM summed compact components, AP direct aperture. |
| `parent_snr` | — | PB-scaled fitted peak S/N of the original detection. |
| `PB` | — | Normalized primary beam response at detection. |
| `flux` | uJy | Integrated flux density. In the component table this is one Gaussian. |
| `error` | uJy | Total uncertainty including calibration. |
| `alpha` | — | Signed sub-band flux fit, S proportional to frequency raised to alpha. |
| `alpha_err` | — | Total spectral index uncertainty. |
| `review` | — | Absolute difference between fitted and aperture flux exceeds 20% of aperture flux. |
| `flags` | — | Review notes preserved from the approved catalogue. |
| `Name` | — | Retained catalogue identifier. Use RA and DEC for positions. |
| `stat_error` | uJy | Statistical uncertainty from refits or blank apertures. |
| `aperture_flux` | uJy | Direct sum for AP or corrected aperture check for G1 and GM. |
| `aperture_stat` | uJy | Statistical uncertainty of aperture_flux. |
| `R` | arcsec | Aperture radius. G1/GM use corrected checks, AP uses signed unmasked pixels. |
| `D50` | arcsec | Observed diameter enclosing 50 percent of the direct aperture flux. |
| `D90` | arcsec | Observed diameter enclosing 90 percent of the direct aperture flux. |
| `mask_sensitive` | — | Neighbour mask removes part of the aperture. No interpolation. |
| `background_sensitive` | — | Sensitive to aperture extent and choice of background. |
| `resolution` | — | Resolved only for a positive intrinsic major axis in >95% of refits. Blank for AP. |
| `fit_model` | — | Native F2 Gaussian model chosen during decomposition. |
| `mc_resolved_fraction` | — | Fraction of 200 refits with positive intrinsic major axis. |
| `beam_constrained` | — | Compact shape imposed. The resolution fraction is zero by construction. |
| `E_RA` | arcsec | Monte Carlo uncertainty in eastward offset. |
| `E_DEC` | arcsec | Monte Carlo uncertainty in northward offset. |
| `group_id` | — | Stage 02 joint fit group, shared by neighbours fitted together. |
| `group_size` | — | Number of entries fitted jointly. |
| `n_components` | — | Number of compact Gaussians contributing to the adopted flux. |
| `cluster_id` | — | Stage 02 identifier for entries originating in the same detection. |
| `n_in_cluster` | — | Number of entries in this detection cluster. |
| `snr_peak` | — | Entry peak S/N used for diagnostics. No selection on children. |
| `has_diffuse` | — | A separate diffuse model was excluded from the compact flux. |
| `near_bright_source` | — | Proximity to a bright source may affect reliability. |
| `fit_size_at_limit` | — | A fitted compact width reached its allowed upper bound. |
| `fit_decomposition_flagged` | — | Stage 02 marked the decomposition for inspection. |
| `weak_selfcal` | — | Additional uncertainty for weak self-calibration. |
| `peel_zone` | — | Within the configured radius of a peeled source. |
| `s4` | — | Additional calibration terms for S4. |
| `adopt_alpha_uncertain` | — | Spectral index unavailable or total error at least one. |
| `adopt_n_valid_subbands` | — | Number of valid sub-band measurements. |
| `adopt_E_alpha_stat` | — | Statistical uncertainty on the spectral index. |
| `alpha_sys` | — | Relative calibration term in the spectral index uncertainty. |
| `adopt_chi2red_alpha_all_8p5_11p5` | — | Reduced chi-square of the sub-band power law. |
| `low_snr` | — | Weak flux, explicit low S/N review or faint child. |
| `in_cluster` | — | Multiple catalogue entries in the detection cluster. |
| `fit_peak` | uJy / beam | Maximum fitted compact peak in F2. |
| `fit_peak_err_stat` | uJy / beam | Statistical peak uncertainty. |
| `fit_peak_err` | uJy / beam | Peak uncertainty including calibration. |
| `fwhm_major` | arcsec | Observed major FWHM. |
| `fwhm_minor` | arcsec | Observed minor FWHM. |
| `fwhm_pa` | deg | Observed position angle east of north. |
| `fwhm_major_err` | arcsec | Observed major FWHM uncertainty. |
| `fwhm_minor_err` | arcsec | Observed minor FWHM uncertainty. |
| `dc_major` | arcsec | Deconvolved major FWHM. |
| `dc_minor` | arcsec | Deconvolved minor FWHM. |
| `dc_pa` | deg | Deconvolved position angle east of north. |
| `dc_major_err` | arcsec | Deconvolved major FWHM uncertainty. |
| `dc_minor_err` | arcsec | Deconvolved minor FWHM uncertainty. |
| `nu_fullband` | GHz | Frequency of fullband. |
| `fullband_disagree` | — | Statistical method disagreement in fullband. |
| `nu_spw1` | GHz | Frequency of spw1. |
| `spw1_disagree` | — | Statistical method disagreement in spw1. |
| `spw1_flux` | uJy | Signed template or aperture flux in spw1. |
| `spw1_err_stat` | uJy | Statistical error in spw1. |
| `spw1_err` | uJy | Total error in spw1. |
| `nu_spw2` | GHz | Frequency of spw2. |
| `spw2_disagree` | — | Statistical method disagreement in spw2. |
| `spw2_flux` | uJy | Signed template or aperture flux in spw2. |
| `spw2_err_stat` | uJy | Statistical error in spw2. |
| `spw2_err` | uJy | Total error in spw2. |
| `nu_spw3` | GHz | Frequency of spw3. |
| `spw3_disagree` | — | Statistical method disagreement in spw3. |
| `spw3_flux` | uJy | Signed template or aperture flux in spw3. |
| `spw3_err_stat` | uJy | Statistical error in spw3. |
| `spw3_err` | uJy | Total error in spw3. |
| `nu_spw4` | GHz | Frequency of spw4. |
| `spw4_disagree` | — | Statistical method disagreement in spw4. |
| `spw4_flux` | uJy | Signed template or aperture flux in spw4. |
| `spw4_err_stat` | uJy | Statistical error in spw4. |
| `spw4_err` | uJy | Total error in spw4. |

## components (215 rows)

| Column | Unit | Meaning |
|---|---|---|
| `group` | — | Stage 02 joint fit group. |
| `component` | — | Zero-based component within the fit group. |
| `role` | — | Gaussian role. Only main and compact contribute to the entry flux. |
| `RA` | deg | J2000 right ascension. AP uses the aperture centre. |
| `DEC` | deg | J2000 declination. AP uses the aperture centre. |
| `peak` | uJy / beam | Component peak in F2. |
| `flux` | uJy | Integrated flux density. In the component table this is one Gaussian. |
| `fwhm_major` | arcsec | Observed major FWHM. |
| `fwhm_minor` | arcsec | Observed minor FWHM. |
| `fwhm_pa` | deg | Observed position angle east of north. |
| `dc_major` | arcsec | Deconvolved major FWHM. |
| `dc_minor` | arcsec | Deconvolved minor FWHM. |
| `dc_pa` | deg | Deconvolved position angle east of north. |
| `flux_err` | uJy | Statistical component uncertainty. Component errors are correlated. |
| `Name` | — | Retained catalogue identifier. Use RA and DEC for positions. |
| `entry` | — | Unique source ID in the main table. Links the supplementary measurements. |
| `parent` | — | Original PyBDSF detection ID. Selection applies here. |
| `included` | — | Include in the compact flux sum. False for separately fitted diffuse emission. |

## apertures (7 rows)

| Column | Unit | Meaning |
|---|---|---|
| `entry` | — | Unique source ID in the main table. Links the supplementary measurements. |
| `R` | arcsec | Aperture radius. G1/GM use corrected checks, AP uses signed unmasked pixels. |
| `n` | — | Number of blank apertures. |
| `max_offset_arcsec` | arcsec | Search radius for blank apertures. |
| `inner_S` | uJy | Signed aperture sum using the inner background annulus. |
| `inner_blank_median` | uJy | Median blank sum using the inner background annulus. |
| `inner_sigma` | uJy | Half the 84th minus 16th percentile range of blank sums using the inner background annulus. |
| `inner_std` | uJy | Standard deviation among blank sums using the inner background annulus. |
| `inner_positive` | — | Number of positive flux realisations using the inner background annulus. |
| `inner_D50` | arcsec | D50 using the inner background annulus. |
| `inner_D50_p16` | arcsec | D50 16th percentile using the inner background annulus. |
| `inner_D50_p84` | arcsec | D50 84th percentile using the inner background annulus. |
| `inner_D90` | arcsec | D90 using the inner background annulus. |
| `inner_D90_p16` | arcsec | D90 16th percentile using the inner background annulus. |
| `inner_D90_p84` | arcsec | D90 84th percentile using the inner background annulus. |
| `outer_S` | uJy | Signed aperture sum using the outer background annulus. |
| `outer_blank_median` | uJy | Median blank sum using the outer background annulus. |
| `outer_sigma` | uJy | Half the 84th minus 16th percentile range of blank sums using the outer background annulus. |
| `outer_std` | uJy | Standard deviation among blank sums using the outer background annulus. |
| `outer_positive` | — | Number of positive flux realisations using the outer background annulus. |
| `outer_D50` | arcsec | D50 using the outer background annulus. |
| `outer_D50_p16` | arcsec | D50 16th percentile using the outer background annulus. |
| `outer_D50_p84` | arcsec | D50 84th percentile using the outer background annulus. |
| `outer_D90` | arcsec | D90 using the outer background annulus. |
| `outer_D90_p16` | arcsec | D90 16th percentile using the outer background annulus. |
| `outer_D90_p84` | arcsec | D90 84th percentile using the outer background annulus. |
| `calibration_5pct` | uJy | Five percent absolute calibration contribution. |
| `blank_plus_cal` | uJy | Blank scatter and calibration in quadrature. |
| `sky_shift` | uJy | Outer minus inner background choice in integrated flux units. |
| `RA` | deg | J2000 right ascension. AP uses the aperture centre. |
| `DEC` | deg | J2000 declination. AP uses the aperture centre. |
| `flags` | — | Review notes preserved from the approved catalogue. |
| `background_sensitive` | — | Sensitive to aperture extent and choice of background. |
| `mask_sensitive` | — | Neighbour mask removes part of the aperture. No interpolation. |

## detections (285 rows)

| Column | Unit | Meaning |
|---|---|---|
| `parent` | — | Original PyBDSF detection ID. Selection applies here. |
| `Name` | — | Retained catalogue identifier. Use RA and DEC for positions. |
| `RA` | deg | J2000 right ascension. AP uses the aperture centre. |
| `DEC` | deg | J2000 declination. AP uses the aperture centre. |
| `pb_response` | — | Primary beam response at the detection. |
| `snr_scaled` | — | Fitted F2 peak divided by PB-scaled local rms. |
| `reason` | — | Original selection outcome. Extended only denotes direct aperture photometry. |
| `n_gaussians` | — | Original PyBDSF count before review. |
| `selected` | — | Parent passed both the PB and the strict peak S/N cut. |
| `entries` | — | Number of released entries for this detection. |
