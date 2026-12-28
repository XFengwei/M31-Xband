# M31 X-band catalogue: methods, decisions and products

## Current v3 selection

### Source detection on F2

Use PyBDSF on uncorrected F2 with peak and island thresholds of 5σ and 3σ. Fit the PB-corrected image and group Gaussians by island. At the nearest pixel to each parent centroid, estimate the noise from finite uncorrected pixels in a centred 197 × 197 pixel square. Divide 1.4826 times their median absolute deviation by the local PB. Divide the fitted PB-corrected peak by this noise. Require S/N > 4.75 and PB ≥ 0.15, without another edge cut. Peak divided by fit error and peak divided by island rms are diagnostic only.

The inverted-image comparison uses all passing parent detections before visual review. Assuming sign-symmetric contamination, estimate reliability as 1 − N₋/N₊. The pointwise 95% intervals transform the exact conditional binomial limits for the ratio of independent Poisson rates. At the adopted cut 184 positives and two negatives give 98.91% (96.02–99.87%). The extra 11 positives between 4.75 and 5 have zero negatives, with a lower limit of 60.16%. These counts do not measure completeness or purity after morphology review.

[Gallery](../results/stage_01_detection/figures/cutouts/selection_review.html) · [Counts](../results/negative_pix5_isl3/reliability.csv) · [Pipeline status](../README.md)

The same scaled_noise and passes_cuts functions serve detection and Stage 03. Only positive survey parents receive morphology review. Seven of 184 passing detections are extended only. The 177 retained parents define the sample. Splitting happens later. Child peak ratios use the parent scaled noise for a diagnostic flag and cannot add or remove parents. Combined entries occur in parents 51, 54, 128, 174, 176 and 181. Neither half-band consistency nor alternative fits affect admission.

## Stage 02 · v3 measurements

The reviewed v3 settings retain the original child numbering. Fit 14 and 208 jointly with 208 fixed at its detection and beam. Fit 133 as two compact components with a shared broad term recorded once under 299. Fit 5 with one compact and one broad Gaussian. The compact intrinsic axes for 5 and 133 are capped at 2.5″ before beam convolution. Fit 57 and 58 with beam shapes, floating centres and one broad term recorded under 57. These broad terms are excluded from compact flux.

Combine entries 323+324 as 323 and 291+292 as 291, summing fitted fluxes within each Monte Carlo draw. Entry 290 remains separate. Fix entry 297 to the beam at its reviewed centroid. Keep the original models for 47, 66, 110, 124 and 134. The three round galleries document the earlier diagnostic trials. Production uses the pipeline fitting windows, masks and noise estimates.

The native F2 Gaussian fit supplies integrated flux. For combined entries the peak diagnostic is the brightest fitted compact component. At 3.4″ common resolution, fit signed sub-band template amplitudes jointly at the F2 positions. A missing centre stays unavailable. Compare aperture and applicable PyBDSF measurements against the primary value. A difference exceeding three quadrature-combined statistical errors is a review flag only. Parent IDs prevent self-masking after repositioning.

Use the FITS frequency axis. Fit S10 (nonnegative) and α to signed flux densities with statistical weights in at least three sub-bands. Exclude F2. Reject slopes at the numerical search limits (±50). Scale the local slope standard error by max(1, √reduced χ²). Add 0.03 in quadrature, plus 0.15 for S4. Flag absent slopes or total uncertainties ≥1. This local approximation is least reliable for faint sources.

Apply the 5% common absolute scale term to fluxes only. Use the nearest pointing from meta/pointings.json to assign the 32 weak fields listed in the delivery README. For S/N below 30 there, add 10% for peaks and 5% for integrated flux in quadrature. Apply 3% additional flux uncertainty to the S4 parent and its components. Flag positions within 4.5′ of S20 or S17 for peeling review. No automatic flux correction. Injections are disabled. Science classification is deferred.

## Historical v2 record

<!-- meta
eyebrow: JVLA 25A-196 · X-band · imaging v2 · source catalogue
Status: <span class="pill ok">Current</span> Stages 01–03, imaging v2 (2026-11-04)
Log: <a href="catalogue-log.html">Catalogue log</a>, the steps and decisions in order
Source: <code>docs/catalogue_methods.md</code> in the laptop project
-->

This document describes what the pipeline in `scripts/m31_pipeline/` does,
which choices were made by eye and how they are recorded, what each product
contains, and how to process a new imaging delivery. Every number quoted as a
setting lives in one of the three files in `config/`; the key is given in
`monospace` so that the text and the configuration can be checked against
each other.

Status of this document: written on 2026-11-04 for imaging v2 (C
configuration, 8–12 GHz, project 25A-196), covering Stages 01–04.

---

## 1. Inputs

| Image | Role |
|---|---|
| full band, not PB-corrected (`inputs.full_band.detection`) | PyBDSF island detection: uniform noise |
| full band, PB-corrected (`inputs.full_band.measurement`) | all fluxes, sizes and positions |
| full band primary beam (`inputs.full_band.primary_beam`) | PB response, footprint |
| four sub-bands, PB-corrected (`inputs.subbands[].pbcor`) | sub-band photometry |

All images must share one pixel grid; `--stage validate` checks this and
records beams, frequencies and units in
`results/stage_01_detection/metadata/input_validation.json`.

For imaging v2: full-band beam 2.90″ × 2.42″ (PA 72.6°), sub-bands restored
with a round 4.2″ beam, 0.5″ pixels, 7200 × 5000 pixels, 0.282 deg² above
PB = 0.2.

---

## 2. Stage 01: detection and catalogue

### 2.1 PyBDSF

PyBDSF 1.14.1 runs once on the full band, finding islands on the flat-noise
image (`detection_image`) and fitting Gaussians on the PB-corrected image:
`thresh_pix` 5, `thresh_isl` 3, `rms_box` (197, 49) px, adaptive
`rms_box_bright` (74, 18) px near bright sources, `group_by_isl`, wavelet
decomposition (`atrous_do`). The boxes are in pixels: (197, 49) is 98″ ×
25″, about 37 × 9 beams. All PyBDSF calls in the pipeline go through
`pybdsf_tools.run_pybdsf`, which also carries two compatibility patches
(serial `parallel_map`; the NumPy 2 `cross` change).

Products: the raw source and Gaussian lists (`pybdsf_fullband_srl/gaul`), and
PyBDSF's rms, mean, model and residual maps.

### 2.2 Catalogue selection

A PyBDSF source enters the catalogue when

1. its **fitted peak S/N** = `Peak_flux / E_Peak_flux` exceeds
   `catalog_selection.peak_snr_min` (5), **or** it is a **visual addition**
   (§6) reviewed for the current image version; **and**
2. its **edge fraction** is at most `max_edge_fraction` (0.35). The edge
   fraction is the fraction of a circle of radius max(PyBDSF FWHM,
   `edge_radius_beams` × beam major = 2 beams) around the source that lies
   outside the image footprint. Above 0.35 the source and its background are
   too truncated to measure.

Note that S/N is the fitted peak over its fit error, not the brightest pixel
over the local rms: PyBDSF's `thresh_pix` 5 tests one pixel, so many
detections have a fitted S/N below 5.

Imaging v2: 212 PyBDSF sources (259 Gaussians); 178 pass the S/N cut and the
edge cut, 11 are visual additions, 4 are dropped at the edge; the catalogue
has **189 sources**. Names are `M31X Jhhmmss.ss+ddmmss.s` (J2000, truncated;
the prefix is a placeholder). Stage 02 splits the 19 multi-component
sources into their components (§3.2), so the photometry and the final
catalogue have **218 sources**.

### 2.3 Gallery (`--stage gallery`)

One panel per PyBDSF detection, 1′ × 1′ (1.5′ or 2′ for sources larger than
40″): PB-corrected image in units of the local rms, contours at ±3, 5, 10,
20… σ, the source's Gaussians at 1 × FWHM, the other detections, the beam.
Panels are filed under `accepted/` and `dropped/`; `cutout_index.csv` lists
every panel with the measurements and the reason a detection is not
catalogued (`below S/N cut`, `edge-truncated`). Overview sheets put 30
panels on a page. The gallery is the basis of the visual additions.

---

## 3. Stage 02: photometry with crowding control

The method follows the one developed for the overlapping MeerKAT knots of
IRAS 16060−5146 and makes it automatic for the catalogue.

### 3.1 Images at a common beam

All bands are brought to a round common beam: `common_beam.major_arcsec`
`auto` takes the smallest round beam, in 0.1″ steps, that contains every
band's restoring beam (4.2″ for imaging v2). Each convolution kernel is
checked on a synthetic beam before use (`min_kernel_weight`). Images already
at the target beam are left unchanged.

PyBDSF is run on each common-beam band with islands from the common-beam
full band, blanked to the common footprint of all bands. Its rms boxes are
the Stage 01 boxes scaled by the beam ratio (`pybdsf_subbands.rms_box`
`auto`: (312, 78) and (117, 29) px for v2), so they cover the same number of
beams. PyBDSF band sources are matched to the catalogue within 2″.

### 3.2 Groups, masks and bright sources

Sources closer than 2 common beams (`crowding.group_separation_beams`), or
inside each other's background annulus, form a **group** and are always
fitted together. Everything else is **masked**: other catalogue sources and
PyBDSF detections not in the catalogue, within 2 beams (or 0.75 × their size
if larger). Sources with peak > 10 mJy/beam (`bright_peak_mjy`) are never
grouped and are masked out to 3 × (`bright_mask_factor`) the radius where a
Gaussian of their peak falls to 1σ. Every source gets the distance to the
nearest other bright source (`sep_bright_arcmin`). Sources within 4.5′
(`near_bright_radius_arcmin`) are flagged `near_bright_source`: imaging
artefacts around the bright sources (radial spokes) make detections there
less reliable, and the v2 inverted image showed false detections there
(§4.5).

**Multi-component sources become one source per component (user,
2026-11-05;** `split_multi_component`**).** A Stage 01 source that would be
fitted with several Gaussians is replaced by one catalogue source per
component, each measured, classified and named on its own (IAU name from
its own position). The components are PyBDSF's Gaussians, or the
components given by eye in an override (§6). A given component takes the
S/N of the PyBDSF Gaussian within 1.5″ (`component_match_arcsec`), else its
peak pixel over the local rms. Sources with `single_component` or class
extended are not split.

- The members of one parent form a **cluster**: `cluster_id` (the Stage 01
  catalogue row), `cluster_name` (the Stage 01 name) and `n_in_cluster`.
  A source that was not split is a cluster of one.
- Members of a cluster are always in the same group and fitted together,
  one Gaussian each; they are not decomposed into compact + diffuse.
- Their PyBDSF band fluxes are not used (`bdsf` method set to NaN): a
  PyBDSF source in a sub-band may be the whole cluster.
- The parent is removed from the PyBDSF list used for masking, since its
  emission is now covered by the members.
- Imaging v2: 189 → 218 sources; 19 clusters (13 of two members, 4 of
  three, 2 of five) holding 48 members. One member,
  J004246.77+410123.2, has S/N 3.7; it is kept and flagged
  (`flag_below_snr_cut`).

### 3.3 Method A: joint Gaussian fit (native full band)

Per group, one elliptical Gaussian per PyBDSF component plus a plane, fitted
by bounded least squares in East/North offsets on the native PB-corrected
full band, in a circular window of radius (group extent + 3 beams; twice the
extent for extended sources).

- **Bounds.** Centroids move by at most max(0.6 FWHM, 0.5 beam). Each
  component's FWHM lies between 0.8 × beam minor axis and max(2.5 × its
  PyBDSF FWHM, 3 beams), never beyond the window radius; extended sources
  may fill the window. A component that ends on its upper bound is flagged
  (`fit_size_at_limit`): its size is not constrained by the data.
- **Two starts.** The fit is started from the PyBDSF shapes and from
  beam-shaped components; the lower cost wins.
- **Per-source overrides** (§6): one Gaussian for the whole source
  (`single_component`), or Gaussians started at given positions
  (`components`), replacing PyBDSF's decomposition where it fits artefacts.
- **Errors** come from 200 refits of the best model plus noise whose
  autocorrelation matches the one measured in the PyBDSF residual map
  (3.96″ × 3.16″ for v2, broader than the 2.90″ × 2.42″ beam, as expected
  when faint emission is left uncleaned).
- **Derived quantities:** flux, centroid, FWHM, deconvolved size (beam
  covariance subtracted), and the fraction of Monte Carlo realisations in
  which the source is unresolved.

### 3.4 Compact versus compact + diffuse (faint single-component sources)

Applies to compact, single-component sources that are not bright. A source
is **flagged** when its free fit

1. ends at its size limit, or
2. misses the data peak: the residual at the brightest pixel within
   0.6 beam (`peak_search_radius_beams`) of the catalogue position exceeds
   2σ (`peak_capture_sigma`).

A flagged source is refitted in two ways, the rest of the group being fitted
at the same time:

- **compact**: one Gaussian with FWHM ≤ 1.6 beams (`compact_max_fwhm_beams`,
  4.2″ for v2), started at the data peak;
- **compact + diffuse**: the same compact Gaussian plus a broader Gaussian
  (FWHM between 1.6 beams and the window radius) centred within 1.6 beams of
  the peak.

Choice: compact + diffuse if it captures the peak (residual ≤ 2σ) and the
diffuse component is significant, i.e. its flux summed over its FWHM
ellipse has S/N ≥ 3 (`diffuse_snr_min`), the error allowing for correlated
noise; otherwise compact if it captures the peak; otherwise the one with the
smaller peak residual (compact + diffuse only if its diffuse part is
significant). "Compact" therefore means a compact source with any
surrounding emission below 3σ; the 1.6-beam cap allows for faint sources
looking slightly broader than the beam because of the noise
autocorrelation.

The diffuse component is reported separately (`diffuse_*` columns,
including its flux in every band from its own template) and is not part of
the source flux. Imaging v2: 18 sources flagged, 9 compact, 9 compact +
diffuse.

Draft wording for the paper: *For faint single-component sources whose
Gaussian fit reaches its size limit or leaves a residual above 2σ at the
peak, we compare a compact model (FWHM ≤ 1.6 beams) with a
compact-plus-diffuse model; the latter is adopted when it reproduces the
peak and its diffuse component is detected at ≥ 3σ in integrated flux,
otherwise the compact model is adopted.*

### 3.5 Method B: growth-curve aperture (native full band)

Circular aperture of radius 1 × the fitted FWHM (between 1 beam and 30″),
re-centred three times, with a one-pixel ramped edge. Background: the
sigma-clipped median in an annulus of 1.4–2.2 aperture radii with all
neighbours masked; the other members of the group (and diffuse components)
are subtracted using their fitted models. The error combines the source and
background terms. An aperture correction from the
method A model accounts for masks and for flux outside the aperture. The
growth curve gives r₅₀ and a size estimate.

### 3.6 Sub-bands and full band at the common beam

For every band and group:

- **template fit**: each source's method A shape (its components with their
  flux ratios, deconvolved and reconvolved with the band beam) at a fixed
  position; all sources of a group, their diffuse components, and a plane
  are fitted together by linear least squares; the covariance is inflated
  by the number of pixels per beam;
- **aperture**: the method B aperture at a fixed centre, after subtracting
  the other members' fitted templates;
- **PyBDSF**: the matched PyBDSF band source (§3.1).

**Adopted flux**: the midpoint of the range of the available methods, with
error = median statistical error ⊕ half the range. PyBDSF is left out for
sources with a diffuse component, because its flux includes the diffuse
emission. `*_err_stat` are statistical errors; `*_err` add 5 %
(`calibration_fractional_error`) in quadrature.

### 3.7 Extended sources

Sources classified extended by eye (§6) are fitted with a Gaussian that may
fill an enlarged window, are never decomposed, and get an **S/N mask** on the
common-beam full band: connected (8-neighbour) pixels with S/N ≥ 3
(`extended.mask_snr`), outside the masks of all other sources, touching the
fitted half-maximum ellipse. Reported: mask flux (sum / beam area, error
from the correlation area of the common-beam noise), area, equivalent
radius, maximum extent. The Gaussian flux and the mask flux bracket the true
flux for very diffuse sources: the Gaussian extrapolates into the noise, the
3σ mask misses faint wings and interferometric filtering removes the
largest scales. The masks are saved for later cross-matching (§7).

### 3.8 Spectral indices and 11.5 GHz flags

S_ν ∝ ν^α fitted to the four sub-bands with inverse-variance weights (errors
including calibration), the error scaled by √χ²_red when that exceeds one;
also α between 8.5–10.5 GHz and 10.5–11.5 GHz. The 11.5 GHz flags compare
the spw4 flux with spw3 (`upturn` levels 0.7, 1, 2σ) and with the power law
extrapolated from 8.5–10.5 GHz (`excess` levels 2, 3σ). `AME_candidate`
requires four valid bands, an excess ≥ 3σ and ≥ 1.2 × the prediction, and a
rising α between the two halves. These are screening flags, not detections.

### 3.9 Injection–recovery test

60 isolated Gaussians and 20 pairs 1–2 common beams apart, with known flux
(40–2000 µJy), intrinsic FWHM (0–6″), PA and α (−1.2 to +0.5), are added to
empty areas of the real native and common-beam images and measured with the
full Stage 02 chain (grouping, decomposition, both methods, templates).
Starting guesses are perturbed from the truth, as PyBDSF would give them.
Imaging v2: method A flux/true 1.005 (16–84 %: 0.90–1.13), pulls within
about ±1.2; template sub-band flux/true 1.00; α bias +0.06.

### 3.10 QA pages

One page per group in `figures/qa_groups_cb4p2as.pdf`: native image (asinh
stretch, masks in grey, extended-source masks in green), method A model with
every component (diffuse ones dashed), residual, apertures and annuli,
growth curves, and the SED by method. The header gives the page number, the
fit model and the flags of every member.

---

## 4. Stage 03: completeness and reliability

### 4.1 Injection

Sources are added to both full-band images: to the PB-corrected
measurement image as they are, and to the flat-noise detection image
multiplied by the primary-beam response at their position. PyBDSF is then
rerun with exactly the Stage 01 settings. There are 30 realisations
(`injection.n_realizations`) of 150 sources each
(`sources_per_realization`), 4500 sources in all.

- **Sizes.** Each source is a circular Gaussian with an intrinsic FWHM
  from `intrinsic_fwhm_arcsec` (0, 2, 4, 8″; 0 = point source), in equal
  numbers, convolved with the restoring beam. Its axes are
  sqrt(B² + θ²) and it keeps the beam position angle.
- **Brightness.** The peak is drawn log-uniformly between 10 and
  400 µJy/beam (`peak_min_ujy_beam`, `peak_max_ujy_beam`), so every size
  covers the same peak S/N range (about 1.3–54 at the median rms of
  7.4 µJy/beam). The total flux is the peak × (convolved area / beam area).
  An 8″ source has about 10 times the total flux of a point source with the
  same peak.
- **Positions.** Allowed where the primary-beam response is ≥ 0.2
  (`min_primary_beam`) and ≥ 15″ from the mosaic edge
  (`edge_margin_arcsec`). Sources stay ≥ 20″, or 3 × the PyBDSF major axis,
  from every real PyBDSF detection (`min_separation_real_arcsec`,
  `real_separation_major_axis_scale`) and ≥ 30″ from each other
  (`min_separation_injected_arcsec`). This means they measure the
  completeness of isolated sources: confusion with real sources is not
  included.
- The random seed is fixed (`seed`). Every realisation is saved, so an
  interrupted run resumes where it stopped.

### 4.2 Recovery and selection

An injected source is **recovered** when a PyBDSF source lies within
max(1.5″, 0.3 × its convolved major axis) (`matching.match_radius_arcsec`,
`match_radius_fwhm_fraction`). The larger radius for big sources allows for
their larger position errors; at 30″ separation it cannot pick up a wrong
match.

It is **catalogued** when that PyBDSF source also passes the automatic
Stage 01 selection: fitted peak S/N > 5 and edge fraction ≤ 0.35. The visual
additions cannot be simulated, so the completeness describes the automatic
selection, and the 11 visual additions lie below it.

The injected S/N is the injected peak divided by the Stage 01 rms map
(PB-corrected image) at the position.

### 4.3 Reliability

PyBDSF is run on the sign-inverted full-band images (both multiplied by
−1). Every source it finds is a false detection made by noise or artefacts.
The same selection (edge cut, then the S/N cut) is applied to the inverted
list and to the real PyBDSF list. Their ratio per S/N bin is the
false-detection fraction, and 1 minus that ratio is the reliability. With
positive and negative artefacts equally likely, this is an estimate of the
false detections, not a bound.

### 4.4 Near bright sources, and effective area

The bright sources are defined as in Stage 02: catalogue sources with peak
> 10 mJy/beam (`bright_sources.bright_peak_mjy`). Completeness and
reliability are also given for positions within 4.5′ of them
(`bright_sources.near_bright_radius_arcmin`; region `near_bright`, the
`near_bright_source` flag) and for the rest of the map (region
`elsewhere`).

The effective area at flux S is the area of the footprint where
5 × local rms < S, that is, where a point source of flux S would pass the
S/N cut (`analysis.area_flux_grid_ujy`). It is given overall and per region,
and is needed for source counts.

### 4.5 Results

The numbers are in `results/stage_03_completeness/completeness_summary.md`.
For the paper:

- completeness at 50 and 90 %, as flux and as peak S/N, per size and region;
- flux boosting (recovered / injected) and position errors against S/N;
- the false detections above the cut, per region.

Imaging v2 (2026-11-04, 4500 injected sources):

| Intrinsic FWHM | 50 % / 90 % completeness [µJy] | peak S/N at 50 % / 90 % |
|---|---|---|
| point | 37 / 83 | 5.0 / 6.3 |
| 2″ | 60 / 100 | 5.1 / 6.3 |
| 4″ | 124 / 198 | 4.8 / 6.0 |
| 8″ | 274 / 596 | 3.5 / 5.0 |

- **Point sources.** They follow the S/N cut: 50 % at 5 × the median rms.
- **Resolved sources.** They need more total flux, because their peak is
  lower. The 8″ sources are catalogued at an injected peak / rms of only
  about 3.5: PyBDSF's fitted-peak error (Condon 1997) falls below the
  local rms when a source covers many beams, so for resolved sources the
  catalogue S/N is higher than peak / rms.
- **Flux boosting** of the PyBDSF fluxes. At injected S/N 5–7 the total
  flux is boosted by 1.18 (point) to 1.36 (8″); the peak by about 1.04.
  Above S/N 10 both are within 2 % of the injected values. The rms position
  error is 0.25″ (point) to 0.75″ (8″) at S/N 5–7.
- **False detections.** Above the cut, 7 sources in the inverted image
  against 164 real ones:
  - more than 4.5′ from the bright sources: 2 against 152, about 1 %;
  - within 4.5′ of them: 5 against 12. Detections there are not reliable
    at S/N < 10, and the largest inverted source has S/N 20, an artefact
    near S20.
    Decision (F. Xu, 2026-11-04): these sources are kept in the
    catalogue with the `near_bright_source` flag and this reliability is
    stated in the paper; there is no extra S/N cut. Revisit this with the
    peeled imaging.

---

## 5. Stage 04: size classes and the final catalogue

Rules agreed with the user on 2026-11-05 (`config/stage_04_catalogue.json`).

### 5.1 Size class

Every source gets one of three size classes from its Stage 02 joint Gaussian
fit (method A), in this order:

1. **resolved**: the observed (not deconvolved) size is at least 3 × the
   restoring-beam major axis, 3 × 2.90″ = 8.7″ (`resolved_beams`).
   - The observed size of a single Gaussian is its FWHM major axis. Every
     cluster member is a single Gaussian and is sized on its own.
   - For a core + diffuse source it is the FWHM major axis of the diffuse
     component.
2. **point**: a single compact Gaussian whose fitted area divided by the beam
   area, (major × minor) / (beam major × beam minor), is no larger than the
   point-source limit at the source's S/N (§5.2).
3. **marginally resolved**: everything else. Core + diffuse sources are
   never point sources.

The extent of a whole cluster (outer edges of all members' half-maximum
ellipses) is given separately as `cluster_extent_arcsec`; it does not enter
the class of the members.

### 5.2 Point-source limit

The fitted size of a true point source scatters above the beam, and more so
at low S/N, because the noise is correlated on scales larger than the beam
(§3.3). The limit is therefore measured on injected point sources:

- The Stage 03 point sources that passed the catalogue selection are injected
  again, at the same positions and peaks, into the native full-band image.
- They are measured with exactly the Stage 02 fit, including the compact /
  diffuse decomposition, but without Monte Carlo errors, which the best fit
  does not depend on.
- In bins of PyBDSF peak S/N (the catalogue S/N), the 95th percentile of the
  area ratio (`envelope_percentile`) is fitted with 1 + a S/N^−b.
- **Floor at high S/N** (user, 2026-11-05). The injections reach S/N ≈ 67, and
  the fitted curve tends to 1 beyond that. Bright injected point sources do
  not get that close: pixelisation and the fit leave a small excess. The
  limit is therefore the curve, but never below a floor: the same
  percentile for the injected point sources above S/N 40
  (`envelope_floor_snr_min`). Without it, sources brighter than the
  injections would be judged against a limit no injected point source meets.

Caveat: injected point sources have exactly the restoring-beam shape, so at
high S/N the limit may be too strict if real point sources are slightly
broadened by residual calibration errors. Deconvolved sizes with Monte Carlo
errors are given in the catalogue for every source.

### 5.3 Morphology flags

These are kept beside the size class: `morph_extended` (the visual class,
with an S/N ≥ 3 mask), `in_cluster` (a member of a split multi-component
source, with `cluster_name`, `n_in_cluster` and `cluster_extent_arcsec`),
`morph_core_diffuse` (compact core plus a diffuse Gaussian),
`near_bright_source` and `flag_below_snr_cut` (a cluster member below the
catalogue S/N of 5).

### 5.4 Products

- **Release catalogue** `m31_xband_catalogue_v2.fits` / `.csv`: units and a
  description for every column (FITS `TCOMMn`), listed in
  `m31_xband_catalogue_v2_columns.md`.
  - Flux densities are in mJy: the adopted values per band with their method
    range, the native fit flux, and the diffuse and mask fluxes.
  - Sizes are given both observed and deconvolved.
  - It also has the spectral index, the 11.5 GHz flags, the size class and
    the morphology flags.
- **One diagnostic figure per source** (`figures/sources/`), in three rows:
  - the image in the full band and the four sub-bands;
  - the method A fit (data, model with component ellipses, residual) and the
    aperture growth curve;
  - the spectrum for every method, with the power law and a summary of the
    numbers.

  The Stage 02 fits are recomputed for the figures and checked to reproduce
  the Stage 02 parameters.
- `figures/qa_resolved_not_extended.pdf`: resolved sources that are not in
  the visual extended class, for a check by eye.
- The online [Source catalogue](catalogue-sources.html) page lists every
  source with its diagnostics.

---

## 6. Decisions made by eye

All are in `config/`, matched to the products by position (1″), and each
lists the image versions on which it was checked (`reviewed_for`).
`pipeline.decision_policy` (Stage 01 config) sets what happens on other
image versions:

- `carry_over` (user, 2026-11-05; the current setting): a decision made on
  an earlier version is applied to new images wherever a source matches its
  position, so a rerun on new images is complete without waiting for a
  review. A carried-over decision with no match is skipped, not an error.
- `reviewed_only` (the rule until 2026-11-05): a decision waits until its
  `reviewed_for` lists the new version.

A decision reviewed for the current version that finds no match stops the
run, so a reviewed decision cannot be dropped silently. `--stage decisions`
writes `results/decisions_check.md`: for every decision, its state
(reviewed, carried over or not applied), the nearest current detection or
catalogue source, its separation and S/N, and whether it was applied. The
Stage 01 and Stage 02 summaries also count the carried-over decisions.

| Where | Key | Imaging v2 |
|---|---|---|
| `stage_01_detection.json` | `catalog_selection.visual_additions` | 11 detections below S/N 5 kept as real |
| `stage_01_detection.json` | `catalog_selection.visual_rejections` | 1 record (PyBDSF 167, added then rejected); not used by the code |
| `stage_02_photometry.json` | `source_overrides.sources` | 15 sources: 10 extended, 4 single-component, 2 with given components (one extended source is also single-component) |

Each entry has a `note` saying why. Of the overrides, the bright sources
J004141.25+410333.4 (two Gaussians) and J004251.62+412634.3 (one) are
choices to avoid fitting the radial artefact spokes with extra Gaussians;
with peeled images they may no longer be needed.

---

## 7. Products

### Stage 01 (`results/stage_01_detection/`)

| File | Contents |
|---|---|
| `catalogs/pybdsf_fullband_srl/gaul.fits` | raw PyBDSF lists |
| `catalogs/m31_xband_sources_snr5.fits` | catalogue: name, PyBDSF ids, position, fluxes, `snr_peak`, sizes (arcsec, FWHM and deconvolved), `S_Code`, `n_gaussians`, `total_over_peak`, `pb_response`, `selection` (`snr`/`visual`), `edge_fraction` |
| `maps/` | PyBDSF rms, mean, model, residual |
| `figures/` | source map, catalogue properties, `cutouts/` gallery |

### Stage 02 (`results/stage_02_photometry/`)

`catalogs/m31_xband_photometry_snr5_cb4p2as.fits`, one row per catalogue
source after the split (218), sorted by RA. Column groups (`<band>` = fullband, spw1–spw4; `<m>` = tmpl, ap,
bdsf, adopt):

| Columns | Meaning |
|---|---|
| `Name`, `Source_id`, `Isl_id`, `S_Code`, `snr_peak`, `pb_response`, `selection`, `edge_fraction` | from Stage 01 |
| `cluster_id`, `cluster_name`, `n_in_cluster` | split of multi-component sources (§3.2) |
| `source_class`, `single_component` | overrides (§6) |
| `group_id`, `group_size`, `n_components`, `bright_source`, `near_bright_source`, `sep_bright_arcmin` | crowding (§3.2) |
| `RA`, `DEC`, `E_RA`, `E_DEC`, `fit_*` | method A (§3.3); `fit_model` = single / pybdsf components / given components / compact / compact+diffuse; `fit_size_at_limit`, `fit_peak_residual_sigma`, `fit_decomposition_flagged` |
| `has_diffuse`, `diffuse_fit_*`, `diffuse_RA/DEC`, `diffuse_<band>_tmpl_*` | diffuse component (§3.4) |
| `has_mask`, `mask_*` | extended-source mask (§3.7); `mask_hdu` names the cutout |
| `apn_*` | method B, native full band (§3.5) |
| `nu_<band>`, `<band>_<m>_flux/_err_stat/_err/_ok`, `<band>_ap_correction`, `<band>_ap_blend_fraction`, `<band>_bdsf_sep/_n_within`, `<band>_methods_lo/hi`, `<band>_n_methods` | per-band photometry (§3.6) |
| `<m>_alpha_*`, `<m>_E_alpha_*`, `<m>_chi2red_*`, `<m>_*11p5*`, `<m>_passes_*`, `<m>_AME_candidate` | spectral indices and flags (§3.8) |

Also: `m31_xband_components_*.fits` (every fitted component, with its role),
`photometry_injection_recovery.fits`, `maps/extended_source_masks_*.fits`
(one uint8 cutout with WCS per extended source, header keys `SRCNAME`,
`SNRTHR`, `FLUX`), `maps/extended_source_segmentation_*.fits` (full grid,
value = Stage 01 catalogue row + 1), the common-beam images,
`metadata/group_fits.json` (every group's fit, decomposition diagnostics),
the QA PDF and summaries.

### Provenance

Each stage writes `metadata/provenance.json` with a signature over its
settings, input-file fingerprints and the source of the modules it runs. A
stage is *current* only if all three are unchanged and its products exist;
`--stage status` reports this. Stage 02 and 03 refuse to run on an
out-of-date Stage 01.

Stage 03 keeps two signatures in `metadata/completeness_signature.json`.
The **realisations** signature covers the images, the Stage 01 detections
and rms map, the PyBDSF and injection settings, and the injection code. The
**analysis** signature covers in addition the matching, selection and
bright-source settings and the rest of the code. A change to the analysis
alone re-analyses the cached realisations in about a minute. A change to
the realisations requires `--force`, which discards them and runs them
again (about 12 minutes).

### Stage 03 (`results/stage_03_completeness/`)

| File | Contents |
|---|---|
| `completeness_summary.md/.json` | summary: 50/90 % thresholds, flux and position recovery, false detections |
| `catalogs/injected_recovered.fits` | every injected source: position, size, injected total and peak flux, PB, local rms, injected S/N, `sep_bright_arcmin`, `near_bright_source`, `recovered`, `in_catalog`, the matched PyBDSF fluxes, S/N, offsets and edge fraction |
| `catalogs/completeness_vs_flux.csv` | completeness vs injected total flux, per `size` and `region` (`all`, `near_bright`, `elsewhere`), with Wilson 68 % intervals |
| `catalogs/completeness_vs_snr.csv` | the same vs injected peak S/N, per size and for all sizes |
| `catalogs/recovery_vs_snr.csv` | per size and S/N bin: percentiles of total and peak flux ratios, median and rms position offsets |
| `catalogs/reliability_vs_snr.csv` | selected real and inverted-image detections per S/N bin and region |
| `catalogs/effective_area.csv` | area where 5 × rms < S, overall and per region |
| `catalogs/realizations/`, `inverted_srl.fits` | per-realisation injected lists and PyBDSF outputs (cache) |
| `figures/completeness`, `flux_recovery`, `effective_area` (.png/.pdf) | figures |

---

## 8. Processing a new imaging delivery

For example, re-imaged data with the bright sources peeled.

**Automatic rerun (user, 2026-11-05).** The whole catalogue is redone by one
command:

1. Put the delivery under `data/JVLA/X-band/C-Array/<version>/delivery/`,
   with the v2 file names (`M31.Xband.<version>.final.image.tt0.fits`,
   `….spw1.image.tt0.pbcor.fits`, …). Paths and file names in
   `config/stage_01_detection.json` contain `{version}`, so only
   `pipeline.image_version` changes. If the new delivery is named
   differently, edit the file names there (and the sub-band
   `nominal_frequency_ghz` if the bands change).
2. `python scripts/run_m31_pipeline.py --stage all`. It runs `validate`,
   `detection`, `gallery`, `photometry`, `completeness`, `catalogue` and
   `decisions` in order, stopping at the first error. A stage that is
   already current is skipped. Stage 03 realisations made for the previous
   images are discarded and rerun (a manual `--stage completeness` stops
   and asks for `--force` instead).
   - The decisions made by eye on v2 are carried over (§6).
   - The common beam, the Stage 02 rms boxes and the point-source limit
     (Stage 04, from new injections) follow the new images automatically.
   - Multi-component sources are split into their components again (§3.2).
   - The release catalogue is named after the version
     (`m31_xband_catalogue_<version>.fits`).
3. Rebuild the local pages with `python scripts/build_catalogue_pages.py`.
   The source catalogue page takes its numbers from the products; the log
   and methods text are written by hand.

The results folders are overwritten (user, 2026-11-05); copy them first to
keep the previous products.

**Review afterwards.** The run is complete without a review, but these are
for a look by eye:

- `results/decisions_check.md`: each carried-over decision, with the new
  source it matched. Check its gallery panel and Stage 02 QA page, then add
  the new version to `reviewed_for`, or edit or delete the decision. A
  decision with no match is listed as "carried over, no match".
- New detections just below S/N 5 (gallery) that might be added by eye.
- The Stage 02 QA PDF. With peeled images, check whether the bright-source
  settings (`crowding.bright_*`) and the bright-source overrides are still
  needed.
- If the pixel size or beam changes a lot, the Stage 01 rms boxes (in
  pixels).

After any change to the decisions, run `--stage all` again: only the stages
affected are recomputed.

---

## 9. Known limitations

- Injections (Stage 02 and 03) are made in the image plane: they sample the
  noise, PyBDSF and the photometry, not the deconvolution of faint emission.
- Stage 03 injects isolated sources (≥ 20″ from real detections), so its
  completeness excludes confusion with neighbours; the visually classed
  extended sources (15–60″, non-Gaussian) are not represented by the
  injected sizes. The flux boosting it measures is that of PyBDSF; the
  adopted Stage 02 fluxes have their own injection test (§3).
- The noise autocorrelation is broader than the restoring beam, a sign of
  uncleaned faint emission (JvM effect); fluxes of the faintest sources are
  correspondingly uncertain.
- The compact/diffuse choice and the extended class are model-dependent;
  the thresholds above make them reproducible, not unique. The Stage 02
  injection test does not yet include compact + diffuse sources.
- Cluster members come from PyBDSF's decomposition (or components given by
  eye). Where a member is a Gaussian fitted to part of one smooth
  structure rather than a separate object, its point / resolved class
  describes that Gaussian only; `cluster_extent_arcsec` gives the size of
  the whole.
- Residual artefacts around the two brightest sources (radial spokes) remain
  in imaging v2; sources within 4.5′ of them are flagged.
- For extended sources the Gaussian and mask fluxes can differ several-fold;
  interferometric filtering means both may miss flux on scales approaching
  the largest angular scale of the C configuration at X band.
