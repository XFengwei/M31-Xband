# Catalogue log

## Current v3 selection

ID 171 is one extended region as of 26 December. Seven extended-only parents leave 177 compact parents and 201 projected entries. Keep nearby emission distinct when drawing the region.

### 2026-12-26 · Parent review

The author retained the quantitative cuts after the interior review. No visual rescues. Recomputed 285 positive and 76 negative ratios, preserving the raw run. The new parent table adds ten and omits eighteen relative to the 186-row historical table. The 178 parents include 19 projected splits and four combined-flux entries. ID 0 uses Gaussian 0 alone. ID 94 has the sole matching v2-only fit override.

### 2026-12-25 · Detection thresholds adopted

Keep the original F2 5σ/3σ detections. The author declined a lower PyBDSF threshold test. At PB ≥ 0.15, lowering the strict PB-scaled peak S/N cut from 5 to 4.75 adds 11 positive rows and no negatives (173/2 to 184/2). IDs 25 and 61 among the additions are extended only. Compact additions are 7, 23, 32, 45, 59, 158, 184, 189 and 208.

The six extended-only IDs passing the numerical cuts are 21, 25, 34, 61, 91 and 167. This leaves 178 compact parent detections. The gallery and Sect. 5.1 use this selection. On 26 December the production selector and Stage 03 reference were aligned. No photometry or completeness run yet.

[Gallery](../results/stage_01_detection/figures/cutouts/selection_review.html) · [Counts](../results/negative_pix5_isl3/reliability.csv) · [Pipeline status](../README.md)

## Historical v2 record

<!-- meta
eyebrow: JVLA 25A-196 · X-band · imaging v2 · source catalogue
Status: <span class="pill ok">Stages 01–04 done</span> 2026-11-05, imaging v2; written on the laptop
Pipeline: <code>scripts/run_m31_pipeline.py</code> in the laptop project <code>~/Projects/M31</code>
Methods: <a href="catalogue-methods.html">Catalogue methods</a>, the reference for settings, decisions and products
-->

This is the working log of the source catalogue built from the v2 images:
what was done, in order, what was decided and by whom, and the numbers each
step produced. How each step works, and every setting, is described on the
[Catalogue methods](catalogue-methods.html) page.

## 1. Status

| Stage | Command | Status | Result |
|---|---|---|---|
| 01 detection | `--stage detection` | <span class="pill ok">done</span> 2026-11-04 | 212 PyBDSF sources; catalogue of 189 |
| 01 gallery | `--stage gallery` | <span class="pill ok">done</span> 2026-11-03 | one 1′ × 1′ panel per PyBDSF detection |
| 02 photometry | `--stage photometry` | <span class="pill ok">done</span> 2026-11-05 | 218 sources (multi-component sources split) in 177 groups, five bands |
| 03 completeness | `--stage completeness` | <span class="pill ok">done</span> 2026-11-05 (rerun, identical) | 50 / 90 % at 37 / 83 µJy (point sources) |
| 04 catalogue | `--stage catalogue` | <span class="pill ok">done</span> 2026-11-05 | 218 sources: 97 point, 98 marginally resolved, 23 resolved; [source catalogue](catalogue-sources.html) |
| — | `--stage decisions` | <span class="pill ok">done</span> 2026-11-04 | 27 decisions made by eye, all reviewed for v2 |

Stages 01–04 are current for imaging v2: their recorded settings, inputs
and code match what is on disk.

## 2. Pipeline set-up (2026-11-03)

- The laptop project was reorganised: the root holds only `README.md`,
  `config/`, `data/`, `docs/`, `results/` and `scripts/`. The analysis
  notebooks were moved to `scripts/notebooks/legacy/`.
- The pipeline uses imaging v2 only. The v1 images are kept but not used,
  and the earlier v1/v2 comparison scripts and results were removed (user:
  no version comparisons).
- Three stages, each with one JSON configuration in `config/` and its own
  results folder. Stage 02 follows the crowded-field method developed for
  the MeerKAT knots of IRAS 16060−5146.

## 3. Stage 01: detection and catalogue

**2026-11-03.**
- PyBDSF runs on the full-band image: islands on the flat-noise image,
  fits on the PB-corrected image. Settings: `thresh_pix` 5, `thresh_isl`
  3, `rms_box` (197, 49), with a smaller box near bright sources.
- Result: 212 sources (259 Gaussians); median local rms 7.4 µJy/beam over
  0.282 deg².
- The first catalogue cut, fitted peak S/N > 5, kept 182.
- A gallery of 1′ × 1′ panels was made for all 212 detections, accepted and
  dropped, for a later online gallery. Overview sheets are at 220 dpi.

**2026-11-03, visual review (user).**
- Of the dropped detections, 12 were accepted by eye as isolated from the
  background although below S/N 5: PyBDSF 167, 107, 091, 072, 062, 039,
  042, 046, 060, 008, 187 and 002.
- PyBDSF 062 looked like several Gaussian components; it was later fitted
  as one (§4).

**2026-11-04.**
- PyBDSF 167 was removed again (user): its Stage 02 fit grew into a 77″
  stripe, so it is a suspicious feature, not a source. It is kept in the
  configuration as a visual rejection, for the record.
- An edge cut was added (user): a source is dropped when more than 35 % of a
  circle of radius max(FWHM, 2 beams) around it lies outside the mosaic.
  This removed 4 sources, including the one on QA page 180.

**Catalogue:** 189 sources = 178 with fitted peak S/N > 5 + 11 visual
additions (166 single-Gaussian, 23 multi-Gaussian). Total flux densities
0.023–30.8 mJy, median 0.137 mJy.

## 4. Stage 02: photometry

Each source is measured in the full band and the four sub-bands:
- joint Gaussian fits per group of neighbouring sources (method A, native
  beam);
- growth-curve apertures;
- fixed-shape templates and PyBDSF at a common 4.2″ beam.

The QA pages show every group. They were reviewed in several rounds.

### QA round 1 (2026-11-03 → 04, user)

| QA page(s) | Finding | Change |
|---|---|---|
| 15 | elongated feature (PyBDSF 167) | removed from the catalogue (§3) |
| 22, 25, 87, 119, 128, 138, 142, 177 and more | real extended sources | 10 sources classed as extended: Gaussian fit plus an S/N ≥ 3 mask, masks kept for cross-matching |
| 49, 51, 117 and other faint sources at the size limit | a single Gaussian grows to its limit | compact vs compact + diffuse decomposition (user's idea) |
| 89 | one extended source fitted with two Gaussians | single component |
| 118 | the fit loses the peak | criterion: *the model must capture the peak* (residual at the brightest pixel ≤ 2σ) |
| 80 | methods disagree | single Gaussian; the extra components fitted sidelobe wings |
| 180 | source at the mosaic edge | edge cut (§3) |

Changes to the code made during this round:
- The size limit is now set per component, max(2.5 × the PyBDSF FWHM,
  3 beams), instead of one limit for the whole group. The group-wide limit
  had let PyBDSF 167 grow to 77″.
- A test that forced unresolved sources to the beam shape was tried and
  rejected. The noise autocorrelation (3.96″ × 3.16″) is broader than the
  beam (2.90″ × 2.42″), so the test forced 150 of 194 sources to the beam.
  Sources whose fitted size ends at its limit are flagged instead.
- The diffuse component's centre is kept within 1.6 beams of the peak; it
  had wandered to neighbouring blobs.
- PyBDSF fluxes are left out of the adopted flux of decomposed sources: they
  include the diffuse emission (page 112: 380 against 87 µJy).

### QA round 2 (2026-11-04, user)

- Pages 1, 68 and 158 hide several sources under the colour stretch; the
  QA pages now use an asinh stretch.
- Page 1 has three real components and one artefact, which was dropped.
- Pages 68 (S20) and 158 have bright, non-Gaussian cores with radial
  spokes. They are fitted with two and one Gaussians, so that no extra
  components fit the spokes. Their χ²_red stays at 5.7 and 7.9 because of
  the spokes.
- Pages 79, 88, 115 and 117 are fine. The user is happy with the extended
  sources and with the compact + diffuse fits.

### Result (2026-11-04)

- 189 sources in 177 groups, no failed fits, median χ²_red 0.72.
- Fit models: single 152, PyBDSF components 17, compact 9,
  compact + diffuse 9, given components 2. In 14 fits the size ends at its
  limit.
- Injection test of the photometry: fitted flux / true 1.005 (16–84 %:
  0.90–1.13), template sub-band flux / true 1.000, template α bias +0.06.
- Adopted four-band spectral index: median −0.21 (170 sources), −0.37 at
  S/N > 20.
- Very diffuse extended sources have Gaussian and mask fluxes that differ
  several-fold: page 24, 2.4 against 0.26 mJy; page 21, 2.4 against
  0.72 mJy.
- J004151.01+411703.5 (page 77), next to a mosaic gap, is unreliable
  (compact 30 ± 51 µJy, aperture −6 µJy). It is noted, not yet resolved.

## 5. Documentation and new imaging (2026-11-04)

Requested by the user before Stage 03, because a re-imaging of v2 with the
bright sources peeled was then expected:

- Every decision made by eye carries the image versions it was checked on
  (`reviewed_for`) and is applied only to those. This covers 11 visual
  additions, 1 rejection and 15 Stage 02 overrides.
- `--stage decisions` reports what each decision corresponds to in new
  products.
- The common beam and the Stage 02 rms boxes are worked out from the beams
  (4.2″; (312, 78) and (117, 29) px for v2).
- Stage signatures include a fingerprint of the code each stage runs.
- `docs/catalogue_methods.md` (the [Catalogue methods](catalogue-methods.html)
  page) has a checklist for a new delivery.
- Check: on a simulated new version no decision is applied (catalogue 178,
  27 decisions listed for review). Rerun on v2, the photometry table is
  identical in every column.

The [Peeling test](peeling-test.html) on Node-04 has since found no
measurable gain (2026-11-04): the artefacts around S20 and A remain.
Re-imaging is therefore not expected for now, and the catalogue stays on
the delivered v2 images.

## 6. Stage 03: completeness and reliability (2026-11-04)

The plan was approved by the user:
- inject point sources and Gaussians of 2, 4 and 8″ intrinsic FWHM,
  30 × 150 in all, with peak 10–400 µJy/beam, into both full-band images;
- rerun PyBDSF with the Stage 01 settings;
- count a source as catalogued when it passes the automatic selection
  (S/N and edge cut);
- estimate false detections from the sign-inverted images, with the same
  selection;
- give results separately near the two bright sources.

The run took about 12 minutes on 6 workers.

| Intrinsic FWHM | 50 % / 90 % complete (µJy) | Injected peak S/N at 50 % / 90 % |
|---|---|---|
| point | 37 / 83 | 5.0 / 6.3 |
| 2″ | 60 / 100 | 5.1 / 6.3 |
| 4″ | 124 / 198 | 4.8 / 6.0 |
| 8″ | 274 / 596 | 3.5 / 5.0 |

![Completeness by size, near and away from the bright sources, and the false-detection fraction](assets/cat_completeness.png)

- Resolved sources enter the catalogue at a lower peak/rms than point
  sources. PyBDSF's peak error falls below the local rms when a source
  covers many beams, so its S/N is higher than peak/rms. This should be
  stated in the paper.
- **Flux boosting** of the PyBDSF fluxes at injected S/N 5–7: total flux
  1.18 (point) to 1.36 (8″), peak about 1.04. Above S/N 10 both are within
  2 %.
- **Position errors** at S/N 5–7: 0.25″ (point) to 0.75″ (8″).

![Flux and position recovery](assets/cat_flux_recovery.png)

**False detections** (inverted image, same selection): 7 above the cut,
against 164 real sources.

| Where | Inverted (false) | Real |
|---|---|---|
| more than 4.5′ from the bright sources | 2 | 152 |
| within 4.5′ of them | 5 | 12 |

The worst false detection is an S/N 20 artefact near S20.

**Decision (user, 2026-11-04).**
- The 12 sources within 4.5′ of the bright sources stay in the catalogue,
  flagged, and their lower reliability is stated in the paper; there is no
  extra S/N cut.
- The flag was renamed from `in_bright_zone` to `near_bright_source`, with
  the distance in a new column `sep_bright_arcmin` (user).

The Stage 03 cache was split: changing the analysis alone re-analyses the
saved realisations in about a minute, while changing the injections needs
`--force`.

## 7. Stage 04: size classes and the final catalogue (2026-11-05)

**Images final (user, 2026-11-05).** The peeling test did not improve the
images, so the catalogue stays on the delivered v2 images and the earlier
results stand.

**Size classes (user, 2026-11-05),** agreed in a side discussion and
adjusted by the user so that "resolved" uses the observed rather than the
deconvolved size:
- **resolved**: observed size ≥ 3 × the beam major axis (8.7″);
- **point**: one compact Gaussian whose fitted area / beam area is within
  the point-source limit: the area that 95 % of injected point sources of the same S/N stay below;
- **marginally resolved**: everything else.

Multi-component sources are sized by all their components together, core +
diffuse sources by the diffuse component. Morphology flags (extended,
multi-component, core + diffuse, near bright source) are kept beside the
class.

The **point-source limit** comes from the 680 Stage 03 point sources that
passed the catalogue selection. They were injected again and fitted with
exactly the Stage 02 fit. The 95th percentile of the area ratio is
1 + 14.1 S/N^−1.58: 2.1 at S/N 5, 1.37 at 10 and 1.07 at 30.

**Limit at high S/N (user, 2026-11-05).** The curve tends to 1 at high S/N, but
the 87 injected point sources above S/N 40 reach 1.057 (95th percentile),
because pixelisation and the fit leave a small excess. The limit is
therefore not allowed below 1.057; the floor takes over from S/N 33.

This moved three sources from marginally resolved to point:
- source A (J004251.62+412634.3, S/N 510, ratio 1.037);
- J004210.37+410225.3 (S/N 64, 1.040);
- J004134.28+410105.8 (S/N 49, 1.047).

Three bright single Gaussians stay marginally resolved, with ratios 1.07–1.09
above every bright injection: J004152.39+404642.3, J004112.19+404602.7 and
J004226.65+411804.8 (deconvolved majors 0.9–1.0″, 6–8σ).

![Point-source limit](assets/cat_point_envelope.png)

Before the split of multi-component sources (189 sources; the split follows below):

| Size class | Sources | extended | multi-component | core+diffuse | near bright source |
|---|---:|---:|---:|---:|---:|
| point | 87 | 0 | 0 | 0 | 7 |
| marginally resolved | 75 | 2 | 10 | 2 | 4 |
| resolved | 27 | 8 | 9 | 7 | 1 |
| all | 189 | 10 | 19 | 9 | 12 |

- 19 sources are resolved but not in the visual extended class: 3 single
  Gaussians, 9 multi-component and 7 core + diffuse. Their diagnostic
  figures are collected in `figures/qa_resolved_not_extended.pdf` for a
  check by eye. They include the 7 large sources named in the side
  discussion.
- Two visually extended sources fall below 8.7″ (6.3″ and 7.0″) and are
  marginally resolved.
- **Release catalogue:** `m31_xband_catalogue_v2.fits` / `.csv`, 75
  columns after the split, with units and a description each.
- **Diagnostics:** one figure per source showing the images in five bands,
  the fit and aperture, and the spectrum, browsable on the
  [Source catalogue](catalogue-sources.html) page.
- **Check:** the Stage 02 fits were recomputed for the figures and reproduce
  the Stage 02 parameters exactly (177 groups).

### Multi-component sources split (user, 2026-11-05)

The user asked for sources fitted with several Gaussians to be decomposed
into individual sources, each with its own classification, and associated
with each other in the table. Stage 02 now does this (`split_multi_component`
in `config/stage_02_photometry.json`; Catalogue methods §3.2):

- Each component of the 19 multi-component sources is a catalogue source
  with its own name, photometry, spectrum, size class and diagnostic
  figure. 189 → 218 sources: 19 clusters (13 of two members, 4 of three,
  2 of five), 48 members.
- `cluster_name` is the Stage 01 name of the parent, `n_in_cluster` the
  number of members, `cluster_extent_arcsec` the extent of the whole
  cluster. On the [Source catalogue](catalogue-sources.html) page a
  member links to its siblings, and "cluster member" can be filtered.
- Members are fitted together, one Gaussian each, and are not
  decomposed into compact + diffuse. Their PyBDSF band fluxes are not
  used, since a PyBDSF band source may be the whole cluster.
- One member, J004246.77+410123.2 (S/N 3.7), is below the catalogue S/N;
  it is kept and flagged `flag_below_snr_cut`.
- **Unsplit sources:** fits and fluxes are unchanged except for three
  sources 7–48″ from a cluster, whose neighbour masks and joint fits now
  use the members: adopted full-band flux changes ≤ 2 % (largest
  J004146.71+411847.2, 0.385 → 0.376 mJy, 7″ from a member). Distances to
  the bright sources move by < 0.01′; 14 sources are now near a bright
  source, because two bright sources were split.

Size classes after the split:

| Size class | Sources | extended | cluster member | core+diffuse | near bright source |
|---|---:|---:|---:|---:|---:|
| point | 97 | 0 | 10 | 0 | 7 |
| marginally resolved | 98 | 2 | 33 | 2 | 6 |
| resolved | 23 | 8 | 5 | 7 | 1 |
| all | 218 | 10 | 48 | 9 | 14 |

- Before the split the 19 parents were 10 marginally resolved and 9
  resolved (by the extent of all components). Their 48 members are 10
  point, 33 marginally resolved and 5 resolved, each by its own Gaussian.
- Resolved but not in the visual extended class: 15 (8 single Gaussians,
  7 core + diffuse), collected in `figures/qa_resolved_not_extended.pdf`.
- The Stage 02 fits recomputed for the figures still reproduce Stage 02
  exactly (177 groups).

## 8. Automatic rerun for new images (user, 2026-11-05)

The source catalogue is **on hold** while the images are re-cleaned on the
server. The user asked that every step can be redone automatically once the
new images arrive. Changes:

- `--stage all` runs validate, detection, gallery, photometry,
  completeness, catalogue and decisions in order, skipping current stages
  and stopping at the first error. Under `--stage all`, Stage 03
  realisations made for other images are discarded and rerun. A manual
  `--stage completeness` still stops and asks for `--force`.
- The image version is filled into the Stage 01 paths and file names
  (`{version}`); a new delivery needs only `pipeline.image_version`. The
  release catalogue is `m31_xband_catalogue_<version>.fits`.
- Decisions made by eye are carried over to new images by position
  (`pipeline.decision_policy: carry_over`, decision C14, user choice), and
  listed in `results/decisions_check.md` for review afterwards. An
  unmatched carried-over decision is skipped and listed.
- Results are overwritten in `results/` (user choice, no per-version
  folders).

Tests on the v2 images:

| Test | Result |
|---|---|
| `--stage all` on v2 (every stage stale after the code changes) | Stage 01, 02 and 04 tables identical to the products before the change; Stage 03 rerun from new realisations, summary identical; second run (Stages 01–02 current, skipped) took 17 min |
| v2 run as a new version `v2carry`, from empty results folders | all 26 applicable decisions carried over and applied (separation 0″); catalogue, size classes, photometry, components and completeness identical to v2 |

The first official run stopped at Stage 03 because the stored realisations
no longer matched. This is what led to the automatic discard under
`--stage all`.

## 9. Where things are

| What | Where |
|---|---|
| Pipeline code and configuration | laptop `~/Projects/M31/scripts/`, `config/` |
| Catalogue (Stage 01) | `results/stage_01_detection/catalogs/m31_xband_sources_snr5.fits` |
| Photometry, spectral indices, flags (Stage 02) | `results/stage_02_photometry/catalogs/m31_xband_photometry_snr5_cb4p2as.fits` |
| Extended-source masks | `results/stage_02_photometry/` (multi-extension FITS and segmentation map) |
| QA pages of every group | `results/stage_02_photometry/figures/qa_groups_cb4p2as.pdf` |
| Per-source gallery | `results/stage_01_detection/figures/cutouts/` |
| Completeness and reliability | `results/stage_03_completeness/completeness_summary.md` and `catalogs/` |
| Final catalogue (218 sources, clusters), size classes, diagnostic figures (Stage 04) | `results/stage_04_catalogue/catalogs/m31_xband_catalogue_v2.*`, `figures/sources/` |
| Decisions made by eye | `config/stage_01_detection.json`, `config/stage_02_photometry.json`; report `results/decisions_check.md` |
| Sources of these pages | `docs/catalogue_log.md`, `docs/catalogue_methods.md`, `docs/catalogue_index.json`; built by `scripts/build_catalogue_pages.py` |
| Copy on Node-04 | `imaging_v2/docs/` (these pages) and `imaging_v2/docs/_src/catalogue/` (their sources) |
