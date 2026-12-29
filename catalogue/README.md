# Compact radio sources in the southern disk of M31

This pipeline reads the JVLA X-band FITS files produced by the [imaging pipeline](../README.md).
It runs independently of CASA. The reduction ends at delivery and never starts the catalogue.

## Inputs and outputs

Use Python 3.12 with the packages in [scripts/requirements.txt](scripts/requirements.txt),
including PyBDSF 1.14.1. Run commands from this directory with the catalogue environment active.

The default input is the repository's `delivery/` directory. To use an existing delivery elsewhere,
put its path on one line in `config/delivery.local` next to the Stage 01 JSON. Relative paths
start here in `catalogue/`. The optional `{version}` placeholder expands to the configured image
version. This ignored file overrides only `pipeline.data_dir`. Omit it to use the default.

Stage 01 uses the uncorrected F2 image for detection and the primary-beam-corrected F2 image
for measurements. It also references the F2 primary beam and model. The four M4 sub-bands
retain the internal labels `spw1` through `spw4`. All stages share the Stage 01 input settings.
Generated files stay under the Git-ignored `catalogue/results/`.

## Current selection on v3 F2

[Review the sample](results/stage_01_detection/figures/cutouts/selection_review.html) · [Results guide](results/README.md) · [Methods](docs/catalogue_methods.md)

Detect at 5σ/3σ. Apply PB ≥ 0.15 and PB-scaled fitted parent S/N > 4.75. Route seven regions to direct aperture photometry. No visual additions, component threshold or edge veto. Stage 02 measured 199 entries from the other 177 parents.

The saved detection is complete. The standalone scripts/selection_gallery.py refreshes the parent tables and webpage from those raw FITS lists and F2 images after checking provenance. It uses the production selector. Stage 03 shares the same numerical rule. Historical 3σ/2σ, alternative peaks and half-band checks never feed selection.

Stage 02 uses native Gaussian and forced sub-band template fluxes. See the methods for calibration terms. Completeness refers to detection before decomposition. Obtain approval before running any stage.

## Supervised run

Start with `python scripts/run_m31_pipeline.py --stage validate`. Run one stage at a time,
review its output and obtain approval before continuing.

1. `validate` checks the FITS inputs and their common grid.
2. `detection` finds candidates with PyBDSF and applies the selection rules.
3. `gallery` produces cutouts for inspection.
4. `decisions` lists positional matches to earlier visual decisions in
   `results/decisions_check.md`. Review these before photometry.
5. `photometry` measures flux densities and spectral indices.
6. `completeness` measures recovery and reliability.
7. `catalogue` validates the saved measurements and builds the v3 release.

### Stage 04 release

Before Stage 04, run `python scripts/extended_spectra.py` with the saved
Stage 02 common-beam maps, growth measurements and paired blank apertures.
This produces the seven AP spectra and review gallery in `results/extended_spectra/`.
After approval, run `python scripts/run_m31_pipeline.py --stage catalogue`.
The [published catalogue](https://xfengwei.github.io/M31-Xband/) contains the
206 sources and the component, aperture and detection supplements. See
the [column guide](https://xfengwei.github.io/M31-Xband/release/columns.html)
for units. Local products are under `results/stage_04_catalogue/`. Extract
`website.zip` and open index.html to review them offline.

To prepare the validated archive in a separate gh-pages checkout, run
`python scripts/prepare_release_site.py /path/to/pages-checkout`.
This writes the release tables, browser guide and diagnostics into that checkout.
Review changes before publishing. Stage 04 does not refit sources or publish to GitHub.
A successful run ends with verified checksums and a completion line in
`results/stage_04_catalogue/run.log`. Review [the release procedure](docs/catalogue_methods.md#5-stage-04--reviewed-v3-release)
before using another delivery.

The [methods](docs/catalogue_methods.md) and [log](docs/catalogue_log.md) record the adopted v3 selection above the historical v2 material.

[Stage 02 review](results/stage_02_photometry/figures/photometry_review.html) covers 168 groups. The 42 priority entries prompt inspection and do not change selection. Regenerate with `python scripts/photometry_review.py` using the saved results and Poppler.

## Rebuild the public catalogue

The [published site](https://xfengwei.github.io/M31-Xband/) lives on
`gh-pages`. The source lives here on `catalogue`. The site builder reads
saved results and does not run reduction, detection or photometry.

From `catalogue/`, use the v3 delivery configured above and the original
`results/` tree. Neither the FITS delivery nor the intermediate results
are included in Git. The public CSV downloads alone are insufficient.

- Stage 01 supplies the PyBDSF full-band source list and `selection_review.csv`
  from `scripts/selection_gallery.py`.
- Stage 02 supplies the photometry CSV, component FITS table, group fit JSON,
  original vector QA PDF and `photometry_review.csv`. The review script uses
  Poppler. Keep the original PDF because the builder reads aperture positions,
  masks and growth samples from its vector paths. The tested environment uses
  Matplotlib 3.11.2 and pandas 3.0.6.
- The extended source inputs under `results/extended_uncertainty/` are
  `estimates.csv`, `profiles.csv` and `growth_1p5R.pdf`. The corresponding
  analysis scripts are `extended_growth_review.py` followed by
  `extended_uncertainty.py`. Keep `blanks.csv` for the sub-band covariance.

With those inputs available, choose a fresh output directory outside the
repository. Keep Python assertions enabled for the snapshot checks.

```sh
site=$(mktemp -d)
python scripts/compare_photometry.py
python scripts/extended_spectra.py
python scripts/build_catalogue_site.py "$site"
python -m http.server 8000 --bind 127.0.0.1 --directory "$site"
```

Open [the preview](http://127.0.0.1:8000/). Check detection 190 for a group
fit and detection 25 for extended photometry. This snapshot expects 285
detections, 199 compact entries in 168 groups and seven extended sources.
Publishing the output to `gh-pages` is a separate step.

The combined table in results/methods/catalogue.csv joins 184 selected detections to 206 entries by parent. Adopt a successful reviewed fit with positive flux and uncertainty (G1 for one Gaussian, GM for a sum). For the seven regions without assigned components use signed aperture sums (AP). The build stops on unexpected missing fits. G and AP are in µJy, R and diameters in arcsec. G_inside integrates the trial model over the unmasked aperture. The review flag marks |G/AP − 1| > 0.20. Keep the original quality flags. This comparison needs the saved Stage 02 results, extended measurements and native F2 image.
