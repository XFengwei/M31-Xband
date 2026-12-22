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
7. `catalogue` assembles the source table and diagnostics.

The [methods](docs/catalogue_methods.md) and [log](docs/catalogue_log.md) document v2.
Their historical results and commands do not describe a completed v3 run.
