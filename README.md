# M31 X-band Survey

JVLA X-band imaging and radio source catalogue of the southern disk of M31.

[![Interactive source catalogue — View online](https://img.shields.io/badge/Interactive_Source_Catalogue-View_online-1c5cab?style=for-the-badge)](https://xfengwei.github.io/M31-Xband/)

Explore 199 compact sources and seven extended sources. Inspect individual images,
Gaussian decompositions and radio spectra for compact sources, and aperture
measurements and growth curves for extended sources.

| Resource | Description |
|---|---|
| [Data reduction](#imaging-pipeline-of-the-x-band-mosaic-vla-25a-196) | Imaging and self-calibration |
| [Source catalogue pipeline](https://github.com/XFengwei/M31-Xband/tree/catalogue/catalogue) | Source extraction, photometry and completeness |
| [Interactive catalogue](https://xfengwei.github.io/M31-Xband/) | Source images and measurements |

## Imaging pipeline of the X-band mosaic (VLA 25A-196)

The end-to-end imaging pipeline of the VLA X-band (8-12 GHz) continuum mosaic of M31, project 25A-196 (67 pointings, 25 execution blocks).
It starts from the pipeline-calibrated visibilities and makes the published images:

- **F1:** the full-band image of all 67 pointings (self-calibrated, with direction-dependent treatment of the brightest sources);
- **F2:** F1 with an additional clean of the faint extended emission;
- **four sub-band images** (common uv range, common beam) and the in-band spectral index;
- **the delivery folder** with the final FITS files.

Design:
- **One input:** `input/m31_9s_data.mms` (67 pointings, 9 s, DATA only), built once from the 25 pipeline-calibrated MSs by `build_input.py`.
- **One settings file:** `config/m31_xband.toml`. Every science decision is in it, each with its reason and origin.
- **One command:** `run.py`.

## Data

The raw data are in the NRAO archive (https://data.nrao.edu), project code **25A-196**. The pipeline expects the 25 execution blocks as
calibrated by the VLA calibration pipeline: we used the archive's restore of the calibration (CASA 6.6.1, pipeline 2024.1.1.22), one
`pipeline.<id>/` folder per block, each with the full `*.ms`. `meta/eb_map.json` lists the blocks (observation date, MS name, configuration);
`flags/v3_extra_flags.txt` lists the flags added on top of the pipeline flags, each with its reason. Set `pipeline_ms_root` in
`config/site.toml` to the folder holding the `pipeline.*` folders, then run `build_input.py` once.

## Requirements

- CASA 6.7.6 (monolithic, with `mpicasa`); everything runs with CASA's own python (`<casa>/bin/python3`).
- A machine with a lot of RAM and fast storage: see **Memory**. The reference run took about 60 h on a node with 1.4 TB of RAM.

## Verification

The published images come from one end-to-end run of this pipeline on the shared input (2026-12-01 to 2026-12-04, about 60 h; one stop
for a config change, recorded there). Its comparison with the earlier, step-by-step reduction is in
`docs/verification_rerun2_2026-12-04.md` (18 of 22 checks within tolerance; the four others are explained there). `verify.py` repeats such a
comparison for a new run against any reference delivery.

## Run

```
cp config/site.example.toml config/site.toml      # edit: CASA path, work folder, number of processes
<casa>/bin/python3 build_input.py                 # once, only if input/ is not there yet (~6 h)
<casa>/bin/python3 run.py                         # the whole route; resumes after a stop
<casa>/bin/python3 run.py --from F1 --to F2       # a part of it
<casa>/bin/python3 run.py --redo SB               # make an imaging stage again (F1, F2, SB, delivery only), then go on to the end
<casa>/bin/python3 -m unittest discover -s tests  # the quick tests (no imaging)
```

Needs CASA 6.7.6 (with `mpicasa`); see **Memory** below before the first run. `run.py` prints `release run finished` or `STOP ...`. A finished step is never repeated, so a restart continues at the first unfinished step.

## Memory

**Check your machine's RAM and the work folder before you start.** The work folder (`site.toml: work`) holds the visibilities and all images of the run.

- **Peak need:** about 300 GB in the work folder (measured in the reference rerun of 2026-12-04; reached in stage `SB`), plus the memory of the running CASA jobs (up to ~100 processes).
- **RAM disk (`/dev/shm/...`):** fastest (about 26 % faster than disk in our test), but everything in it counts as used RAM. Plan for at least 512 GB of RAM in total, and remember that other users' jobs and older files in `/dev/shm` share it. The reference run was made on a node with 1.4 TB.
- **Smaller machine:** put `work` on a fast disk. Nothing else changes.
- **Guards:** before every stage and every large copy, `run.py` checks the free space of the work folder (`min_free_gb`, default 150) and the RAM the machine has available (`min_free_ram_gb`, default 64). If either is too low it stops with a message. Free space, then start `run.py` again: it resumes.
- **Automatic freeing:** scratch data are removed as soon as their result has been checked, and each removal is logged as `freed ... GB`:
  - the prediction images of each self-cal round (about 270 GB over the run), after the model check of that round;
  - the peels' work data (about 50 GB), at the end of stage `S5`, when every accepted peel is written back.
- **Never removed automatically:** the self-calibrated visibilities and the images. After `delivery`, the work folder can be deleted by hand; `products/`, `delivery/` and `qa/` are outside it.
- **Watch it:** every step line in `logs/run.log` (or the folder set by `logs` in `site.toml`) shows `work free`; `df -h <work>` and `free -g` show the current state.

## Stages

| Stage | What it does |
|---|---|
| `input` | checks the input against `input/MANIFEST.json`, copies it into the work folder |
| `flags` | the flags of `[flags]` (one stripe in pointing 60, scans of pointing 30) |
| `I0` | 8 regions; a first image of each (auto-mask); the source list; wide-field responses; the first clean mask |
| `S0` | subtracts bright sources outside each pointing's imaged area; peels S50 (outside the mosaic) |
| `S1`, `S2` | phase self-cal per scan (R1) and per 30 s (R2), per region; S20 and S17 enter the model with their fitted response |
| `S3` | amplitude + phase self-cal (R5) on the pointings of the chain sources S20, S17, S5, S4, each with a gate |
| `S4` | full-gain replacement of the chain sources (M3.4) |
| `S5` | mask additions; the peels of `[peels]`, each kept only if its check accepts it |
| `F1` | the joint image of all 67 pointings (2 passes), its QA, the stripe check at the chain sources |
| `F2` | extended clean on F1's residual visibilities |
| `SB` | four sub-band images (a compact clean in F1's mask, then an extended clean in F2's extended mask; common beam) and the spectral index |
| `delivery` | the delivery folder |

## Layout

| Path | Content |
|---|---|
| `config/m31_xband.toml` | the science decisions |
| `config/site.toml` | this machine (not shared; `site.example.toml` is the template) |
| `run.py`, `build_input.py`, `verify.py` | the driver, the input builder, the comparison with a reference delivery |
| `docs/` | the verification record of the published run |
| `pipeline/` | the route's code; `cfg.py` sets its constants from the config, `runner.py` starts the jobs |
| `meta/`, `flags/` | metadata of the 25 execution blocks and the extra flags (inputs of `build_input.py`) |
| `input/` | the shared input, its manifest and metadata (not in git) |
| `qa/` | records of every step (`qa/M4/`, `qa/F2full/`) and the step markers (`qa/run/`) |
| `logs/` | one log per step, `logs/run.log` with one line per step, CASA's own `casa-<time>.log` files (every job runs inside `logs/<stage>/`). Another folder: `logs = "..."` in `site.toml` |
| `products/`, `delivery/` | the images |

## What is set where

A value in the config with the comment `in code` is fixed in the code at the place named; the config states it for the reader. All other values are read from the config by `pipeline/cfg.py`.

## Tests

`<casa>/bin/python3 -m unittest discover -s tests` runs the quick tests (no imaging); create `config/site.toml` first (see **Run**). `tests/test_cfg.py` compares the config with the
research code of the original reduction and is skipped when that code is not next to this folder.

## Citation and licence

Please cite the data-reduction paper of the M31 X-band mosaic (Xu et al. in prep.) when you use this pipeline or its images.
The code is released under the MIT licence (`LICENSE`).
