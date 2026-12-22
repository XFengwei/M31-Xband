#!/usr/bin/env python3
"""Command-line entry point for the M31 X-band continuum catalogue pipeline.

    python scripts/run_m31_pipeline.py --stage validate      # check input images
    python scripts/run_m31_pipeline.py --stage detection     # Stage 01
    python scripts/run_m31_pipeline.py --stage gallery       # Stage 01 per-source panels
    python scripts/run_m31_pipeline.py --stage decisions     # per-source decisions vs current images
    python scripts/run_m31_pipeline.py --stage photometry    # Stage 02
    python scripts/run_m31_pipeline.py --stage completeness  # Stage 03
    python scripts/run_m31_pipeline.py --stage catalogue     # Stage 04
    python scripts/run_m31_pipeline.py --stage status        # what is current
    python scripts/run_m31_pipeline.py --stage all           # everything above, in order

``--stage all`` is the one command for a new imaging delivery: set
``pipeline.image_version`` in config/stage_01_detection.json and run it.  It
validates the images, runs Stages 01-04 (each skipped when already current),
makes the gallery, and ends with the decisions report, which lists the
decisions made by eye that were carried over to the new images for review.

Each stage reads its own JSON file in config/; Stages 02 and 03 point to the
Stage 01 file through ``base_config``, so the input images are defined once.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILES = {
    "detection": "stage_01_detection.json",
    "photometry": "stage_02_photometry.json",
    "completeness": "stage_03_completeness.json",
    "catalogue": "stage_04_catalogue.json",
}
STAGES = ("validate", "detection", "gallery", "decisions", "photometry", "completeness", "catalogue", "status", "all")
ALL_STAGES = ("validate", "detection", "gallery", "photometry", "completeness", "catalogue", "decisions")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument(
        "--config",
        type=Path,
        help="Stage JSON file (default: the stage's file in config/)",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=PROJECT_ROOT / "config",
        help="Directory with the four stage JSON files (default: config/); the links between them are read from the files",
    )
    parser.add_argument("--results-dir", type=Path, help="Override the stage's results directory")
    parser.add_argument("--force", action="store_true", help="Recompute even if products are current")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.stage == "all":
        if args.config or args.results_dir:
            raise ValueError("--stage all takes --config-dir, not --config or --results-dir")
        # A new delivery invalidates the Stage 03 realizations; discard them
        # instead of stopping (results/ is overwritten by design).
        args.discard_stale = True
        for stage in ALL_STAGES:
            print(f"\n=== {stage} ===", flush=True)
            code = run_stage(stage, args)
            if code:
                print(f"Stopped: stage {stage} returned {code}", file=sys.stderr)
                return code
        return 0
    return run_stage(args.stage, args)


def run_stage(stage: str, args: argparse.Namespace) -> int:
    configs = {name: (args.config_dir / filename).resolve() for name, filename in CONFIG_FILES.items()}
    cache_root = Path(tempfile.gettempdir()) / "m31_pipeline_cache"
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root))

    from m31_pipeline.config import load_pipeline_config
    from m31_pipeline import stage_01_detection as stage01

    if stage in ("validate", "detection", "gallery"):
        config = load_pipeline_config(args.config or configs["detection"], project_root=PROJECT_ROOT)
        if args.results_dir:
            from dataclasses import replace

            config = replace(config, results_dir=args.results_dir.resolve())
        if stage == "validate":
            stage01.run_validate(config)
            return 0
        if stage == "gallery":
            from m31_pipeline.stage_01_gallery import run_gallery

            return run_gallery(config)
        return stage01.run_detection(config, force=args.force)

    from m31_pipeline.stage_02_photometry import load_photometry_config, run_photometry
    from m31_pipeline.stage_03_completeness import load_completeness_config, run_completeness

    if stage == "photometry":
        config = load_photometry_config(
            args.config or configs["photometry"], project_root=PROJECT_ROOT, results_dir=args.results_dir
        )
        return run_photometry(config, project_root=PROJECT_ROOT, force=args.force)
    if stage == "completeness":
        config = load_completeness_config(
            args.config or configs["completeness"], project_root=PROJECT_ROOT, results_dir=args.results_dir
        )
        return run_completeness(
            config,
            project_root=PROJECT_ROOT,
            force=args.force,
            discard_stale=getattr(args, "discard_stale", False),
        )
    if stage == "catalogue":
        from m31_pipeline.stage_04_catalogue import load_catalogue_config, run_catalogue

        config = load_catalogue_config(
            args.config or configs["catalogue"], project_root=PROJECT_ROOT, results_dir=args.results_dir
        )
        return run_catalogue(config, project_root=PROJECT_ROOT, force=args.force)

    if stage == "decisions":
        from m31_pipeline.decisions import check_decisions, write_report

        base = load_pipeline_config(configs["detection"], project_root=PROJECT_ROOT)
        photometry = load_photometry_config(configs["photometry"], project_root=PROJECT_ROOT)
        path = write_report(check_decisions(base, photometry), base.results_dir.parent)
        print(path.read_text())
        return 0

    # status
    from m31_pipeline import stage_02_photometry as stage02
    from m31_pipeline import stage_03_completeness as stage03
    from m31_pipeline import stage_04_catalogue as stage04

    base = load_pipeline_config(configs["detection"], project_root=PROJECT_ROOT)
    photometry = load_photometry_config(configs["photometry"], project_root=PROJECT_ROOT)
    completeness = load_completeness_config(configs["completeness"], project_root=PROJECT_ROOT)
    catalogue = stage04.load_catalogue_config(configs["catalogue"], project_root=PROJECT_ROOT)
    print(f"Images: {base.image_version} ({base.portable_path(base.data_dir)})")
    for name, status, results in (
        ("01 detection", stage01.stage_status(base), base.results_dir),
        ("02 photometry", stage02.stage_status(photometry), photometry.results_dir),
        ("03 completeness", stage03.stage_status(completeness), completeness.results_dir),
        ("04 catalogue", stage04.stage_status(catalogue), catalogue.results_dir),
    ):
        print(f"  Stage {name:<16s} {status:<45s} {base.portable_path(results)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
