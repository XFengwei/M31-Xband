"""Check the per-source decisions against the current imaging and products.

The catalogue contains a few decisions made by eye: PyBDSF detections below
the S/N cut that were kept (Stage 01 ``visual_additions``), detections that
were rejected (``visual_rejections``, for the record), and fitting choices
for individual sources (Stage 02 ``source_overrides``).  Each decision lists
the image versions on which it was checked (``reviewed_for``).  With
``pipeline.decision_policy`` carry_over (the setting since 2026-11-05) a
decision made on another version is still applied to the current images
where a source matches its position ("carried over"); with reviewed_only it
waits for review ("not applied").

When a new imaging delivery is processed, this report shows, for every
decision, what it now corresponds to: the nearest PyBDSF detection or
catalogue source, its separation and S/N, and whether the decision was
applied.  After looking at the gallery and QA pages, add the new image
version to ``reviewed_for`` of the decisions that still hold, edit or delete
the others, and rerun the stages.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table

from .common import StagePaths, as_float_array, write_json
from . import stage_01_detection as stage01


def _nearest(target: SkyCoord, table: Table | None) -> tuple[int | None, float]:
    if table is None or len(table) == 0:
        return None, float("nan")
    separation = target.separation(SkyCoord(table["RA"], table["DEC"], unit="deg")).arcsec
    k = int(np.argmin(separation))
    return k, float(separation[k])


def check_decisions(base, photometry) -> dict[str, Any]:
    """Report every per-source decision against the current Stage 01 products."""
    version = base.image_version
    layout = StagePaths.from_root(base.results_dir, create=False)
    paths = stage01.catalog_paths(layout, base)
    srl = Table.read(paths["srl_fits"]) if paths["srl_fits"].exists() else None
    catalogue = Table.read(paths["catalogue_fits"]) if paths["catalogue_fits"].exists() else None
    snr = as_float_array(srl["Peak_flux"]) / as_float_array(srl["E_Peak_flux"]) if srl is not None else None
    cut = base.catalog_selection.peak_snr_min
    radius = base.catalog_selection.match_radius_arcsec
    rows: list[dict[str, Any]] = []

    def pybdsf_row(kind, entry):
        target = SkyCoord(entry.ra_deg, entry.dec_deg, unit="deg")
        k, sep = _nearest(target, srl)
        reviewed = tuple(entry.reviewed_for)
        state = base.decision_state(reviewed)
        matched = k is not None and sep <= radius
        row = {
            "kind": kind,
            "label": f"PyBDSF {entry.pybdsf_source_id} (when decided)",
            "reviewed_for": list(reviewed),
            "state": state if kind == "visual addition" else "for the record",
            "applied": kind == "visual addition" and state != "not applied" and matched,
            "nearest_pybdsf_id": int(srl["Source_id"][k]) if k is not None else None,
            "separation_arcsec": sep,
            "snr_now": float(snr[k]) if k is not None else float("nan"),
        }
        if k is None or sep > radius:
            status = "no PyBDSF detection within the match radius"
        elif row["snr_now"] > cut:
            status = f"now above the S/N cut ({row['snr_now']:.1f})"
        else:
            status = f"below the S/N cut ({row['snr_now']:.1f})"
        if kind == "visual addition" and state == "not applied":
            status += f"; not applied: review for {version}"
        elif kind == "visual addition" and state == "carried over":
            status += ("; applied, carried over: review for " if matched else "; not applied (no match): review for ") + version
        if kind == "visual rejection" and row["snr_now"] > cut and sep <= radius:
            status += "; it is catalogued by the S/N cut, check it"
        row["status"] = status
        rows.append(row)

    for addition in base.catalog_selection.visual_additions:
        pybdsf_row("visual addition", addition)
    for rejection in base.catalog_selection.visual_rejections:
        pybdsf_row("visual rejection", rejection)

    if photometry is not None:
        for override in photometry.overrides:
            target = SkyCoord(override.ra_deg, override.dec_deg, unit="deg")
            k, sep = _nearest(target, catalogue)
            state = base.decision_state(override.reviewed_for)
            what = []
            if override.single_component:
                what.append("single component")
            if override.components:
                what.append(f"{len(override.components)} given components")
            if override.source_class == "extended":
                what.append("extended")
            matched = k is not None and sep <= photometry.override_match_radius_arcsec
            applied = state != "not applied" and matched
            status = "matches " + str(catalogue["Name"][k]) if matched else "no catalogue source within the match radius"
            if state == "not applied":
                status += f"; not applied: review for {version}"
            elif state == "carried over":
                status += ("; applied, carried over: review for " if matched else "; not applied (no match): review for ") + version
            rows.append({
                "kind": "Stage 02 override",
                "label": override.name or f"{override.ra_deg:.5f} {override.dec_deg:.5f}",
                "reviewed_for": list(override.reviewed_for),
                "state": state,
                "applied": applied,
                "choice": ", ".join(what),
                "nearest_catalogue_source": str(catalogue["Name"][k]) if k is not None else None,
                "separation_arcsec": sep,
                "status": status,
            })
    to_review = sum(1 for r in rows if r["state"] in ("carried over", "not applied"))
    return {"image_version": version, "decision_policy": base.decision_policy, "to_review": to_review, "decisions": rows}


def write_report(report: dict[str, Any], results_root: Path) -> Path:
    results_root.mkdir(parents=True, exist_ok=True)
    write_json(results_root / "decisions_check.json", report)
    lines = [
        f"# Per-source decisions checked against imaging {report['image_version']}",
        "",
        f"Policy `{report.get('decision_policy', 'reviewed_only')}`. State: *reviewed* = the decision lists this image version in "
        "`reviewed_for`; *carried over* = made on another version and applied where a source matches its position; "
        "*not applied* = waits for review. Decisions to review for these images: "
        f"{report.get('to_review', 0)}. Look at the Stage 01 gallery panel and the Stage 02 QA page of each, then add "
        f"{report['image_version']} to `reviewed_for` (or edit / delete the decision) in config/.",
        "",
        "| Kind | Decision | State | Applied | Separation (\") | Status |",
        "|---|---|---|---|---:|---|",
    ]
    for row in report["decisions"]:
        label = row["label"] + (f" ({row['choice']})" if row.get("choice") else "")
        lines.append(f"| {row['kind']} | {label} | {row['state']} | {'yes' if row['applied'] else 'no'} | "
                     f"{row['separation_arcsec']:.2f} | {row['status']} |")
    path = results_root / "decisions_check.md"
    path.write_text("\n".join(lines) + "\n")
    return path
