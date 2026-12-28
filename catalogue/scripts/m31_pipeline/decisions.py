"""Check the per-source decisions against the current imaging and products.

Stage 01 uses only reviewed morphology exclusions. Stage 02 has separate fit overrides.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table

from .common import StagePaths, write_json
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
    rows = []
    choice = stage01.select_sources(base, srl) if srl is not None else None
    for entry in base.catalog_selection.extended_only:
        k, sep = _nearest(SkyCoord(entry.ra_deg, entry.dec_deg, unit="deg"), srl)
        match = k is not None and sep <= base.catalog_selection.match_radius_arcsec
        reviewed = version in entry.reviewed_for
        rows.append(dict(kind="extended only", label=f"PyBDSF {entry.pybdsf_source_id}",
                         state="reviewed" if reviewed and match else "not applied",
                         reviewed_for=list(entry.reviewed_for), separation_arcsec=sep,
                         applied=bool(reviewed and match and choice["passed"][k]),
                         status=str(choice["reason"][k]) if match else "no match"))

    if photometry is not None:
        for override in photometry.overrides:
            target = SkyCoord(override.ra_deg, override.dec_deg, unit="deg")
            k, sep = _nearest(target, catalogue)
            state = base.decision_state(override.reviewed_for)
            what = []
            if override.single_component:
                what.append("single component")
            if override.combine_components:
                what.append("multiple Gaussians, one combined entry")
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
