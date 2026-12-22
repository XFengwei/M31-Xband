"""Validated configuration for the M31 continuum-catalogue pipeline."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return result


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if not math.isfinite(numeric) or not numeric.is_integer() or numeric <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(numeric)


def _integer_pair(value: Any, name: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must contain exactly two integers")
    size = _positive_int(value[0], f"{name}[0]")
    step = _positive_int(value[1], f"{name}[1]")
    if step >= size:
        raise ValueError(f"{name}[1] must be smaller than {name}[0]")
    return size, step


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false")
    return value


def _resolved_path(value: Any, project_root: Path, name: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty path string")
    path = Path(value).expanduser()
    return (project_root / path).resolve() if not path.is_absolute() else path.resolve()


def numeric_tag(value: float) -> str:
    """Return a filesystem-safe compact representation of a number."""
    return f"{value:.10g}".replace("-", "m").replace(".", "p")


DECISION_POLICIES = ("reviewed_only", "carry_over")


def _fill_version(value: Any, version: str) -> Any:
    """Replace ``{version}`` in every string of a JSON value (paths, file names)."""
    if isinstance(value, str):
        return value.replace("{version}", version)
    if isinstance(value, list):
        return [_fill_version(v, version) for v in value]
    if isinstance(value, Mapping):
        return {k: _fill_version(v, version) for k, v in value.items()}
    return value


def _relative_filename(values: Mapping[str, Any], key: str, name: str) -> str:
    filename = str(values.get(key, "")).strip()
    if not filename:
        raise ValueError(f"{name}.{key} cannot be empty")
    if Path(filename).is_absolute():
        raise ValueError(f"{name}.{key} must be relative to pipeline.data_dir")
    return filename


@dataclass(frozen=True)
class SubbandConfig:
    """One spectral-window image set (flat-noise, PB-corrected, primary beam)."""

    label: str
    image: str
    pbcor: str
    primary_beam: str
    nominal_frequency_ghz: float

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any], index: int) -> "SubbandConfig":
        name = f"inputs.subbands[{index}]"
        label = str(values.get("label", "")).strip()
        if not label:
            raise ValueError(f"{name}.label cannot be empty")
        return cls(
            label=label,
            image=_relative_filename(values, "image", name),
            pbcor=_relative_filename(values, "pbcor", name),
            primary_beam=_relative_filename(values, "primary_beam", name),
            nominal_frequency_ghz=_positive_float(
                values.get("nominal_frequency_ghz"), f"{name}.nominal_frequency_ghz"
            ),
        )


@dataclass(frozen=True)
class SourceDetectionConfig:
    """Supported PyBDSF controls used by the full-band detection stage."""

    thresh_pix: float
    thresh_isl: float
    rms_box: tuple[int, int]
    rms_box_bright: tuple[int, int]
    adaptive_rms_box: bool
    group_by_isl: bool
    atrous_do: bool

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "SourceDetectionConfig":
        thresh_pix = _positive_float(
            values.get("thresh_pix"), "source_detection.thresh_pix"
        )
        thresh_isl = _positive_float(
            values.get("thresh_isl"), "source_detection.thresh_isl"
        )
        if thresh_pix < thresh_isl:
            raise ValueError(
                "source_detection.thresh_pix must be greater than or equal to "
                "source_detection.thresh_isl"
            )
        return cls(
            thresh_pix=thresh_pix,
            thresh_isl=thresh_isl,
            rms_box=_integer_pair(values.get("rms_box"), "source_detection.rms_box"),
            rms_box_bright=_integer_pair(
                values.get("rms_box_bright"),
                "source_detection.rms_box_bright",
            ),
            adaptive_rms_box=_boolean(
                values.get("adaptive_rms_box"),
                "source_detection.adaptive_rms_box",
            ),
            group_by_isl=_boolean(
                values.get("group_by_isl"),
                "source_detection.group_by_isl",
            ),
            atrous_do=_boolean(
                values.get("atrous_do"),
                "source_detection.atrous_do",
            ),
        )


def _reviewed_for(values: Mapping[str, Any], name: str) -> tuple[str, ...]:
    """Image versions on which a per-source decision was made or re-checked.

    A decision is applied only to these versions: when a new imaging
    delivery is processed, every decision must be looked at again (see the
    ``decisions`` stage) before its version is added here.
    """
    versions = values.get("reviewed_for")
    if not isinstance(versions, list) or not versions or not all(isinstance(v, str) for v in versions):
        raise ValueError(f"{name}.reviewed_for must be a non-empty list of image versions")
    return tuple(versions)


@dataclass(frozen=True)
class VisualAddition:
    """A PyBDSF detection below the S/N cut kept after visual inspection.

    The source is found again by position (within ``match_radius_arcsec``),
    so the entry survives a renumbering of PyBDSF ids; the id is checked and
    reported.  How the source is fitted is set in Stage 02 (source_overrides).
    """

    pybdsf_source_id: int
    ra_deg: float
    dec_deg: float
    note: str = ""
    reviewed_for: tuple[str, ...] = ()  # image versions on which the decision was checked by eye

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any], name: str) -> "VisualAddition":
        try:
            ra, dec = float(values["ra_deg"]), float(values["dec_deg"])
            source_id = int(values["pybdsf_source_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{name} needs pybdsf_source_id, ra_deg and dec_deg") from exc
        return cls(
            pybdsf_source_id=source_id,
            ra_deg=ra,
            dec_deg=dec,
            note=str(values.get("note", "")),
            reviewed_for=_reviewed_for(values, name),
        )


@dataclass(frozen=True)
class CatalogSelectionConfig:
    """Selection applied to the PyBDSF source catalogue: the peak S/N cut,
    plus detections below it that were accepted after visual inspection,
    minus sources truncated by the mosaic edge.

    ``edge_fraction`` is the fraction of a circle of radius
    max(PyBDSF FWHM, edge_radius_beams x beam major) around the source that
    lies outside the image footprint; sources above ``max_edge_fraction``
    are not catalogued.
    """

    peak_snr_min: float
    visual_additions: tuple[VisualAddition, ...] = ()
    visual_rejections: tuple[VisualAddition, ...] = ()  # for the record; not used in the selection
    match_radius_arcsec: float = 1.0
    max_edge_fraction: float = 1.0
    edge_radius_beams: float = 2.0

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "CatalogSelectionConfig":
        additions = values.get("visual_additions", [])
        if not isinstance(additions, list):
            raise ValueError("catalog_selection.visual_additions must be a list")
        return cls(
            peak_snr_min=_positive_float(
                values.get("peak_snr_min"), "catalog_selection.peak_snr_min"
            ),
            visual_additions=tuple(
                VisualAddition.from_mapping(_require_mapping(item, f"catalog_selection.visual_additions[{k}]"),
                                            f"catalog_selection.visual_additions[{k}]")
                for k, item in enumerate(additions)
            ),
            visual_rejections=tuple(
                VisualAddition.from_mapping(_require_mapping(item, f"catalog_selection.visual_rejections[{k}]"),
                                            f"catalog_selection.visual_rejections[{k}]")
                for k, item in enumerate(values.get("visual_rejections", []))
            ),
            match_radius_arcsec=_positive_float(
                values.get("match_radius_arcsec", 1.0), "catalog_selection.match_radius_arcsec"
            ),
            max_edge_fraction=_positive_float(
                values.get("max_edge_fraction", 1.0), "catalog_selection.max_edge_fraction"
            ),
            edge_radius_beams=_positive_float(
                values.get("edge_radius_beams", 2.0), "catalog_selection.edge_radius_beams"
            ),
        )


@dataclass(frozen=True)
class CandidateConfig:
    """Thresholds for 11.5 GHz upturn/excess flags and AME screening (Stage 02)."""

    upturn_inspection_sigma: float
    upturn_level_1_sigma: float
    upturn_level_2_sigma: float
    excess_level_1_sigma: float
    excess_level_2_sigma: float
    ame_min_excess_sigma: float
    ame_min_excess_ratio: float

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "CandidateConfig":
        result = cls(
            upturn_inspection_sigma=_positive_float(
                values.get("upturn_inspection_sigma"),
                "candidates.upturn_inspection_sigma",
            ),
            upturn_level_1_sigma=_positive_float(
                values.get("upturn_level_1_sigma"),
                "candidates.upturn_level_1_sigma",
            ),
            upturn_level_2_sigma=_positive_float(
                values.get("upturn_level_2_sigma"),
                "candidates.upturn_level_2_sigma",
            ),
            excess_level_1_sigma=_positive_float(
                values.get("excess_level_1_sigma"),
                "candidates.excess_level_1_sigma",
            ),
            excess_level_2_sigma=_positive_float(
                values.get("excess_level_2_sigma"),
                "candidates.excess_level_2_sigma",
            ),
            ame_min_excess_sigma=_positive_float(
                values.get("ame_min_excess_sigma"),
                "candidates.ame_min_excess_sigma",
            ),
            ame_min_excess_ratio=_positive_float(
                values.get("ame_min_excess_ratio"),
                "candidates.ame_min_excess_ratio",
            ),
        )
        if result.upturn_level_2_sigma < result.upturn_level_1_sigma:
            raise ValueError("upturn_level_2_sigma must be >= upturn_level_1_sigma")
        if result.excess_level_2_sigma < result.excess_level_1_sigma:
            raise ValueError("excess_level_2_sigma must be >= excess_level_1_sigma")
        return result


@dataclass(frozen=True)
class PipelineConfig:
    """Validated Stage 01 configuration: input images, detection and selection.

    Stage 02 (photometry) and Stage 03 (completeness) read this file through
    their own ``base_config`` entry, so the input images are defined once.
    """

    pipeline_name: str
    image_version: str
    data_dir: Path
    results_dir: Path
    write_diagnostic_fits: bool
    full_detection_filename: str
    full_measurement_filename: str
    full_primary_beam_filename: str
    full_model_filename: str | None
    subbands: tuple[SubbandConfig, ...]
    source_detection: SourceDetectionConfig
    catalog_selection: CatalogSelectionConfig
    source_path: Path
    project_root: Path
    # How per-source decisions made by eye on earlier image versions are used
    # (see decision_state).
    decision_policy: str = "reviewed_only"

    def decision_state(self, reviewed_for: tuple[str, ...]) -> str:
        """``reviewed`` when the decision was checked on these images;
        ``carried over`` when it was checked on another version and the policy
        is ``carry_over`` (it is applied where a source matches its position,
        and listed for review by the ``decisions`` stage); otherwise
        ``not applied``."""
        if self.image_version in reviewed_for:
            return "reviewed"
        return "carried over" if self.decision_policy == "carry_over" else "not applied"

    def portable_path(self, path: Path) -> str:
        """Return a path relative to the project root when it lies inside it.

        Provenance records use this form so that moving the project to
        another machine or directory does not invalidate them.
        """
        try:
            return Path(path).resolve().relative_to(self.project_root).as_posix()
        except ValueError:
            return str(path)

    @property
    def selection_tag(self) -> str:
        """Filename tag encoding the configured full-band S/N threshold."""
        return f"snr{numeric_tag(self.catalog_selection.peak_snr_min)}"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of the effective configuration."""
        return {
            "pipeline": {
                "name": self.pipeline_name,
                "image_version": self.image_version,
                "decision_policy": self.decision_policy,
                "data_dir": self.portable_path(self.data_dir),
                "results_dir": self.portable_path(self.results_dir),
                "write_diagnostic_fits": self.write_diagnostic_fits,
            },
            "inputs": {
                "full_band": {
                    "detection": self.full_detection_filename,
                    "measurement": self.full_measurement_filename,
                    "primary_beam": self.full_primary_beam_filename,
                    "model": self.full_model_filename,
                },
                "subbands": [asdict(subband) for subband in self.subbands],
            },
            "source_detection": asdict(self.source_detection),
            "catalog_selection": asdict(self.catalog_selection),
            "configuration_file": self.portable_path(self.source_path),
        }

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[str, Any],
        *,
        project_root: Path,
        source_path: Path,
    ) -> "PipelineConfig":
        pipeline = _require_mapping(values.get("pipeline"), "pipeline")
        image_version = str(pipeline.get("image_version", "")).strip()
        # Paths and file names may contain {version}: a new delivery then only
        # needs pipeline.image_version changed.
        pipeline = _fill_version(pipeline, image_version)
        inputs = _require_mapping(_fill_version(values.get("inputs"), image_version), "inputs")
        full_band = _require_mapping(inputs.get("full_band"), "inputs.full_band")
        raw_subbands = inputs.get("subbands")
        if not isinstance(raw_subbands, list) or len(raw_subbands) != 4:
            raise ValueError("inputs.subbands must contain exactly four ordered entries")
        subbands = tuple(
            SubbandConfig.from_mapping(
                _require_mapping(item, f"inputs.subbands[{index}]"), index
            )
            for index, item in enumerate(raw_subbands)
        )
        labels = [subband.label for subband in subbands]
        if labels != ["spw1", "spw2", "spw3", "spw4"]:
            raise ValueError(
                "inputs.subbands must be labelled spw1, spw2, spw3, spw4 in order; "
                "filenames and frequencies remain configurable"
            )
        frequencies = [subband.nominal_frequency_ghz for subband in subbands]
        if any(right <= left for left, right in zip(frequencies, frequencies[1:])):
            raise ValueError(
                "inputs.subbands nominal frequencies must be strictly increasing"
            )

        pipeline_name = str(pipeline.get("name", "")).strip()
        if not pipeline_name or not image_version:
            raise ValueError("pipeline.name and pipeline.image_version cannot be empty")
        decision_policy = str(pipeline.get("decision_policy", "reviewed_only"))
        if decision_policy not in DECISION_POLICIES:
            raise ValueError(f"pipeline.decision_policy must be one of {DECISION_POLICIES}")
        model = str(full_band.get("model", "") or "").strip() or None

        return cls(
            pipeline_name=pipeline_name,
            image_version=image_version,
            data_dir=_resolved_path(
                pipeline.get("data_dir"), project_root, "pipeline.data_dir"
            ),
            results_dir=_resolved_path(
                pipeline.get("results_dir"), project_root, "pipeline.results_dir"
            ),
            write_diagnostic_fits=_boolean(
                pipeline.get("write_diagnostic_fits", True),
                "pipeline.write_diagnostic_fits",
            ),
            full_detection_filename=_relative_filename(full_band, "detection", "inputs.full_band"),
            full_measurement_filename=_relative_filename(full_band, "measurement", "inputs.full_band"),
            full_primary_beam_filename=_relative_filename(full_band, "primary_beam", "inputs.full_band"),
            full_model_filename=model,
            subbands=subbands,
            source_detection=SourceDetectionConfig.from_mapping(
                _require_mapping(values.get("source_detection"), "source_detection")
            ),
            catalog_selection=CatalogSelectionConfig.from_mapping(
                _require_mapping(values.get("catalog_selection"), "catalog_selection")
            ),
            source_path=source_path.resolve(),
            project_root=project_root.resolve(),
            decision_policy=decision_policy,
        )


def _set_override(values: dict[str, Any], dotted_name: str, value: Any) -> None:
    if value is None:
        return
    section_name, field_name = dotted_name.split(".", maxsplit=1)
    section = values.setdefault(section_name, {})
    if not isinstance(section, dict):
        raise ValueError(f"Cannot override non-object JSON section: {section_name}")
    section[field_name] = value


def load_pipeline_config(
    path: Path,
    *,
    project_root: Path,
    overrides: Mapping[str, Any] | None = None,
) -> PipelineConfig:
    """Load JSON, apply optional dotted-name overrides, and validate values."""
    source_path = path.resolve()
    try:
        raw_values = json.loads(source_path.read_text())
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Configuration file not found: {source_path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {source_path}: {exc}") from exc
    values = deepcopy(_require_mapping(raw_values, "configuration"))
    if not isinstance(values, dict):
        values = dict(values)
    local_delivery = source_path.with_name("delivery.local")
    if local_delivery.is_file():
        _set_override(values, "pipeline.data_dir", local_delivery.read_text().strip())
    for dotted_name, value in (overrides or {}).items():
        _set_override(values, dotted_name, value)
    return PipelineConfig.from_mapping(
        values,
        project_root=project_root,
        source_path=source_path,
    )
