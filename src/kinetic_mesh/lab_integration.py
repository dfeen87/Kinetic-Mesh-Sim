"""Laboratory Integration, Schema Validation, Lineage Tracking & HIL Replay (Phase 5B).

Enforces strict immutability over raw laboratory datasets, detects missing/duplicate rows,
clock drift, channel misalignment, sensor clipping, non-finite values, and provenance
contradictions without silently repairing data, and bridges into V4.1 calibration +
dual Python/C17 Hardware-In-the-Loop (HIL) replay qualification.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from kinetic_mesh.calibration import (
    AdmissibleParameterSet,
    CalibratedParameterVector,
    CalibrationDataError,
    DatasetProvenance,
    DegradationObservationRecord,
    ExperimentalDataset,
    HarvesterPulseRecord,
    HeldOutValidationReport,
    ProspectiveExperimentRecommendation,
    StoragePmicObservationRecord,
    _predict_single_degradation,
    _predict_single_harvester,
    _predict_single_storage,
    calibrate_parameters,
    rank_prospective_experiments,
    validate_on_held_out,
)
from kinetic_mesh.certified_runtime import CertificationBounds, DEFAULT_V4_WORKLOAD
from kinetic_mesh.embedded_bridge import replay_workload_differential
from kinetic_mesh.models import DEFAULT_WEARABLE_BUFFER, ElectricalBufferConfig
from kinetic_mesh.pulse import HarvestPulseEvent

LAB_BUNDLE_SCHEMA_VERSION = "v5.lab_bundle.1.0"
DataClassification = Literal["synthetic_exact", "synthetic_noisy", "literature_derived", "measured_lab"]


class LabValidationError(ValueError):
    """Raised when imported lab measurements violate integrity, alignment, or provenance rules."""


@dataclass(frozen=True)
class LabIngestionIssue:
    code: str
    table: str
    row_ref: str
    detail: str


@dataclass(frozen=True)
class LabBundleManifest:
    schema_version: str
    dataset_id: str
    data_classification: DataClassification
    is_synthetic: bool
    instrument_id: str
    calibration_date_iso: str
    calibration_certificate_id: str
    operator: str
    sampling_rate_hz: float
    clock_drift_tolerance_s: float
    equipment_limits: Dict[str, List[float]]
    raw_files: Dict[str, str]
    notes: str = ""


@dataclass(frozen=True)
class DerivedLabBundle:
    """Validated immutable raw bundle + derived lineage record ready for calibration & HIL replay."""

    manifest: LabBundleManifest
    raw_files_sha256: Dict[str, str]
    bundle_lineage_hash: str
    is_raw_immutable: bool
    row_counts: Dict[str, int]
    force_displacement: List[Dict[str, Any]]
    harvested_vi: List[Dict[str, Any]]
    rail_vi: List[Dict[str, Any]]
    environmental_exposure: List[Dict[str, Any]]
    storage_state: List[Dict[str, Any]]
    task_outcomes: List[Dict[str, Any]]
    experimental_dataset: ExperimentalDataset
    validation_issues: List[LabIngestionIssue] = field(default_factory=list)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _unique(seen: set, key: Any, table: str, *, code: str = "DUPLICATE_ROW") -> None:
    if key == "" or key in seen:
        raise LabValidationError(f"{code} in {table}: {key!r}")
    seen.add(key)


def _parse_split(raw: str, table: str, ref: str) -> str:
    split = raw.strip()
    if split not in {"calibration", "validation"}:
        raise LabValidationError(f"INVALID_SPLIT in {table} row={ref}: {split!r}")
    return split


def _check_zero_vi_energy(v: float, i: float, e: float, table: str, ref: str) -> None:
    # Voltage and current are representative of the reported interval, not spot readings.
    if (v == 0.0 or i == 0.0) and e > 0.0:
        raise LabValidationError(f"INCONSISTENT_VI_ENERGY in {table} row={ref}")


def _parse_float(raw: Any, col: str, table: str, row_ref: str) -> float:
    if raw is None or str(raw).strip() == "":
        raise LabValidationError(f"MISSING_VALUE in {table} row={row_ref} col={col}")
    try:
        v = float(raw)
    except (ValueError, TypeError, OverflowError) as exc:
        raise LabValidationError(f"NON_NUMERIC in {table} row={row_ref} col={col}: {raw!r}") from exc
    if not math.isfinite(v):
        raise LabValidationError(f"NON_FINITE in {table} row={row_ref} col={col}: {raw!r}")
    return v


def _parse_int(raw: Any, col: str, table: str, row_ref: str) -> int:
    if raw is None or str(raw).strip() == "":
        raise LabValidationError(f"MISSING_VALUE in {table} row={row_ref} col={col}")
    try:
        return int(raw)
    except ValueError as exc:
        raise LabValidationError(f"NON_INTEGER in {table} row={row_ref} col={col}: {raw!r}") from exc


def _parse_bool(raw: Any, col: str, table: str, row_ref: str) -> bool:
    s = str(raw).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    raise LabValidationError(f"INVALID_BOOL in {table} row={row_ref} col={col}: {raw!r}")


def _read_csv_strict(data: bytes, expected_cols: Sequence[str], table_name: str) -> List[Dict[str, str]]:
    try:
        reader = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
        if not reader.fieldnames:
            raise LabValidationError(f"EMPTY_CSV_HEADER in {table_name}")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise LabValidationError(f"DUPLICATE_COLUMNS in {table_name}")
        missing = [c for c in expected_cols if c not in reader.fieldnames]
        if missing:
            raise LabValidationError(f"MISSING_COLUMNS in {table_name}: {missing}")
        rows = list(reader)
    except (UnicodeDecodeError, csv.Error) as exc:
        raise LabValidationError(f"INVALID_CSV in {table_name}: {exc}") from exc
    if not rows:
        raise LabValidationError(f"EMPTY_TABLE: {table_name} has zero data rows")
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise LabValidationError(f"INVALID_ROW_WIDTH in {table_name}")
    return rows


def load_and_validate_lab_bundle(bundle_dir: str | Path) -> DerivedLabBundle:
    """Load and strictly validate a raw laboratory bundle directory without altering raw inputs."""
    bdir = Path(bundle_dir)
    man_path = bdir / "manifest.json"
    if not man_path.exists():
        raise LabValidationError(f"MISSING_MANIFEST: {man_path}")
    if man_path.is_symlink():
        raise LabValidationError("INVALID_RAW_PATH: symlinked manifest.json")
    man_bytes = man_path.read_bytes()
    try:
        man_raw = json.loads(man_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LabValidationError(f"INVALID_MANIFEST: {exc}") from exc
    if not isinstance(man_raw, dict):
        raise LabValidationError("INVALID_MANIFEST: expected a JSON object")

    if man_raw.get("schema_version") != LAB_BUNDLE_SCHEMA_VERSION:
        raise LabValidationError(
            f"UNSUPPORTED_SCHEMA_VERSION: got {man_raw.get('schema_version')!r}, expected {LAB_BUNDLE_SCHEMA_VERSION!r}"
        )

    cls = man_raw.get("data_classification")
    if cls not in ("synthetic_exact", "synthetic_noisy", "literature_derived", "measured_lab"):
        raise LabValidationError(f"INVALID_DATA_CLASSIFICATION: {cls!r}")
    is_syn = man_raw.get("is_synthetic")
    if not isinstance(is_syn, bool):
        raise LabValidationError("INVALID_PROVENANCE: is_synthetic must be a boolean")
    if is_syn and cls == "measured_lab":
        raise LabValidationError("CONTRADICTORY_PROVENANCE: synthetic fixture cannot claim 'measured_lab'")

    sr_hz = _parse_float(man_raw.get("sampling_rate_hz"), "sampling_rate_hz", "manifest", "manifest")
    drift_tol_s = _parse_float(man_raw.get("clock_drift_tolerance_s"), "clock_drift_tolerance_s", "manifest", "manifest")
    if not math.isfinite(sr_hz) or sr_hz <= 0.0 or not math.isfinite(drift_tol_s) or drift_tol_s < 0.0:
        raise LabValidationError("INVALID_SAMPLING_OR_DRIFT_CONFIG")

    raw_map = man_raw.get("raw_files")
    if not isinstance(raw_map, dict):
        raise LabValidationError("INVALID_RAW_FILES: expected a mapping")
    req_tables = (
        "force_displacement",
        "harvested_vi",
        "rail_vi",
        "environmental_exposure",
        "storage_state",
        "task_outcomes",
    )
    for t in req_tables:
        if t not in raw_map:
            raise LabValidationError(f"MANIFEST_MISSING_TABLE: {t}")
    if raw_map.keys() - set(req_tables):
        raise LabValidationError("MANIFEST_UNKNOWN_TABLE")

    manifest = LabBundleManifest(
        schema_version=man_raw["schema_version"],
        dataset_id=str(man_raw["dataset_id"]),
        data_classification=cls,
        is_synthetic=is_syn,
        instrument_id=str(man_raw["instrument_id"]),
        calibration_date_iso=str(man_raw["calibration_date_iso"]),
        calibration_certificate_id=str(man_raw.get("calibration_certificate_id", "unissued")),
        operator=str(man_raw.get("operator", "unknown")),
        sampling_rate_hz=sr_hz,
        clock_drift_tolerance_s=drift_tol_s,
        equipment_limits=dict(man_raw.get("equipment_limits", {})),
        raw_files=raw_map,
        notes=str(man_raw.get("notes", "")),
    )

    raw_hashes = {"manifest.json": _sha256_bytes(man_bytes)}
    raw_bytes: Dict[str, bytes] = {}
    root = bdir.resolve()
    raw_paths: set[Path] = {man_path.resolve()}
    for t, rel in raw_map.items():
        if not isinstance(rel, str) or not rel or "\\" in rel or ":" in rel or "\0" in rel:
            raise LabValidationError(f"INVALID_RAW_PATH: {t}")
        path = Path(rel)
        if path.is_absolute() or ".." in path.parts or path.suffix.lower() != ".csv":
            raise LabValidationError(f"INVALID_RAW_PATH: {t}")
        try:
            fp = (root / path).resolve()
        except (OSError, RuntimeError) as exc:
            raise LabValidationError(f"INVALID_RAW_PATH: {t}") from exc
        if not fp.is_relative_to(root) or fp in raw_paths:
            raise LabValidationError(f"INVALID_RAW_PATH: {t} escapes or aliases another table")
        raw_paths.add(fp)
        if not fp.is_file():
            raise LabValidationError(f"MISSING_RAW_FILE: {t}")
        raw_bytes[t] = fp.read_bytes()
        raw_hashes[t] = _sha256_bytes(raw_bytes[t])

    # Parse 1: force_displacement
    fd_raw = _read_csv_strict(
        raw_bytes["force_displacement"],
        ("record_id", "split", "timestamp_s", "duration_s", "zone_id", "force_n", "displacement_m", "uncertainty_n", "uncertainty_m", "clipping_flag"),
        "force_displacement",
    )
    fd_seen_ids = set()
    fd_rows: List[Dict[str, Any]] = []
    lims = manifest.equipment_limits
    for idx, r in enumerate(fd_raw):
        rid = r["record_id"].strip()
        if not rid or rid in fd_seen_ids:
            raise LabValidationError(f"DUPLICATE_OR_EMPTY_ID in force_displacement: {rid!r}")
        fd_seen_ids.add(rid)
        ts = _parse_float(r["timestamp_s"], "timestamp_s", "force_displacement", rid)
        dur = _parse_float(r["duration_s"], "duration_s", "force_displacement", rid)
        f_n = _parse_float(r["force_n"], "force_n", "force_displacement", rid)
        d_m = _parse_float(r["displacement_m"], "displacement_m", "force_displacement", rid)
        un = _parse_float(r["uncertainty_n"], "uncertainty_n", "force_displacement", rid)
        um = _parse_float(r["uncertainty_m"], "uncertainty_m", "force_displacement", rid)
        clip = _parse_bool(r["clipping_flag"], "clipping_flag", "force_displacement", rid)
        if clip:
            raise LabValidationError(f"SENSOR_CLIPPING in force_displacement row={rid}")
        if dur <= 0.0 or f_n < 0.0 or d_m < 0.0 or un <= 0.0 or um <= 0.0 or ts < 0.0:
            raise LabValidationError(f"INVALID_PHYSICAL_VALUE in force_displacement row={rid}")
        if "force_n" in lims and f_n > float(lims["force_n"][1]):
            raise LabValidationError(f"EQUIPMENT_LIMIT_EXCEEDED force_n={f_n} in row={rid}")
        fd_rows.append(
            {
                "record_id": rid,
                "split": _parse_split(r["split"], "force_displacement", rid),
                "timestamp_s": ts,
                "duration_s": dur,
                "zone_id": r["zone_id"].strip(),
                "force_n": f_n,
                "displacement_m": d_m,
                "uncertainty_n": un,
                "uncertainty_m": um,
            }
        )

    # Parse 2: harvested_vi
    h_raw = _read_csv_strict(
        raw_bytes["harvested_vi"],
        ("record_id", "split", "timestamp_s", "dt_s", "channel", "v_open_v", "v_load_v", "i_load_ma", "energy_j", "uncertainty_j", "clipping_flag"),
        "harvested_vi",
    )
    h_seen_keys = set()
    h_seen_ids = set()
    h_rows: List[Dict[str, Any]] = []
    for r in h_raw:
        rid = r["record_id"].strip()
        ts = _parse_float(r["timestamp_s"], "timestamp_s", "harvested_vi", rid)
        dt = _parse_float(r["dt_s"], "dt_s", "harvested_vi", rid)
        ch = r["channel"].strip()
        if ch not in {"teng_mesh", "piezo_shoe"}:
            raise LabValidationError(f"INVALID_CHANNEL in harvested_vi row={rid}: {ch!r}")
        split = _parse_split(r["split"], "harvested_vi", rid)
        _unique(h_seen_ids, rid, "harvested_vi")
        _unique(h_seen_keys, (split, ts, ch), "harvested_vi")
        vo = _parse_float(r["v_open_v"], "v_open_v", "harvested_vi", rid)
        vl = _parse_float(r["v_load_v"], "v_load_v", "harvested_vi", rid)
        il = _parse_float(r["i_load_ma"], "i_load_ma", "harvested_vi", rid)
        ej = _parse_float(r["energy_j"], "energy_j", "harvested_vi", rid)
        uj = _parse_float(r["uncertainty_j"], "uncertainty_j", "harvested_vi", rid)
        clip = _parse_bool(r["clipping_flag"], "clipping_flag", "harvested_vi", rid)
        if clip:
            raise LabValidationError(f"SENSOR_CLIPPING in harvested_vi row={rid}")
        if dt <= 0.0 or vo < 0.0 or vl < 0.0 or il < 0.0 or ej < 0.0 or uj <= 0.0 or ts < 0.0:
            raise LabValidationError(f"INVALID_PHYSICAL_VALUE in harvested_vi row={rid}")
        _check_zero_vi_energy(vl, il, ej, "harvested_vi", rid)
        # Check clock grid drift against sampling rate
        grid_err = abs(ts * sr_hz - round(ts * sr_hz)) / sr_hz
        if grid_err > drift_tol_s + 1e-12:
            raise LabValidationError(
                f"CLOCK_DRIFT in harvested_vi row={rid}: ts={ts} deviates {grid_err:.6g}s > tol={drift_tol_s:.6g}s"
            )
        if "voltage_v" in lims and vo > float(lims["voltage_v"][1]):
            raise LabValidationError(f"EQUIPMENT_LIMIT_EXCEEDED v_open_v={vo} in row={rid}")
        h_rows.append(
            {
                "record_id": rid,
                "split": split,
                "timestamp_s": ts,
                "dt_s": dt,
                "channel": ch,
                "v_open_v": vo,
                "v_load_v": vl,
                "i_load_ma": il,
                "energy_j": ej,
                "uncertainty_j": uj,
            }
        )

    # Check split alignment between force_displacement and harvested_vi
    fd_by_split_ts = {}
    for x in fd_rows:
        key = (x["split"], x["timestamp_s"])
        if key in fd_by_split_ts:
            raise LabValidationError(f"DUPLICATE_ROW in force_displacement: {key}")
        fd_by_split_ts[key] = x
    for hr in h_rows:
        if (hr["split"], hr["timestamp_s"]) not in fd_by_split_ts:
            raise LabValidationError(
                f"ALIGNMENT_MISMATCH in harvested_vi row={hr['record_id']}: no aligned force_displacement at t={hr['timestamp_s']}"
            )

    # Parse 3: rail_vi
    rv_raw = _read_csv_strict(
        raw_bytes["rail_vi"],
        ("record_id", "split", "timestamp_s", "dt_s", "rail", "v_rail_v", "i_rail_ma", "energy_j", "uncertainty_j", "clipping_flag"),
        "rail_vi",
    )
    rv_rows: List[Dict[str, Any]] = []
    rv_ids = set()
    rv_ts = set()
    for r in rv_raw:
        rid = r["record_id"].strip()
        _unique(rv_ids, rid, "rail_vi", code="DUPLICATE_ID")
        rail = r["rail"].strip()
        if rail not in ("wearable", "board"):
            raise LabValidationError(f"INVALID_RAIL in rail_vi row={rid}: {rail!r}")
        ts = _parse_float(r["timestamp_s"], "timestamp_s", "rail_vi", rid)
        dt = _parse_float(r["dt_s"], "dt_s", "rail_vi", rid)
        vr = _parse_float(r["v_rail_v"], "v_rail_v", "rail_vi", rid)
        ir = _parse_float(r["i_rail_ma"], "i_rail_ma", "rail_vi", rid)
        ej = _parse_float(r["energy_j"], "energy_j", "rail_vi", rid)
        uj = _parse_float(r["uncertainty_j"], "uncertainty_j", "rail_vi", rid)
        clip = _parse_bool(r["clipping_flag"], "clipping_flag", "rail_vi", rid)
        if clip:
            raise LabValidationError(f"SENSOR_CLIPPING in rail_vi row={rid}")
        if ts < 0.0 or dt <= 0.0 or vr < 0.0 or ir < 0.0 or ej < 0.0 or uj <= 0.0:
            raise LabValidationError(f"INVALID_PHYSICAL_VALUE in rail_vi row={rid}")
        _check_zero_vi_energy(vr, ir, ej, "rail_vi", rid)
        _unique(rv_ts, (ts, rail), "rail_vi")
        rv_rows.append(
            {
                "record_id": rid,
                "split": _parse_split(r["split"], "rail_vi", rid),
                "timestamp_s": ts,
                "dt_s": dt,
                "rail": rail,
                "v_rail_v": vr,
                "i_rail_ma": ir,
                "energy_j": ej,
                "uncertainty_j": uj,
            }
        )

    # Parse 4: environmental_exposure
    env_raw = _read_csv_strict(
        raw_bytes["environmental_exposure"],
        ("record_id", "split", "timestamp_s", "temperature_c", "humidity_rh", "sweat_level", "wash_cycles", "flex_cycles", "impact_cycles", "sweat_hours", "observed_encap_retention", "uncertainty_retention"),
        "environmental_exposure",
    )
    env_rows: List[Dict[str, Any]] = []
    env_ids, env_keys = set(), set()
    for r in env_raw:
        rid = r["record_id"].strip()
        _unique(env_ids, rid, "environmental_exposure", code="DUPLICATE_ID")
        env_rows.append(
            {
                "record_id": rid,
                "split": _parse_split(r["split"], "environmental_exposure", rid),
                "timestamp_s": _parse_float(r["timestamp_s"], "timestamp_s", "environmental_exposure", rid),
                "temperature_c": _parse_float(r["temperature_c"], "temperature_c", "environmental_exposure", rid),
                "humidity_rh": _parse_float(r["humidity_rh"], "humidity_rh", "environmental_exposure", rid),
                "sweat_level": _parse_float(r["sweat_level"], "sweat_level", "environmental_exposure", rid),
                "wash_cycles": _parse_int(r["wash_cycles"], "wash_cycles", "environmental_exposure", rid),
                "flex_cycles": _parse_int(r["flex_cycles"], "flex_cycles", "environmental_exposure", rid),
                "impact_cycles": _parse_int(r["impact_cycles"], "impact_cycles", "environmental_exposure", rid),
                "sweat_hours": _parse_float(r["sweat_hours"], "sweat_hours", "environmental_exposure", rid),
                "observed_encap_retention": _parse_float(r["observed_encap_retention"], "observed_encap_retention", "environmental_exposure", rid),
                "uncertainty_retention": _parse_float(r["uncertainty_retention"], "uncertainty_retention", "environmental_exposure", rid),
            }
        )

    for row in env_rows:
        _unique(env_keys, (row["split"], row["timestamp_s"]), "environmental_exposure")
        if row["timestamp_s"] < 0.0:
            raise LabValidationError("INVALID_PHYSICAL_VALUE in environmental_exposure")

    # Parse 5: storage_state
    st_raw = _read_csv_strict(
        raw_bytes["storage_state"],
        ("record_id", "split", "timestamp_s", "capacitance_f", "v_oc_v", "v_term_v", "load_current_ma", "load_power_mw", "burst_duration_s", "reg_efficiency", "observed_burst_success", "uncertainty_v", "uncertainty_eff", "clipping_flag"),
        "storage_state",
    )
    st_rows: List[Dict[str, Any]] = []
    st_ids, st_keys = set(), set()
    for r in st_raw:
        rid = r["record_id"].strip()
        _unique(st_ids, rid, "storage_state", code="DUPLICATE_ID")
        clip = _parse_bool(r["clipping_flag"], "clipping_flag", "storage_state", rid)
        if clip:
            raise LabValidationError(f"SENSOR_CLIPPING in storage_state row={rid}")
        st_rows.append(
            {
                "record_id": rid,
                "split": _parse_split(r["split"], "storage_state", rid),
                "timestamp_s": _parse_float(r["timestamp_s"], "timestamp_s", "storage_state", rid),
                "capacitance_f": _parse_float(r["capacitance_f"], "capacitance_f", "storage_state", rid),
                "v_oc_v": _parse_float(r["v_oc_v"], "v_oc_v", "storage_state", rid),
                "v_term_v": _parse_float(r["v_term_v"], "v_term_v", "storage_state", rid),
                "load_current_ma": _parse_float(r["load_current_ma"], "load_current_ma", "storage_state", rid),
                "load_power_mw": _parse_float(r["load_power_mw"], "load_power_mw", "storage_state", rid),
                "burst_duration_s": _parse_float(r["burst_duration_s"], "burst_duration_s", "storage_state", rid),
                "reg_efficiency": _parse_float(r["reg_efficiency"], "reg_efficiency", "storage_state", rid),
                "observed_burst_success": _parse_bool(r["observed_burst_success"], "observed_burst_success", "storage_state", rid),
                "uncertainty_v": _parse_float(r["uncertainty_v"], "uncertainty_v", "storage_state", rid),
                "uncertainty_eff": _parse_float(r["uncertainty_eff"], "uncertainty_eff", "storage_state", rid),
            }
        )

    for row in st_rows:
        _unique(st_keys, (row["split"], row["timestamp_s"]), "storage_state")
        if row["timestamp_s"] < 0.0:
            raise LabValidationError("INVALID_PHYSICAL_VALUE in storage_state")

    # Parse 6: task_outcomes
    to_raw = _read_csv_strict(
        raw_bytes["task_outcomes"],
        ("job_id", "task_id", "category", "arrival_s", "deadline_s", "observed_decision", "observed_completed", "observed_energy_j", "observed_v_min_v"),
        "task_outcomes",
    )
    to_rows: List[Dict[str, Any]] = []
    to_ids = set()
    for r in to_raw:
        jid_s = r["job_id"].strip()
        to_rows.append(
            {
                "job_id": _parse_int(jid_s, "job_id", "task_outcomes", jid_s),
                "task_id": r["task_id"].strip(),
                "category": r["category"].strip(),
                "arrival_s": _parse_float(r["arrival_s"], "arrival_s", "task_outcomes", jid_s),
                "deadline_s": _parse_float(r["deadline_s"], "deadline_s", "task_outcomes", jid_s),
                "observed_decision": r["observed_decision"].strip(),
                "observed_completed": _parse_bool(r["observed_completed"], "observed_completed", "task_outcomes", jid_s),
                "observed_energy_j": _parse_float(r["observed_energy_j"], "observed_energy_j", "task_outcomes", jid_s),
                "observed_v_min_v": _parse_float(r["observed_v_min_v"], "observed_v_min_v", "task_outcomes", jid_s),
            }
        )

    for row in to_rows:
        jid = row["job_id"]
        _unique(to_ids, jid, "task_outcomes", code="DUPLICATE_ID")
        if (jid < 0 or not row["task_id"] or not row["category"]
                or row["arrival_s"] < 0.0 or row["deadline_s"] < row["arrival_s"]
                or row["observed_energy_j"] < 0.0 or row["observed_v_min_v"] < 0.0):
            raise LabValidationError(f"INVALID_TASK_OUTCOME in task_outcomes row={jid}")
        decision = row["observed_decision"]
        if decision not in {"ALLOW", "DEFER", "SHED", "INSUFFICIENT_EVIDENCE"} or (
            row["observed_completed"] and decision != "ALLOW"
        ):
            raise LabValidationError(f"INCONSISTENT_TASK_DECISION in task_outcomes row={jid}")

    # Map cleanly into V4.1 ExperimentalDataset (grouping TENG/Piezo + wearable rail by timestamp/split)
    prov_src = "measured_bench" if cls == "measured_lab" else cls
    ds_prov = DatasetProvenance(
        data_source_type=prov_src,  # type: ignore[arg-type]
        instrument_id=f"{manifest.instrument_id} (cert={manifest.calibration_certificate_id})",
        calibration_date_iso=manifest.calibration_date_iso,
        operator_or_generator=manifest.operator,
        sampling_rate_hz=manifest.sampling_rate_hz,
        equipment_limits=manifest.equipment_limits,
        is_synthetic_fixture=manifest.is_synthetic,
        notes=f"Derived cleanly from immutable lab bundle {manifest.dataset_id}; {manifest.notes}",
    )

    env_by_split_ts = {(e["split"], e["timestamp_s"]): e for e in env_rows}
    rv_by_split_ts = {(x["split"], x["timestamp_s"]): x for x in rv_rows if x["rail"] == "wearable"}
    h_grouped: Dict[Tuple[str, float], Dict[str, Any]] = {}
    for hr in h_rows:
        g = h_grouped.setdefault((hr["split"], hr["timestamp_s"]), {"teng": 0.0, "piezo": 0.0, "unc": 0.0, "dt": hr["dt_s"], "ts": hr["timestamp_s"], "split": hr["split"]})
        if hr["dt_s"] != g["dt"]:
            raise LabValidationError(f"DURATION_MISMATCH in harvested_vi row={hr['record_id']}")
        g["teng" if hr["channel"] == "teng_mesh" else "piezo"] += hr["energy_j"]
        g.setdefault("channels", set()).add(hr["channel"])
        g["unc"] = max(g["unc"], hr["uncertainty_j"])

    if fd_by_split_ts.keys() != h_grouped.keys():
        raise LabValidationError("ALIGNMENT_MISMATCH: force and harvest groups differ")
    h_recs: List[HarvesterPulseRecord] = []
    for idx, (sk, grp) in enumerate(sorted(h_grouped.items(), key=lambda kv: (kv[0][0], kv[0][1]))):
        fd = fd_by_split_ts[sk]
        if grp["channels"] != {"teng_mesh", "piezo_shoe"}:
            raise LabValidationError(f"ALIGNMENT_MISMATCH: missing harvest channel at {sk}")
        ev = env_by_split_ts.get(sk)
        if ev is None:
            raise LabValidationError(f"ALIGNMENT_MISMATCH in environmental_exposure at {sk}")
        rb = rv_by_split_ts.get(sk)
        if rb is None:
            raise LabValidationError(f"ALIGNMENT_MISMATCH in rail_vi: missing wearable row at split={sk[0]} t={sk[1]}")
        if grp["dt"] != fd["duration_s"] or grp["dt"] != rb["dt_s"]:
            raise LabValidationError(f"DURATION_MISMATCH in force/harvest/wearable interval at {sk}")
        e_mech = fd["force_n"] * fd["displacement_m"]
        teng_share = 0.55 * e_mech
        piezo_share = 0.45 * e_mech
        h_recs.append(
            HarvesterPulseRecord(
                record_id=f"lab_h_{idx}",
                split=grp["split"],
                time_s=grp["ts"],
                duration_s=grp["dt"],
                mech_force_n=fd["force_n"],
                displacement_m=fd["displacement_m"],
                mech_input_energy_j=e_mech,
                teng_mech_share_j=teng_share,
                piezo_mech_share_j=piezo_share,
                temperature_c=ev["temperature_c"],
                humidity_rh=ev["humidity_rh"],
                sweat_level=ev["sweat_level"],
                encapsulation_base=0.78,
                wash_cycles=ev["wash_cycles"],
                flex_cycles=ev["flex_cycles"],
                impact_cycles=ev["impact_cycles"],
                harvested_teng_j=grp["teng"],
                harvested_piezo_j=grp["piezo"],
                bus_delivered_j=rb["energy_j"],
                uncertainty_j=max(grp["unc"], rb["uncertainty_j"]),
            )
        )

    s_recs = [
        StoragePmicObservationRecord(
            record_id=s["record_id"],
            split=s["split"],
            time_s=s["timestamp_s"],
            capacitance_f=s["capacitance_f"],
            v_oc_v=s["v_oc_v"],
            load_power_mw=s["load_power_mw"],
            burst_duration_s=s["burst_duration_s"],
            measured_v_term_v=s["v_term_v"],
            measured_current_ma=s["load_current_ma"],
            measured_reg_efficiency=s["reg_efficiency"],
            observed_burst_success=s["observed_burst_success"],
            uncertainty_v=s["uncertainty_v"],
            uncertainty_eff=s["uncertainty_eff"],
        )
        for s in st_rows
    ]

    d_recs = [
        DegradationObservationRecord(
            record_id=e["record_id"],
            split=e["split"],
            cycle_index=idx,
            wash_cycles=e["wash_cycles"],
            sweat_hours=e["sweat_hours"],
            flex_cycles=e["flex_cycles"],
            impact_cycles=e["impact_cycles"],
            observed_encap_retention=e["observed_encap_retention"],
            uncertainty_retention=e["uncertainty_retention"],
        )
        for idx, e in enumerate(env_rows)
    ]

    try:
        exp_ds = ExperimentalDataset(
            dataset_id=manifest.dataset_id,
            provenance=ds_prov,
            harvester_records=h_recs,
            storage_pmic_records=s_recs,
            degradation_records=d_recs,
        )
    except CalibrationDataError as exc:
        raise LabValidationError(f"DATASET_INVARIANT_FAILED: {exc}") from exc

    lineage_hash = hashlib.sha256(
        json.dumps({"hashes": raw_hashes, "schema": LAB_BUNDLE_SCHEMA_VERSION}, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    return DerivedLabBundle(
        manifest=manifest,
        raw_files_sha256=raw_hashes,
        bundle_lineage_hash=lineage_hash,
        is_raw_immutable=True,
        row_counts={
            "force_displacement": len(fd_rows),
            "harvested_vi": len(h_rows),
            "rail_vi": len(rv_rows),
            "environmental_exposure": len(env_rows),
            "storage_state": len(st_rows),
            "task_outcomes": len(to_rows),
        },
        force_displacement=fd_rows,
        harvested_vi=h_rows,
        rail_vi=rv_rows,
        environmental_exposure=env_rows,
        storage_state=st_rows,
        task_outcomes=to_rows,
        experimental_dataset=exp_ds,
    )


class HILReplayAdapter:
    """Hardware-In-the-Loop adapter replaying lab records against Python V4.1 and C17 V5 runtimes."""

    def __init__(self, adapter_mode: Literal["replay_mock_adapter"] = "replay_mock_adapter") -> None:
        self.adapter_mode = adapter_mode

    def run_qualification(
        self,
        bundle: DerivedLabBundle,
        *,
        seed: int = 42,
        acceptance_z_sigma: float = 3.2,
        replay_duration_s: float = 10.0,
        initial_buffer_soc: float = 0.28,
    ) -> Dict[str, Any]:
        """Calibrate parameters, validate held-out data, and replay workload on Python + C17."""
        admissible = calibrate_parameters(
            bundle.experimental_dataset,
            seed=seed,
            acceptance_z_sigma=acceptance_z_sigma,
        )
        if (not admissible.solver_success
                or admissible.sufficiency_status != "SUFFICIENT_FOR_BOUNDED_INFERENCE"
                or not admissible.admissible_vectors):
            raise LabValidationError("CALIBRATION_NOT_QUALIFIED: no admissible calibration for replay")

        held_out = validate_on_held_out(bundle.experimental_dataset, admissible)
        experiments = rank_prospective_experiments(admissible)

        if not math.isfinite(replay_duration_s) or replay_duration_s <= 0:
            raise LabValidationError("INVALID_REPLAY_DURATION")
        # A truncated measured interval retains its power; missing intervals add no energy.
        # Exclude zero-energy rows, which are evidence of no harvest.
        harvest_events = [
            HarvestPulseEvent(
                start_s=float(r["timestamp_s"]),
                end_s=min(replay_duration_s, float(r["timestamp_s"]) + float(r["dt_s"])),
                power_mw=float(r["energy_j"]) / float(r["dt_s"]) * 1000.0,
            )
            for r in bundle.rail_vi
            if r["timestamp_s"] < replay_duration_s and r["rail"] == "wearable" and r["energy_j"] > 0.0
        ]

        ivs = admissible.parameter_intervals
        # The diagnostic nominal fit is not necessarily an admitted candidate.
        admitted = admissible.admissible_vectors[0]
        nom_esr = float(admitted.esr_ohm)
        max_esr = max(nom_esr, float(ivs["esr_ohm"]["max"]))
        nom_eta = float(admitted.regulator_eff)
        min_eta = min(nom_eta, float(ivs["regulator_eff"]["min"]))

        buf = ElectricalBufferConfig(
            capacitance_f=0.008,
            v_max_v=DEFAULT_WEARABLE_BUFFER.v_max_v,
            v_min_cutoff_v=DEFAULT_WEARABLE_BUFFER.v_min_cutoff_v,
            esr_ohm=nom_esr,
            max_discharge_current_ma=DEFAULT_WEARABLE_BUFFER.max_discharge_current_ma,
            regulator_efficiency=nom_eta,
            leakage_power_mw=DEFAULT_WEARABLE_BUFFER.leakage_power_mw,
        )
        bounds = CertificationBounds(
            capacitance_lower_f=0.0072,
            capacitance_upper_f=0.0088,
            esr_upper_ohm=max_esr,
            reg_eff_lower=min_eta,
            leakage_upper_mw=DEFAULT_WEARABLE_BUFFER.leakage_power_mw * 1.25,
            max_current_lower_ma=DEFAULT_WEARABLE_BUFFER.max_discharge_current_ma * 0.95,
        )

        hil_diff = replay_workload_differential(
            tasks=DEFAULT_V4_WORKLOAD[:3],
            duration_s=replay_duration_s,
            harvest_events=harvest_events,
            buf=buf,
            bounds=bounds,
            initial_buffer_soc=initial_buffer_soc,
            precharged_already_awake=False,
        )

        # Compare predicted storage outcomes against imported observed storage/task records
        obs_task_cnt = len(bundle.task_outcomes)
        obs_completed_cnt = sum(1 for r in bundle.task_outcomes if r["observed_completed"])

        return {
            "hil_adapter_mode": self.adapter_mode,
            "physical_hardware_integrated": False,
            "dataset_id": bundle.manifest.dataset_id,
            "data_classification": bundle.manifest.data_classification,
            "is_synthetic": bundle.manifest.is_synthetic,
            "bundle_lineage_hash": bundle.bundle_lineage_hash,
            "raw_files_sha256": dict(bundle.raw_files_sha256),
            "admissible_set": admissible.to_dict(),
            "held_out_validation": held_out.to_dict(),
            "prospective_experiments_ranked": [asdict(e) for e in experiments],
            "differential_replay": hil_diff,
            "observed_vs_simulated_tasks": {
                "observed_task_rows": obs_task_cnt,
                "observed_completed_count": obs_completed_cnt,
                "python_completed": hil_diff["python_reference"]["completed"],
                "c17_completed": hil_diff["c17_portable_runtime"]["completed"],
                "note": "Observed records remain immutable; discrepancies reflect difference between benchmark fixture schedule and live HIL replay window.",
            },
        }


def list_lab_qualification_templates() -> List[Dict[str, Any]]:
    """Return all 6 proposed laboratory test templates (strictly NOT executed measurements)."""
    templates = [
        {
            "template_id": "tpl_harvester_force_sweep",
            "title": "1. Harvester Characterization (Cyclic TENG Contact & PVDF Force Sweep)",
            "protocol_status": "PROPOSED_PROTOCOL_NOT_EXECUTED",
            "measured_quantities": ["force_n", "displacement_m", "v_open_v", "v_load_v", "i_load_ma", "energy_j"],
            "instruments": ["Electrodynamic shaker / gait load cell", "Electrometer (R_in >= 10 Gohm)", "DAQ >= 1 kHz"],
            "target_parameters": ["teng_conv_eff", "piezo_conv_eff"],
            "acceptance_criterion": "Linear force-energy residual <= 2 sigma, zero clipping_flag rows.",
        },
        {
            "template_id": "tpl_capacitor_esr_pulse",
            "title": "2. Hybrid Storage Capacitor Capacitance & Pulse ESR Sag Characterization",
            "protocol_status": "PROPOSED_PROTOCOL_NOT_EXECUTED",
            "measured_quantities": ["capacitance_f", "v_oc_v", "v_term_v", "load_current_ma", "leakage_uw"],
            "instruments": ["Source-measure unit (SMU)", "4-wire Kelvin probe", "High-Z oscilloscope"],
            "target_parameters": ["esr_ohm"],
            "acceptance_criterion": "Instantaneous ΔV/ΔI across 2..40 mA pulse steps within ±5% across state of charge.",
        },
        {
            "template_id": "tpl_pmic_efficiency_sweep",
            "title": "3. PMIC Buck/Boost & Bypass Regulator Efficiency Sweep",
            "protocol_status": "PROPOSED_PROTOCOL_NOT_EXECUTED",
            "measured_quantities": ["v_rail_v", "i_rail_ma", "load_power_mw", "reg_efficiency"],
            "instruments": ["Dual-channel precision power analyzer", "Programmable μW–mW electronic load"],
            "target_parameters": ["regulator_eff"],
            "acceptance_criterion": "Efficiency curve monotonic and non-saturated over 0.1..25 mW range.",
        },
        {
            "template_id": "tpl_ble_burst_brownout",
            "title": "4. BLE Beacon & Sensor Stack Active/Idle Burst & Brownout Threshold Assay",
            "protocol_status": "PROPOSED_PROTOCOL_NOT_EXECUTED",
            "measured_quantities": ["observed_burst_success", "observed_v_min_v", "observed_energy_j"],
            "instruments": ["Nordic PPK2 / SMU current profiler (>= 10 kHz)", "BLE sniffer"],
            "target_parameters": ["startup_cost_j", "min_operating_voltage_v"],
            "acceptance_criterion": "Zero unlogged packet drops when V_term >= V_min_cutoff across 1000 packets.",
        },
        {
            "template_id": "tpl_progressive_textile_aging",
            "title": "5. Progressive Wash, Sweat Immersion & Flex/Bend Garment Durability Assay",
            "protocol_status": "PROPOSED_PROTOCOL_NOT_EXECUTED",
            "measured_quantities": ["wash_cycles", "sweat_hours", "flex_cycles", "observed_encap_retention", "bus_ohm_per_m"],
            "instruments": ["ISO 6330 textile washer", "Environmental RH chamber (30..92% RH)", "Linear flex rig"],
            "target_parameters": ["encap_wash_decay", "moisture_coeff", "bus_ohm_per_m"],
            "acceptance_criterion": "Held-out validation covers RH >= 88% and >= 40 wash cycles without OOD surprises.",
        },
        {
            "template_id": "tpl_ergonomic_mobility_assessment",
            "title": "6. Human-Subjects Textile Stiffness, Thermal Burden & Gait Compliance Protocol",
            "protocol_status": "PROPOSED_PROTOCOL_NOT_EXECUTED",
            "measured_quantities": ["joint_rom_deg", "microclimate_temp_c", "perceived_discomfort_borg_scale"],
            "instruments": ["Optical motion capture", "Skin temperature/RH skin loggers", "IRB-approved questionnaire"],
            "target_parameters": ["stiffness_proxy_calibration", "thermal_burden_calibration"],
            "acceptance_criterion": "Empirically calibrates V3/V4 stiffness_proxy and thermal_burden_proxy prior to any athlete claim.",
        },
    ]
    return templates


def generate_example_lab_fixtures(base_dir: str | Path = "examples/lab") -> Dict[str, Path]:
    """Deterministically generate clean synthetic bench fixture + faulted validation-rejection fixture."""
    broot = Path(base_dir)
    clean_dir = broot / "synthetic_walking_fixture"
    fault_dir = broot / "faulted_clipping_fixture"
    clean_dir.mkdir(parents=True, exist_ok=True)
    fault_dir.mkdir(parents=True, exist_ok=True)

    # Known generating parameters matching calibration defaults
    gt = CalibratedParameterVector(
        teng_conv_eff=0.052,
        moisture_coeff=3.60,
        piezo_conv_eff=0.041,
        bus_ohm_per_m=4.80,
        esr_ohm=3.20,
        regulator_eff=0.86,
        encap_wash_decay=0.011,
    )
    rng = np.random.default_rng(505)

    specs = [
        ("calibration", 0, 0.500, 22.0, 0.38, 0.12, 0),
        ("calibration", 1, 2.500, 22.0, 0.42, 0.18, 2),
        ("calibration", 2, 4.500, 24.0, 0.48, 0.25, 5),
        ("calibration", 3, 6.500, 27.0, 0.72, 0.65, 18),
        ("calibration", 4, 8.500, 31.0, 0.86, 0.82, 35),
        ("validation", 5, 10.500, 23.0, 0.45, 0.20, 4),
        ("validation", 6, 12.500, 32.0, 0.90, 0.88, 45),
    ]

    fd_rows = []
    h_rows = []
    rv_rows = []
    env_rows = []
    for idx, (split, cyc, ts, temp_c, rh, sw, wash) in enumerate(specs):
        force_n = 780.0 + idx * 45.0
        disp_m = 0.0052
        e_mech = force_n * disp_m
        tmp_h = HarvesterPulseRecord(
            record_id=f"lab_h_{idx}",
            split=split,  # type: ignore[arg-type]
            time_s=ts,
            duration_s=1.0,
            mech_force_n=force_n,
            displacement_m=disp_m,
            mech_input_energy_j=e_mech,
            teng_mech_share_j=0.55 * e_mech,
            piezo_mech_share_j=0.45 * e_mech,
            temperature_c=temp_c,
            humidity_rh=rh,
            sweat_level=sw,
            encapsulation_base=0.78,
            wash_cycles=wash,
            flex_cycles=wash * 2500,
            impact_cycles=wash * 1200,
            harvested_teng_j=0.0,
            harvested_piezo_j=0.0,
            bus_delivered_j=0.0,
            uncertainty_j=0.004,
        )
        pt, pp, pb = _predict_single_harvester(gt, tmp_h)
        ret = _predict_single_degradation(
            gt,
            DegradationObservationRecord("d", split, cyc, wash, wash * 0.4, wash * 2500, wash * 1200, 1.0, 0.02),  # type: ignore[arg-type]
        )
        noise_scale = 0.0012
        pt_o = round(min(0.55 * e_mech, max(0.0, pt + float(rng.normal(0.0, noise_scale)))), 6)
        pp_o = round(min(0.45 * e_mech, max(0.0, pp + float(rng.normal(0.0, noise_scale)))), 6)
        pb_o = round(min(pt_o + pp_o, max(0.0, pb + float(rng.normal(0.0, noise_scale * 0.8)))), 6)

        fd_rows.append([f"fd_{idx}", split, ts, 1.0, "heel_and_thigh", force_n, disp_m, 12.0, 0.0002, "false"])
        h_rows.append([f"ht_{idx}", split, ts, 1.0, "teng_mesh", 18.5, 4.2, round(pt_o * 1e3 / 4.2, 4), pt_o, 0.004, "false"])
        h_rows.append([f"hp_{idx}", split, ts, 1.0, "piezo_shoe", 11.0, 3.1, round(pp_o * 1e3 / 3.1, 4), pp_o, 0.004, "false"])
        rv_rows.append([f"rv_{idx}", split, ts, 1.0, "wearable", 3.3, round(pb_o * 1e3 / 3.3, 4), pb_o, 0.004, "false"])
        env_rows.append([f"env_{idx}", split, ts, temp_c, rh, sw, wash, wash * 2500, wash * 1200, round(wash * 0.4, 2), round(ret, 4), 0.025])

    st_specs = [
        ("st_0", "calibration", 1.0, 0.05, 3.2, 15.0, 0.004),
        ("st_1", "calibration", 3.0, 0.05, 4.0, 22.0, 0.004),
        ("st_2", "calibration", 5.0, 0.05, 3.6, 5.0, 0.006),
        ("st_3", "validation", 11.0, 0.05, 3.5, 18.0, 0.004),
    ]
    st_rows = []
    for sid, sp, ts, cf, voc, pmw, bd in st_specs:
        vt, ic, ef = _predict_single_storage(
            gt,
            StoragePmicObservationRecord(sid, sp, ts, cf, voc, pmw, bd, 0.0, 0.0, 0.85, True, 0.01, 0.015),  # type: ignore[arg-type]
        )
        st_rows.append([sid, sp, ts, cf, voc, round(vt, 4), round(ic, 3), pmw, bd, round(ef, 4), str(vt >= 2.0).lower(), 0.01, 0.015, "false"])

    to_rows = [
        [1, "imu_sample", "sensing", 0.0, 0.10, "ALLOW", "true", 0.000027, 3.18],
        [2, "ble_beacon", "wireless", 0.0, 0.20, "ALLOW", "true", 0.000060, 3.14],
        [3, "flash_log", "logging", 0.0, 0.25, "ALLOW", "true", 0.000048, 3.11],
    ]

    def _write_csv(p: Path, header: List[str], rows: List[List[Any]]) -> None:
        with p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)

    file_defs = {
        "force_displacement": ("force_displacement.csv", ["record_id", "split", "timestamp_s", "duration_s", "zone_id", "force_n", "displacement_m", "uncertainty_n", "uncertainty_m", "clipping_flag"], fd_rows),
        "harvested_vi": ("harvested_vi.csv", ["record_id", "split", "timestamp_s", "dt_s", "channel", "v_open_v", "v_load_v", "i_load_ma", "energy_j", "uncertainty_j", "clipping_flag"], h_rows),
        "rail_vi": ("rail_vi.csv", ["record_id", "split", "timestamp_s", "dt_s", "rail", "v_rail_v", "i_rail_ma", "energy_j", "uncertainty_j", "clipping_flag"], rv_rows),
        "environmental_exposure": ("environmental_exposure.csv", ["record_id", "split", "timestamp_s", "temperature_c", "humidity_rh", "sweat_level", "wash_cycles", "flex_cycles", "impact_cycles", "sweat_hours", "observed_encap_retention", "uncertainty_retention"], env_rows),
        "storage_state": ("storage_state.csv", ["record_id", "split", "timestamp_s", "capacitance_f", "v_oc_v", "v_term_v", "load_current_ma", "load_power_mw", "burst_duration_s", "reg_efficiency", "observed_burst_success", "uncertainty_v", "uncertainty_eff", "clipping_flag"], st_rows),
        "task_outcomes": ("task_outcomes.csv", ["job_id", "task_id", "category", "arrival_s", "deadline_s", "observed_decision", "observed_completed", "observed_energy_j", "observed_v_min_v"], to_rows),
    }

    for key, (fname, hdr, rows) in file_defs.items():
        _write_csv(clean_dir / fname, hdr, rows)
        _write_csv(fault_dir / fname, hdr, rows)

    man_clean = {
        "schema_version": LAB_BUNDLE_SCHEMA_VERSION,
        "dataset_id": "v5_synthetic_walking_fixture_seed505",
        "data_classification": "synthetic_noisy",
        "is_synthetic": True,
        "instrument_id": "synthetic_fixture_generator_v5 (NOT_MEASURED_HARDWARE)",
        "calibration_date_iso": "2026-12-23",
        "calibration_certificate_id": "SYNTHETIC_NONE",
        "operator": "kinetic_mesh.lab_integration.generate_example_lab_fixtures",
        "sampling_rate_hz": 1000.0,
        "clock_drift_tolerance_s": 0.0002,
        "equipment_limits": {"force_n": [0.0, 4000.0], "voltage_v": [0.0, 30.0], "temperature_c": [-10.0, 65.0], "humidity_rh": [0.0, 1.0]},
        "raw_files": {k: v[0] for k, v in file_defs.items()},
        "notes": "Synthetic fixture generated with known GT params; never label as physical lab measurement.",
    }
    (clean_dir / "manifest.json").write_text(json.dumps(man_clean, indent=2), encoding="utf-8")

    # Faulted fixture: inject clipping + clock drift to prove strict non-repair rejection
    man_fault = {**man_clean, "dataset_id": "v5_faulted_clipping_and_drift_fixture"}
    (fault_dir / "manifest.json").write_text(json.dumps(man_fault, indent=2), encoding="utf-8")
    fault_h_rows = [list(r) for r in h_rows]
    fault_h_rows[0][-1] = "true"  # clipping_flag = true!
    fault_h_rows[1][2] = 0.50045  # 0.45 ms clock drift > 0.2 ms tolerance against 1000 Hz grid
    _write_csv(fault_dir / "harvested_vi.csv", file_defs["harvested_vi"][1], fault_h_rows)

    return {"clean_fixture": clean_dir, "faulted_fixture": fault_dir}
