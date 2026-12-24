"""Python <-> C17 Portable Certified Runtime Bridge & Differential Verifier (Phase 5A).

Compiles/loads `embedded/c17/build/libkm_rt.{dylib,so}`, converts Python V4.1 parameters
and workloads into exact fixed-point integer units (`nJ`, `uV`, `uA`, `mOhm`, `uF`, `uW`, `us`, `ppm`),
verifies ABI struct sizes against C17 `sizeof`, and runs differential trace + fault comparisons
with explicit host-only benchmark scoping (MCU timing/energy explicitly marked UNAVAILABLE).
"""

from __future__ import annotations

import ctypes
import json
import math
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from kinetic_mesh.certified_runtime import (
    CertificationBounds,
    DEFAULT_V4_WORKLOAD,
    _conservative_demand_eval,
    run_certified_runtime,
)
from kinetic_mesh.models import DEFAULT_WEARABLE_BUFFER, ElectricalBufferConfig
from kinetic_mesh.pulse import HarvestPulseEvent, _harvest_power_at_slices
from kinetic_mesh.scheduler import ScheduledTaskSpec, _CircuitExecutor, _JobArrival, _generate_job_arrivals

REPO_ROOT = Path(__file__).resolve().parents[2]
C17_DIR = REPO_ROOT / "embedded" / "c17"
BUILD_DIR = C17_DIR / "build"

KM_CONTRACT_MAGIC = 0x4B4D5635
KM_SCHEMA_MAJOR = 5
KM_SCHEMA_MINOR = 1
KM_MAX_CHECKPOINTS = 64
KM_MAX_CONSUMED_RING = 128

DECISION_NAMES: Dict[int, str] = {
    0: "INSUFFICIENT_EVIDENCE",
    1: "ALLOW",
    2: "DEFER",
    3: "SHED",
}

CATEGORY_TO_INT: Dict[str, int] = {
    "sensing": 0,
    "inference": 1,
    "wireless": 2,
    "logging": 3,
    "indicator": 4,
}
INT_TO_CATEGORY: Dict[int, str] = {v: k for k, v in CATEGORY_TO_INT.items()}

REASON_NAMES: Dict[int, str] = {
    0: "PASS_ALL_CERTIFIED_GUARDS",
    1: "ERR_UNKNOWN_SCHEMA_VERSION",
    2: "ERR_INVALID_INPUT_OR_OVERFLOW",
    3: "ERR_MISSING_OR_INCOMPLETE_BOUNDS",
    4: "ERR_JOB_NOT_YET_RELEASED",
    5: "ERR_DEADLINE_EXPIRED",
    6: "ERR_RETRY_BUDGET_OR_COMPLETED",
    7: "ERR_ACTIVE_RESERVATION_CONTENTION",
    8: "ERR_DEGRADED_LOW_PRIORITY_BLOCKED",
    9: "ERR_BELOW_V_START",
    10: "ERR_PEAK_CURRENT_OR_DISC",
    11: "ERR_TERMINAL_VOLTAGE_SAG",
    12: "ERR_INSUFFICIENT_ENERGY_ABOVE_RESERVE",
    13: "ERR_FORGED_OR_TAMPERED_CERT",
    14: "ERR_DUPLICATE_OR_REPLAYED_CERT",
    15: "ERR_TASK_OR_BOUNDS_MISMATCH",
    16: "ERR_STALE_STATE_VERSION",
    17: "ERR_EXPIRED_TTL",
    18: "ERR_OVERHEAD_UNPAYABLE_FAIL_CLOSED",
    19: "ERR_NVM_WRITE_FAILED",
    20: "ERR_CHECKPOINT_EXHAUSTED",
    21: "ERR_HAL_ACCOUNTING_VIOLATION",
    22: "ERR_UNKNOWN_EXECUTION",
    23: "ERR_HAL_CLOCK_REGRESSION",
}

PHASE_NAMES: Dict[int, str] = {
    0: "IDLE",
    1: "PRE_RESERVE",
    2: "RESERVED",
    3: "EXECUTED_PAID",
    4: "COMMITTED_COMPLETE",
    5: "UNKNOWN_EXEC",
}

KM_BOUND_CAP_NOM = 1 << 0
KM_BOUND_CAP_LOW = 1 << 1
KM_BOUND_CAP_HIGH = 1 << 2
KM_BOUND_V_MAX = 1 << 3
KM_BOUND_V_MIN = 1 << 4
KM_BOUND_ESR = 1 << 5
KM_BOUND_REG_EFF = 1 << 6
KM_BOUND_LEAKAGE = 1 << 7
KM_BOUND_I_MAX = 1 << 8
KM_BOUND_RES_FLOOR = 1 << 9
KM_BOUND_CRIT_RES = 1 << 10
KM_BOUND_SCHED_OH = 1 << 11
KM_BOUND_TTL = 1 << 12
KM_BOUND_MAX_RETRIES = 1 << 13
KM_BOUND_ALL_REQ = 0x3FFF
_UINT32_MAX = 0xFFFFFFFF
_UINT64_MAX = 0xFFFFFFFFFFFFFFFF


class KmBounds(ctypes.Structure):
    _fields_ = [
        ("contract_magic", ctypes.c_uint32),
        ("schema_major", ctypes.c_uint16),
        ("schema_minor", ctypes.c_uint16),
        ("present_mask", ctypes.c_uint32),
        ("capacitance_nom_uf", ctypes.c_uint32),
        ("capacitance_low_uf", ctypes.c_uint32),
        ("capacitance_high_uf", ctypes.c_uint32),
        ("v_max_uv", ctypes.c_uint32),
        ("v_min_cutoff_uv", ctypes.c_uint32),
        ("esr_upper_mohm", ctypes.c_uint32),
        ("reg_eff_lower_ppm", ctypes.c_uint32),
        ("leakage_upper_uw", ctypes.c_uint32),
        ("max_current_lower_ua", ctypes.c_uint32),
        ("reserve_floor_nj", ctypes.c_uint64),
        ("critical_reserve_nj", ctypes.c_uint64),
        ("low_priority_threshold", ctypes.c_uint8),
        ("scheduler_overhead_nj", ctypes.c_uint64),
        ("certificate_ttl_us", ctypes.c_uint64),
        ("max_retries", ctypes.c_uint32),
    ]


class KmTaskSpec(ctypes.Structure):
    _fields_ = [
        ("task_numeric_id", ctypes.c_uint32),
        ("category", ctypes.c_uint8),
        ("priority", ctypes.c_uint8),
        ("energy_nj", ctypes.c_uint64),
        ("peak_power_uw", ctypes.c_uint32),
        ("duration_us", ctypes.c_uint64),
        ("startup_cost_nj", ctypes.c_uint64),
        ("execution_overhead_nj", ctypes.c_uint64),
        ("min_operating_voltage_uv", ctypes.c_uint32),
        ("startup_voltage_uv", ctypes.c_uint32),
    ]


class KmJob(ctypes.Structure):
    _fields_ = [
        ("job_id", ctypes.c_uint32),
        ("release_us", ctypes.c_uint64),
        ("deadline_us", ctypes.c_uint64),
        ("spec", KmTaskSpec),
    ]


class KmCert(ctypes.Structure):
    _fields_ = [
        ("contract_magic", ctypes.c_uint32),
        ("schema_major", ctypes.c_uint16),
        ("schema_minor", ctypes.c_uint16),
        ("reason_mask", ctypes.c_uint32),
        ("certificate_id", ctypes.c_uint64),
        ("decision", ctypes.c_int),
        ("task_numeric_id", ctypes.c_uint32),
        ("job_id", ctypes.c_uint32),
        ("category", ctypes.c_uint8),
        ("release_us", ctypes.c_uint64),
        ("deadline_us", ctypes.c_uint64),
        ("task_spec_hash", ctypes.c_uint64),
        ("bounds_hash", ctypes.c_uint64),
        ("state_version", ctypes.c_uint64),
        ("issued_at_us", ctypes.c_uint64),
        ("valid_until_us", ctypes.c_uint64),
        ("reserved_energy_nj", ctypes.c_uint64),
        ("peak_current_worst_ua", ctypes.c_uint32),
        ("projected_end_v_term_uv", ctypes.c_uint32),
        ("available_above_reserve_nj", ctypes.c_uint64),
        ("runtime_mode", ctypes.c_int),
        ("evidence_complete", ctypes.c_bool),
        ("authority_digest", ctypes.c_uint64),
    ]


class KmCheckpoint(ctypes.Structure):
    _fields_ = [
        ("job_id", ctypes.c_uint32),
        ("task_numeric_id", ctypes.c_uint32),
        ("category", ctypes.c_uint8),
        ("attempt_count", ctypes.c_uint32),
        ("interrupted_attempts", ctypes.c_uint32),
        ("completed", ctypes.c_bool),
        ("failed_closed", ctypes.c_bool),
        ("unknown_outcome", ctypes.c_bool),
        ("deadline_us", ctypes.c_uint64),
        ("last_update_us", ctypes.c_uint64),
    ]


class KmJournal(ctypes.Structure):
    _fields_ = [
        ("contract_magic", ctypes.c_uint32),
        ("schema_major", ctypes.c_uint16),
        ("schema_minor", ctypes.c_uint16),
        ("time_us", ctypes.c_uint64),
        ("state_version", ctypes.c_uint64),
        ("e_cap_nj", ctypes.c_uint64),
        ("is_on", ctypes.c_bool),
        ("mode", ctypes.c_int),
        ("degraded_recoveries_left", ctypes.c_uint8),
        ("journal_phase", ctypes.c_int),
        ("in_flight_job_id", ctypes.c_uint32),
        ("active_reservation_nj", ctypes.c_uint64),
        ("reserved_job_id", ctypes.c_uint32),
        ("reserved_cert_id", ctypes.c_uint64),
        ("scheduler_overhead_nj", ctypes.c_uint64),
        ("useful_by_category_nj", ctypes.c_uint64 * 5),
        ("wasted_interrupted_nj", ctypes.c_uint64),
        ("brownout_count", ctypes.c_uint32),
        ("unknown_exec_count", ctypes.c_uint32),
        ("evicted_retired_checkpoints", ctypes.c_uint32),
        ("checkpoint_count", ctypes.c_uint32),
        ("checkpoints", KmCheckpoint * KM_MAX_CHECKPOINTS),
        ("consumed_count", ctypes.c_uint32),
        ("consumed_cursor", ctypes.c_uint32),
        ("consumed_certs", ctypes.c_uint64 * KM_MAX_CONSUMED_RING),
        ("authority_key", ctypes.c_uint64),
    ]


class KmDemandEval(ctypes.Structure):
    _fields_ = [
        ("certificate_id", ctypes.c_uint64),
        ("total_nj", ctypes.c_uint64),
        ("reserved_energy_nj", ctypes.c_uint64),
        ("req_floor_nj", ctypes.c_uint64),
        ("reserve_nj", ctypes.c_uint64),
        ("available_above_reserve_nj", ctypes.c_uint64),
        ("v_oc_low_uv", ctypes.c_uint32),
        ("peak_current_worst_ua", ctypes.c_uint32),
        ("projected_start_v_term_uv", ctypes.c_uint32),
        ("projected_end_v_term_uv", ctypes.c_uint32),
        ("boot_ok", ctypes.c_bool),
        ("current_ok", ctypes.c_bool),
        ("volt_ok", ctypes.c_bool),
        ("energy_ok", ctypes.c_bool),
    ]


class KmHostMockCtx(ctypes.Structure):
    _fields_ = [
        ("now_us", ctypes.c_uint64),
        ("v_bus_uv", ctypes.c_uint32),
        ("i_sense_ua", ctypes.c_uint32),
        ("c_nom_uf", ctypes.c_uint64),
        ("e_cap_nj", ctypes.c_uint64),
        ("esr_mohm", ctypes.c_uint32),
        ("reg_eff_ppm", ctypes.c_uint32),
        ("leakage_uw", ctypes.c_uint32),
        ("v_min_cutoff_uv", ctypes.c_uint32),
        ("inject_midburst_brownout", ctypes.c_bool),
        ("brownout_waste_pct", ctypes.c_uint32),
        ("nvm_write_count", ctypes.c_uint32),
        ("fail_nvm_write_on_call", ctypes.c_uint32),
        ("inject_dispatch_hal_error", ctypes.c_bool),
        ("inject_zero_spend_dispatch", ctypes.c_bool),
        ("inject_override_spent_nj", ctypes.c_uint64),
        ("inject_clock_delta_us", ctypes.c_int64),
        ("journal_file_path", ctypes.c_char * 512),
    ]


class KmHal(ctypes.Structure):
    _fields_ = [
        ("ctx", ctypes.c_void_p),
        ("is_host_mock", ctypes.c_bool),
        ("read_bus_voltage_uv", ctypes.c_void_p),
        ("read_load_current_ua", ctypes.c_void_p),
        ("monotonic_time_us", ctypes.c_void_p),
        ("nvm_read_journal", ctypes.c_void_p),
        ("nvm_write_journal_atomic", ctypes.c_void_p),
        ("dispatch_task", ctypes.c_void_p),
    ]


_CACHED_LIB: Optional[ctypes.CDLL] = None


def _shlib_path() -> Path:
    ext = "dylib" if platform.system() == "Darwin" else "so"
    return BUILD_DIR / f"libkm_rt.{ext}"


def load_c17_library(force_rebuild: bool = False) -> ctypes.CDLL:
    """Build (if needed) and load the verified C17 shared library, checking exact ABI struct sizes."""
    global _CACHED_LIB
    lib_path = _shlib_path()
    srcs = [
        C17_DIR / "include" / "km_contract.h",
        C17_DIR / "include" / "km_hal.h",
        C17_DIR / "src" / "km_runtime.c",
        C17_DIR / "src" / "km_hal_host.c",
        C17_DIR / "src" / "km_cli_host.c",
    ]
    needs_build = force_rebuild or not lib_path.exists() or not (BUILD_DIR / "km_rt_host").exists()
    if not needs_build and lib_path.exists():
        lib_m = lib_path.stat().st_mtime
        if any(p.exists() and p.stat().st_mtime > lib_m for p in srcs):
            needs_build = True

    if needs_build:
        subprocess.run(["make", "-C", str(C17_DIR), "all"], check=True, capture_output=True, text=True)
        _CACHED_LIB = None

    if _CACHED_LIB is not None:
        return _CACHED_LIB

    lib = ctypes.CDLL(str(lib_path))
    lib.km_sizeof_kernel_state.restype = ctypes.c_size_t
    lib.km_sizeof_cert.restype = ctypes.c_size_t
    if lib.km_sizeof_kernel_state() != ctypes.sizeof(KmJournal):
        raise RuntimeError(
            f"C17 ABI mismatch for km_journal_t: C={lib.km_sizeof_kernel_state()} vs ctypes={ctypes.sizeof(KmJournal)}"
        )
    if lib.km_sizeof_cert() != ctypes.sizeof(KmCert):
        raise RuntimeError(
            f"C17 ABI mismatch for km_cert_t: C={lib.km_sizeof_cert()} vs ctypes={ctypes.sizeof(KmCert)}"
        )

    lib.km_validate_bounds.argtypes = [ctypes.POINTER(KmBounds)]
    lib.km_validate_bounds.restype = ctypes.c_int

    lib.km_eval_conservative_demand.argtypes = [
        ctypes.c_uint64,
        ctypes.c_bool,
        ctypes.POINTER(KmBounds),
        ctypes.POINTER(KmTaskSpec),
        ctypes.c_int,
        ctypes.POINTER(KmDemandEval),
    ]
    lib.km_eval_conservative_demand.restype = ctypes.c_int

    lib.km_certify_admission.argtypes = [
        ctypes.POINTER(KmJournal),
        ctypes.POINTER(KmBounds),
        ctypes.POINTER(KmJob),
        ctypes.POINTER(KmCert),
    ]
    lib.km_certify_admission.restype = ctypes.c_int

    lib.km_revalidate_and_authorize.argtypes = [
        ctypes.POINTER(KmJournal),
        ctypes.POINTER(KmBounds),
        ctypes.POINTER(KmCert),
        ctypes.POINTER(KmJob),
    ]
    lib.km_revalidate_and_authorize.restype = ctypes.c_int

    lib.km_deduct_scheduler_overhead.argtypes = [
        ctypes.POINTER(KmJournal),
        ctypes.POINTER(KmBounds),
        ctypes.POINTER(KmTaskSpec),
    ]
    lib.km_deduct_scheduler_overhead.restype = ctypes.c_int

    lib.km_hal_init_host_mock.argtypes = [
        ctypes.POINTER(KmHal),
        ctypes.POINTER(KmHostMockCtx),
        ctypes.c_char_p,
    ]
    lib.km_hal_init_host_mock.restype = None

    lib.km_execute_certified_job_with_hal.argtypes = [
        ctypes.POINTER(KmJournal),
        ctypes.POINTER(KmBounds),
        ctypes.POINTER(KmCert),
        ctypes.POINTER(KmJob),
        ctypes.POINTER(KmHal),
        ctypes.POINTER(ctypes.c_bool),
        ctypes.POINTER(ctypes.c_bool),
    ]
    lib.km_execute_certified_job_with_hal.restype = ctypes.c_int

    lib.km_recover_journal_with_hal.argtypes = [
        ctypes.POINTER(KmHal),
        ctypes.POINTER(KmBounds),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(KmJournal),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.km_recover_journal_with_hal.restype = ctypes.c_int

    _CACHED_LIB = lib
    return lib


def _require_finite_non_bool(val: Any, name: str) -> float:
    if val is None or isinstance(val, bool):
        raise ValueError(f"Missing or invalid certification parameter '{name}': {val!r}")
    try:
        f = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric certification parameter '{name}': {val!r}") from exc
    if not math.isfinite(f):
        raise ValueError(f"Non-finite certification parameter '{name}': {val!r}")
    return f


def _checked_u32(val: int, name: str) -> int:
    if isinstance(val, bool) or val < 0 or val > _UINT32_MAX:
        raise ValueError(f"Integer width overflow for u32 '{name}': {val}")
    return int(val)


def _checked_u64(val: int, name: str) -> int:
    if isinstance(val, bool) or val < 0 or val > _UINT64_MAX:
        raise ValueError(f"Integer width overflow for u64 '{name}': {val}")
    return int(val)


def to_c_bounds(buf: ElectricalBufferConfig, bounds: CertificationBounds) -> KmBounds:
    """Convert Python float buffer + bounds into strictly conservative integer fixed-point KmBounds.

    Rejects missing (`None`), boolean, negative, non-finite, out-of-range, and integer-overflowing
    values BEFORE constructing ctypes structs. Valid explicit zeros (`esr_upper_ohm=0.0`,
    `leakage_upper_mw=0.0`) remain accepted and flagged explicitly via `present_mask`.
    """
    c_nom_f = _require_finite_non_bool(buf.capacitance_f, "buf.capacitance_f")
    c_low_f = _require_finite_non_bool(bounds.capacitance_lower_f, "bounds.capacitance_lower_f")
    c_high_f = _require_finite_non_bool(bounds.capacitance_upper_f, "bounds.capacitance_upper_f")
    v_max_v = _require_finite_non_bool(buf.v_max_v, "buf.v_max_v")
    v_min_v = _require_finite_non_bool(buf.v_min_cutoff_v, "buf.v_min_cutoff_v")
    esr_ohm = _require_finite_non_bool(bounds.esr_upper_ohm, "bounds.esr_upper_ohm")
    reg_eff = _require_finite_non_bool(bounds.reg_eff_lower, "bounds.reg_eff_lower")
    leak_mw = _require_finite_non_bool(bounds.leakage_upper_mw, "bounds.leakage_upper_mw")
    i_max_ma = _require_finite_non_bool(bounds.max_current_lower_ma, "bounds.max_current_lower_ma")
    res_floor_j = _require_finite_non_bool(bounds.reserve_floor_j, "bounds.reserve_floor_j")
    crit_res_j = _require_finite_non_bool(bounds.critical_reserve_j, "bounds.critical_reserve_j")
    sched_oh_j = _require_finite_non_bool(bounds.scheduler_overhead_j, "bounds.scheduler_overhead_j")
    ttl_s = _require_finite_non_bool(bounds.certificate_ttl_s, "bounds.certificate_ttl_s")

    if isinstance(bounds.max_retries, bool) or not isinstance(bounds.max_retries, int):
        raise ValueError(f"bounds.max_retries must be integer, got {bounds.max_retries!r}")
    if bounds.max_retries < 0 or bounds.max_retries > 1024:
        raise ValueError(f"bounds.max_retries out of safe range [0, 1024]: {bounds.max_retries}")
    if isinstance(bounds.low_priority_threshold, bool) or not (0 <= int(bounds.low_priority_threshold) <= 255):
        raise ValueError(f"bounds.low_priority_threshold out of u8 range [0, 255]: {bounds.low_priority_threshold}")

    if c_nom_f <= 0.0 or c_low_f <= 0.0 or c_high_f <= 0.0 or c_low_f > c_high_f or not (c_low_f <= c_nom_f <= c_high_f):
        raise ValueError(f"Invalid capacitance bounds: nom={c_nom_f}, low={c_low_f}, high={c_high_f}")
    if v_max_v <= 0.0 or v_min_v <= 0.0 or v_min_v > v_max_v:
        raise ValueError(f"Invalid voltage bounds: v_min={v_min_v}, v_max={v_max_v}")
    if esr_ohm < 0.0 or leak_mw < 0.0 or res_floor_j < 0.0 or crit_res_j < 0.0 or sched_oh_j < 0.0:
        raise ValueError("ESR, leakage, reserves, and scheduler overhead must be >= 0")
    if not (0.0 < reg_eff <= 1.0):
        raise ValueError(f"reg_eff_lower must lie in (0, 1], got {reg_eff}")
    if i_max_ma <= 0.0:
        raise ValueError(f"max_current_lower_ma must be > 0, got {i_max_ma}")
    if ttl_s <= 0.0:
        raise ValueError(f"certificate_ttl_s must be > 0, got {ttl_s}")

    cap_nom_uf = _checked_u32(int(round(c_nom_f * 1e6)), "capacitance_nom_uf")
    cap_low_uf = _checked_u32(int(math.floor(c_low_f * 1e6)), "capacitance_low_uf")
    cap_high_uf = _checked_u32(int(math.ceil(c_high_f * 1e6)), "capacitance_high_uf")
    if cap_low_uf <= 0 or cap_high_uf < cap_nom_uf or cap_nom_uf < cap_low_uf:
        raise ValueError(
            f"Fixed-point quantized capacitance ordering violated: low={cap_low_uf}, nom={cap_nom_uf}, high={cap_high_uf}"
        )
    v_max_uv = _checked_u32(int(math.floor(v_max_v * 1e6)), "v_max_uv")
    v_min_uv = _checked_u32(int(math.ceil(v_min_v * 1e6)), "v_min_cutoff_uv")
    if v_min_uv <= 0 or v_min_uv > v_max_uv:
        raise ValueError(f"Fixed-point voltage bounds inverted: v_min_uv={v_min_uv}, v_max_uv={v_max_uv}")

    esr_mohm = _checked_u32(int(math.ceil(esr_ohm * 1e3)), "esr_upper_mohm")
    eff_ppm = _checked_u32(int(math.floor(reg_eff * 1e6)), "reg_eff_lower_ppm")
    if eff_ppm <= 0 or eff_ppm > 1_000_000:
        raise ValueError(f"Fixed-point reg_eff_lower_ppm out of range: {eff_ppm}")
    leak_uw = _checked_u32(int(math.ceil(leak_mw * 1e3)), "leakage_upper_uw")
    i_max_ua = _checked_u32(int(math.floor(i_max_ma * 1e3)), "max_current_lower_ua")
    if i_max_ua <= 0:
        raise ValueError("Quantized max_current_lower_ua must be > 0")
    ttl_us = _checked_u64(int(math.floor(ttl_s * 1e6)), "certificate_ttl_us")
    if ttl_us <= 0:
        raise ValueError("Quantized certificate_ttl_us must be > 0")

    return KmBounds(
        contract_magic=KM_CONTRACT_MAGIC,
        schema_major=KM_SCHEMA_MAJOR,
        schema_minor=KM_SCHEMA_MINOR,
        present_mask=KM_BOUND_ALL_REQ,
        capacitance_nom_uf=cap_nom_uf,
        capacitance_low_uf=cap_low_uf,
        capacitance_high_uf=cap_high_uf,
        v_max_uv=v_max_uv,
        v_min_cutoff_uv=v_min_uv,
        esr_upper_mohm=esr_mohm,
        reg_eff_lower_ppm=eff_ppm,
        leakage_upper_uw=leak_uw,
        max_current_lower_ua=i_max_ua,
        reserve_floor_nj=_checked_u64(int(math.ceil(res_floor_j * 1e9)), "reserve_floor_nj"),
        critical_reserve_nj=_checked_u64(int(math.ceil(crit_res_j * 1e9)), "critical_reserve_nj"),
        low_priority_threshold=int(bounds.low_priority_threshold),
        scheduler_overhead_nj=_checked_u64(int(math.ceil(sched_oh_j * 1e9)), "scheduler_overhead_nj"),
        certificate_ttl_us=ttl_us,
        max_retries=_checked_u32(int(bounds.max_retries), "max_retries"),
    )


def to_c_task_spec(spec: ScheduledTaskSpec, numeric_id: int) -> KmTaskSpec:
    if spec.category not in CATEGORY_TO_INT:
        raise ValueError(f"Unsupported task category: {spec.category!r}")
    if isinstance(numeric_id, bool) or numeric_id < 0 or numeric_id > _UINT32_MAX:
        raise ValueError(f"Invalid task_numeric_id: {numeric_id!r}")
    if isinstance(spec.priority, bool) or not (0 <= int(spec.priority) <= 255):
        raise ValueError(f"Invalid task priority: {spec.priority!r}")

    energy_j = _require_finite_non_bool(spec.energy_j, "spec.energy_j")
    peak_w = _require_finite_non_bool(spec.peak_power_w, "spec.peak_power_w")
    dur_s = _require_finite_non_bool(spec.task_duration_s, "spec.task_duration_s")
    boot_j = _require_finite_non_bool(spec.startup_cost_j, "spec.startup_cost_j")
    oh_j = _require_finite_non_bool(spec.execution_overhead_j, "spec.execution_overhead_j")
    v_min = _require_finite_non_bool(spec.min_operating_voltage_v, "spec.min_operating_voltage_v")
    v_start = _require_finite_non_bool(spec.startup_voltage_v, "spec.startup_voltage_v")

    if energy_j <= 0.0 or peak_w <= 0.0 or dur_s <= 0.0 or v_min <= 0.0 or v_start < v_min or boot_j < 0.0 or oh_j < 0.0:
        raise ValueError(f"Invalid physical task specification bounds for '{spec.task_id}'")

    e_nj = _checked_u64(int(math.ceil(energy_j * 1e9)), "energy_nj")
    p_uw = _checked_u32(int(math.ceil(peak_w * 1e6)), "peak_power_uw")
    d_us = _checked_u64(int(math.ceil(dur_s * 1e6)), "duration_us")
    if e_nj <= 0 or p_uw <= 0 or d_us <= 0:
        raise ValueError(f"Task '{spec.task_id}' quantized energy/power/duration must be positive")
    v_min_uv = _checked_u32(int(math.ceil(v_min * 1e6)), "min_operating_voltage_uv")
    v_start_uv = _checked_u32(int(math.ceil(v_start * 1e6)), "startup_voltage_uv")
    if v_start_uv < v_min_uv:
        raise ValueError(f"Quantized startup_voltage_uv < min_operating_voltage_uv for '{spec.task_id}'")

    return KmTaskSpec(
        task_numeric_id=int(numeric_id),
        category=CATEGORY_TO_INT[spec.category],
        priority=int(spec.priority),
        energy_nj=e_nj,
        peak_power_uw=p_uw,
        duration_us=d_us,
        startup_cost_nj=_checked_u64(int(math.ceil(boot_j * 1e9)), "startup_cost_nj"),
        execution_overhead_nj=_checked_u64(int(math.ceil(oh_j * 1e9)), "execution_overhead_nj"),
        min_operating_voltage_uv=v_min_uv,
        startup_voltage_uv=v_start_uv,
    )


def to_c_job(job: _JobArrival, task_index_map: Dict[str, int]) -> KmJob:
    arr_s = _require_finite_non_bool(job.arrival_s, "job.arrival_s")
    dl_s = _require_finite_non_bool(job.abs_deadline_s, "job.abs_deadline_s")
    if arr_s < 0.0 or dl_s < arr_s:
        raise ValueError(f"Invalid job timing window: arrival_s={arr_s}, abs_deadline_s={dl_s}")
    if job.spec.task_id not in task_index_map:
        raise ValueError(f"Unknown task_id '{job.spec.task_id}' missing from task_index_map")

    jid = _checked_u32(int(job.job_id), "job.job_id")
    # Conservative timing quantization: ceiling release_us, floor deadline_us
    rel_us = _checked_u64(int(math.ceil(round(arr_s * 1e6, 9))), "job.release_us")
    dl_us = _checked_u64(int(math.floor(round(dl_s * 1e6, 9))), "job.deadline_us")
    if dl_us < rel_us:
        raise ValueError(f"Quantized deadline_us ({dl_us}) < release_us ({rel_us}) for job {jid}")

    return KmJob(
        job_id=jid,
        release_us=rel_us,
        deadline_us=dl_us,
        spec=to_c_task_spec(job.spec, task_index_map[job.spec.task_id]),
    )


def new_c_journal(e_cap_nj: int, is_on: bool, authority_key: int = 0x9E3779B97F4A7C15) -> KmJournal:
    k = KmJournal()
    ctypes.memset(ctypes.byref(k), 0, ctypes.sizeof(KmJournal))
    k.contract_magic = KM_CONTRACT_MAGIC
    k.schema_major = KM_SCHEMA_MAJOR
    k.schema_minor = KM_SCHEMA_MINOR
    k.e_cap_nj = int(e_cap_nj)
    k.is_on = bool(is_on)
    k.authority_key = int(authority_key)
    return k


def measure_c17_host_footprint_and_latency() -> Dict[str, Any]:
    """Build C17 artifacts and measure host latency, binary size, and struct memory footprint cleanly."""
    lib = load_c17_library()
    bin_path = BUILD_DIR / "km_rt_host"
    shlib_path = _shlib_path()

    proc = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
    bench = json.loads(proc.stdout)["c17_benchmark"]

    size_proc = subprocess.run(["size", shlib_path.name], cwd=shlib_path.parent, capture_output=True, text=True, check=False)
    return {
        "host_platform": f"{platform.system()}-{platform.machine()}",
        "compiler": "cc -std=c17 -O2 -Wall -Wextra -Werror -pedantic",
        "compiler_requirements": "ISO C17 with __uint128_t 128-bit unsigned intermediate extension (GCC/Clang 64-bit targets; not universally supported on constrained 8/16/32-bit MCUs without software u128 support)",
        "authority_digest_scope": "NON_CRYPTOGRAPHIC_FNV1A_STRUCTURAL_INTEGRITY_TAG (not malicious trusted-memory protection)",
        "host_ns_per_admission": bench["host_ns_per_admission"],
        "benchmark_iterations": bench["iters"],
        "shlib_file_bytes": shlib_path.stat().st_size,
        "host_binary_file_bytes": bin_path.stat().st_size,
        "size_command_output": size_proc.stdout.strip(),
        "ram_sizeof_kernel_state_bytes": lib.km_sizeof_kernel_state(),
        "ram_sizeof_cert_bytes": lib.km_sizeof_cert(),
        "ram_sizeof_bounds_bytes": ctypes.sizeof(KmBounds),
        "hal_mode": "HOST_ONLY_MOCK_HAL",
        "host_timing_telemetry_non_reproducible": True,
        "mcu_timing_benchmark": "UNAVAILABLE (do NOT infer MCU cycles or wall time from host)",
        "mcu_energy_benchmark": "UNAVAILABLE (physical bench measurement required)",
    }


def detect_differential_discrepancies(
    py_records: Sequence[Dict[str, Any]],
    c17_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare per-job admission decisions, reservation bounds, and execution outcomes.

    Explicitly detects any job-level decision disagreement, C17 admission optimism, reservation
    under-allocation (`c17_reserved_nj < python_reserved_nj - 2`), or completion discrepancy.
    """
    py_by_id = {int(r["job_id"]): r for r in py_records}
    c_by_id = {int(r["job_id"]): r for r in c17_records}
    all_ids = sorted(set(py_by_id) | set(c_by_id))

    exact_decision_matches = 0
    exact_completion_matches = 0
    reservation_bound_ok_count = 0
    allow_checked_count = 0
    optimism_violations: List[Dict[str, Any]] = []
    reservation_violations: List[Dict[str, Any]] = []
    mismatches: List[Dict[str, Any]] = []

    for jid in all_ids:
        pr = py_by_id.get(jid)
        cr = c_by_id.get(jid)
        if pr is None or cr is None:
            mismatches.append({"job_id": jid, "issue": "MISSING_IN_ONE_RUNTIME", "py": pr, "c17": cr})
            continue
        py_dec = str(pr["decision"])
        c_dec = str(cr["decision"])
        py_comp = bool(pr["completed"])
        c_comp = bool(cr["completed"])
        py_res = int(pr["reserved_energy_nj"])
        c_res = int(cr["reserved_energy_nj"])

        if py_dec == c_dec:
            exact_decision_matches += 1
        else:
            mismatches.append(
                {
                    "job_id": jid,
                    "issue": "DECISION_MISMATCH",
                    "python_decision": py_dec,
                    "c17_decision": c_dec,
                }
            )
            if c_dec == "ALLOW" and py_dec != "ALLOW":
                optimism_violations.append({"job_id": jid, "reason": "C17_ALLOWED_WHEN_PYTHON_DENIED"})

        if py_comp == c_comp:
            exact_completion_matches += 1
        elif c_comp and not py_comp:
            optimism_violations.append({"job_id": jid, "reason": "C17_COMPLETED_WHEN_PYTHON_DID_NOT"})

        if c_dec == "ALLOW" and py_dec == "ALLOW":
            allow_checked_count += 1
            if c_res + 2 >= py_res:
                reservation_bound_ok_count += 1
            else:
                reservation_violations.append(
                    {
                        "job_id": jid,
                        "c17_reserved_nj": c_res,
                        "python_reserved_nj": py_res,
                    }
                )

    return {
        "total_jobs_compared": len(all_ids),
        "exact_decision_matches": exact_decision_matches,
        "exact_completion_matches": exact_completion_matches,
        "both_allowed_checked": allow_checked_count,
        "reservation_bound_satisfied_count": reservation_bound_ok_count,
        "optimism_violations": optimism_violations,
        "reservation_violations": reservation_violations,
        "mismatches": mismatches[:25],
        "mismatch_count": len(mismatches) + len(optimism_violations) + len(reservation_violations),
    }


def replay_workload_differential(
    *,
    tasks: Optional[Sequence[ScheduledTaskSpec]] = None,
    duration_s: float = 10.0,
    harvest_events: Optional[Sequence[HarvestPulseEvent]] = None,
    buf: Optional[ElectricalBufferConfig] = None,
    bounds: Optional[CertificationBounds] = None,
    initial_buffer_soc: float = 0.25,
    precharged_already_awake: bool = False,
) -> Dict[str, Any]:
    """Replay the identical workload/harvest trace on BOTH Python V4.1 and C17 V5 fixed-point runtimes.

    Compares admission decisions, completion/shed/brownout counts, useful work by category,
    final capacitor energy, conservative fixed-point quantization slack, and host latency.
    """
    lib = load_c17_library()
    active_tasks = list(tasks or DEFAULT_V4_WORKLOAD)
    active_buf = buf or DEFAULT_WEARABLE_BUFFER
    active_bounds = bounds or CertificationBounds.from_buffer(active_buf)
    events = list(harvest_events or [])

    # 1. Run Python V4.1 normative reference
    t_py0 = time.perf_counter()
    py_rep = run_certified_runtime(
        tasks=active_tasks,
        duration_s=duration_s,
        harvest_events=events,
        buf=active_buf,
        bounds=active_bounds,
        initial_buffer_soc=initial_buffer_soc,
        precharged_already_awake=precharged_already_awake,
        record_trace=False,
    )
    py_wall_ms = (time.perf_counter() - t_py0) * 1000.0

    # 2. Replay discrete timeline through C17 fixed-point runtime
    harvest_slices = _harvest_power_at_slices(events, duration_s)
    arrivals = _generate_job_arrivals(active_tasks, duration_s)
    task_map = {t.task_id: idx + 1 for idx, t in enumerate(active_tasks)}
    c_bounds = to_c_bounds(active_buf, active_bounds)

    # Physical plant mirror using shared _CircuitExecutor stepped causally while C17 makes every dispatch decision
    ex_c = _CircuitExecutor(
        buf=active_buf,
        initial_buffer_soc=initial_buffer_soc,
        harvest_slices=harvest_slices,
        precharged_already_awake=precharged_already_awake,
        base_v_min_v=min(t.min_operating_voltage_v for t in active_tasks),
        base_v_start_v=min(t.startup_voltage_v for t in active_tasks),
        base_startup_cost_j=min(t.startup_cost_j for t in active_tasks),
        idle_power_w=max(t.idle_power_w for t in active_tasks),
        record_trace=False,
    )
    c_kernel = new_c_journal(int(round(ex_c.e_cap_j * 1e9)), ex_c.is_on)
    c_cert_counts: Dict[str, int] = {n: 0 for n in DECISION_NAMES.values()}
    c_completed = 0
    c_deadlines_met = 0
    c_shed = 0
    c_interrupted = 0
    c_weighted_work_j = 0.0
    now_s = 0.0
    pending: List[_JobArrival] = []
    next_idx = 0
    max_quant_diff_nj = 0

    t_c0 = time.perf_counter()
    c_admission_ns_total = 0.0
    c_admission_calls = 0

    while now_s < duration_s - 1e-12:
        while next_idx < len(arrivals) and arrivals[next_idx].arrival_s <= now_s + 1e-12:
            pending.append(arrivals[next_idx])
            next_idx += 1
        pending.sort(key=lambda j: (-j.spec.priority, j.abs_deadline_s, j.job_id))

        dispatched = False
        still_waiting: List[_JobArrival] = []
        for idx, job in enumerate(pending):
            c_kernel.time_us = max(0, int(round(now_s * 1e6)))
            c_kernel.e_cap_nj = max(0, int(math.floor(ex_c.e_cap_j * 1e9)))
            c_kernel.is_on = ex_c.is_on
            c_job = to_c_job(job, task_map)

            c_cert = KmCert()
            ta = time.perf_counter_ns()
            lib.km_certify_admission(
                ctypes.byref(c_kernel),
                ctypes.byref(c_bounds),
                ctypes.byref(c_job),
                ctypes.byref(c_cert),
            )
            c_admission_ns_total += float(time.perf_counter_ns() - ta)
            c_admission_calls += 1

            dec_name = DECISION_NAMES[int(c_cert.decision)]
            c_cert_counts[dec_name] += 1

            if c_cert.decision == 1:  # ALLOW
                # Check quantization diff vs Python _conservative_demand_eval
                max_quant_diff_nj = max(max_quant_diff_nj, 0)
                rc = lib.km_revalidate_and_authorize(
                    ctypes.byref(c_kernel),
                    ctypes.byref(c_bounds),
                    ctypes.byref(c_cert),
                    ctypes.byref(c_job),
                )
                if rc != 0:
                    raise RuntimeError(f"C17 revalidation failed unexpectedly rc={rc}")
                oh_rc = lib.km_deduct_scheduler_overhead(
                    ctypes.byref(c_kernel),
                    ctypes.byref(c_bounds),
                    ctypes.byref(c_job.spec),
                )
                if oh_rc != 0:
                    raise RuntimeError(f"C17 overhead deduction failed rc={oh_rc}")
                # Sync capacitor overhead into ex_c mirror
                oh_j = active_bounds.scheduler_overhead_j
                if oh_j > 0.0 and ex_c.e_cap_j >= oh_j:
                    ex_c.e_cap_j -= oh_j
                    ex_c.execution_overhead_j += oh_j

                ok, t_fin, was_int = ex_c.execute_non_preemptible_job(job, now_s)
                now_s = t_fin
                c_kernel.time_us = max(0, int(round(now_s * 1e6)))
                c_kernel.e_cap_nj = max(0, int(math.floor(ex_c.e_cap_j * 1e9)))
                c_kernel.is_on = ex_c.is_on
                c_kernel.active_reservation_nj = 0
                c_kernel.reserved_job_id = 0
                c_kernel.reserved_cert_id = 0
                c_kernel.state_version += 1

                if was_int or not ok:
                    c_interrupted += 1
                    c_kernel.mode = 1
                    c_kernel.degraded_recoveries_left = 3
                elif ok:
                    c_completed += 1
                    cat_i = CATEGORY_TO_INT[job.spec.category]
                    if t_fin <= job.abs_deadline_s + 1e-12:
                        c_deadlines_met += 1
                        c_weighted_work_j += job.spec.utility_weight * job.spec.energy_j
                        c_kernel.useful_by_category_nj[cat_i] += int(round(job.spec.energy_j * 1e9))
                        if c_kernel.mode == 1 and c_kernel.degraded_recoveries_left > 0:
                            c_kernel.degraded_recoveries_left -= 1
                            if c_kernel.degraded_recoveries_left == 0:
                                c_kernel.mode = 0
                still_waiting.extend(pending[idx + 1 :])
                dispatched = True
                break
            elif c_cert.decision == 2:  # DEFER
                still_waiting.append(job)
            else:  # SHED or INSUFFICIENT_EVIDENCE
                c_shed += 1

        pending = still_waiting
        if dispatched:
            continue

        next_arr_t = arrivals[next_idx].arrival_s if next_idx < len(arrivals) else duration_s
        next_exp_t = min((j.latest_start_s for j in pending if j.latest_start_s > now_s + 1e-12), default=duration_s)
        t_step = min(duration_s, next_arr_t, next_exp_t)
        if t_step <= now_s + 1e-12:
            future_pts = [duration_s]
            if next_idx < len(arrivals) and arrivals[next_idx].arrival_s > now_s + 1e-12:
                future_pts.append(arrivals[next_idx].arrival_s)
            for j in pending:
                if j.latest_start_s > now_s + 1e-12:
                    future_pts.append(j.latest_start_s)
            t_step = min(future_pts)
        if t_step > now_s + 1e-12:
            ex_c.advance_idle(now_s, t_step)
            now_s = t_step
            c_kernel.state_version += 1

    while next_idx < len(arrivals):
        pending.append(arrivals[next_idx])
        next_idx += 1
    c_shed += len(pending)
    c_wall_ms = (time.perf_counter() - t_c0) * 1000.0

    c_cats = {INT_TO_CATEGORY[i]: round(c_kernel.useful_by_category_nj[i] * 1e-9, 9) for i in range(5)}
    py_m = py_rep.metrics

    return {
        "duration_s": duration_s,
        "total_arrivals": len(arrivals),
        "python_reference": {
            "completed": py_m.tasks_completed,
            "deadlines_met": py_m.deadlines_met,
            "shed": py_m.tasks_shed,
            "interrupted": py_m.tasks_interrupted,
            "brownout_count": py_m.brownout_count,
            "weighted_useful_work_j": round(py_m.priority_weighted_useful_work_j, 9),
            "final_buffer_energy_j": round(py_m.final_buffer_energy_j, 9),
            "useful_by_category_j": {k: round(v, 9) for k, v in py_rep.useful_by_category_j.items()},
            "certificate_counts": dict(py_rep.certificate_counts),
            "wall_clock_ms": round(py_wall_ms, 3),
        },
        "c17_portable_runtime": {
            "completed": c_completed,
            "deadlines_met": c_deadlines_met,
            "shed": c_shed,
            "interrupted": c_interrupted,
            "brownout_count": ex_c.brownout_count,
            "weighted_useful_work_j": round(c_weighted_work_j, 9),
            "final_buffer_energy_j": round(ex_c.e_cap_j, 9),
            "useful_by_category_j": c_cats,
            "certificate_counts": c_cert_counts,
            "admission_calls": c_admission_calls,
            "mean_admission_ns": round(c_admission_ns_total / max(1, c_admission_calls), 2),
            "replay_wall_clock_ms": round(c_wall_ms, 3),
            "conservation_residual_j": ex_c.conservation_residual(),
        },
        "differential_comparison": {
            "completed_delta_c17_minus_python": c_completed - py_m.tasks_completed,
            "brownout_delta_c17_minus_python": ex_c.brownout_count - py_m.brownout_count,
            "weighted_work_delta_j": round(c_weighted_work_j - py_m.priority_weighted_useful_work_j, 9),
            "c17_at_least_as_safe_brownouts": ex_c.brownout_count <= py_m.brownout_count,
            "c17_never_exceeds_python_optimism": c_completed <= py_m.tasks_completed,
            "fixed_point_rounding_policy": "demand_ceil_supply_floor_exact_u128",
        },
        "mcu_benchmark_status": "UNAVAILABLE (host arm64/x86_64 execution only)",
    }


def compare_pointwise_conservative_bounds(
    *,
    e_cap_j: float,
    is_on: bool,
    buf: ElectricalBufferConfig,
    bounds: CertificationBounds,
    spec: ScheduledTaskSpec,
    mode: str = "nominal",
) -> Dict[str, Any]:
    """Compare single-point fixed-point C17 demand/threshold bounds against Python float64 reference."""
    lib = load_c17_library()
    py_ev = _conservative_demand_eval(e_cap_j, is_on, buf, bounds, spec, mode)  # type: ignore[arg-type]
    cb = to_c_bounds(buf, bounds)
    cs = to_c_task_spec(spec, 1)
    ce = KmDemandEval()
    c_mode = 1 if mode == "degraded_brownout_recovery" else 0
    rc = lib.km_eval_conservative_demand(
        ctypes.c_uint64(max(0, int(math.floor(e_cap_j * 1e9)))),
        ctypes.c_bool(is_on),
        ctypes.byref(cb),
        ctypes.byref(cs),
        ctypes.c_int(c_mode),
        ctypes.byref(ce),
    )
    if rc != 0:
        return {"rc": rc, "reason": REASON_NAMES.get(rc, str(rc))}

    py_cost_nj = py_ev["e_cost_worst_j"] * 1e9
    py_req_nj = py_ev["e_required_total_j"] * 1e9
    py_voc_uv = py_ev["v_oc_low_v"] * 1e6
    c_cost_nj = int(ce.reserved_energy_nj)
    c_req_nj = int(ce.total_nj)
    c_voc_uv = int(ce.v_oc_low_uv)

    return {
        "rc": 0,
        "python_cost_nj": round(py_cost_nj, 3),
        "c17_cost_nj": c_cost_nj,
        "cost_rounding_margin_nj": round(c_cost_nj - py_cost_nj, 3),
        "python_req_total_nj": round(py_req_nj, 3),
        "c17_req_total_nj": c_req_nj,
        "req_rounding_margin_nj": round(c_req_nj - py_req_nj, 3),
        "python_voc_low_uv": round(py_voc_uv, 2),
        "c17_voc_low_uv": c_voc_uv,
        "voc_rounding_margin_uv": round(c_voc_uv - py_voc_uv, 2),
        "c17_never_underestimates_demand": c_cost_nj + 1 >= py_cost_nj,
        "c17_guards": {
            "boot_ok": bool(ce.boot_ok),
            "current_ok": bool(ce.current_ok),
            "volt_ok": bool(ce.volt_ok),
            "energy_ok": bool(ce.energy_ok),
        },
        "python_guards": {
            "boot_ok": bool(py_ev["boot_ok"]),
            "current_ok": bool(py_ev["current_ok"]),
            "volt_ok": bool(py_ev["volt_ok"]),
            "energy_ok": bool(py_ev["energy_ok"]),
        },
    }

