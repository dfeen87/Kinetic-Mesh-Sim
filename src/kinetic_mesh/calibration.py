"""Calibration-Aware Inverse Design, Identifiability & Held-Out Validation Engine (V4).

Translates experimental or synthetic datasets into admissible parameter sets Theta_adm
rather than assuming a single fitted point estimate is uniquely correct.

Capabilities:
- Strict versioned schemas (`v4.calibration.1.0`) validating units, finite values, time
  alignment, conservation laws (never over-unity), equipment limits, and provenance
  (`synthetic_exact`, `synthetic_noisy`, vs `measured_bench`).
- Constrained nonlinear least-squares point fitting paired with Jacobian SVD identifiability
  diagnostics, collinearity detection, nullspace sampling for non-identifiable equivalent fits,
  and parameter-bounded admissible intervals.
- Strict separation of calibration (`split='calibration'`) vs held-out validation
  (`split='validation'`), reporting prediction intervals, out-of-domain flags, and
  coverage without silent validation tuning.
- Prospective experiment ranking (`rank_prospective_experiments`) maximizing Expected
  Reduction in Decision Uncertainty across decision-relevant wearable power margins.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

from kinetic_mesh.layers.triboelectric import MOISTURE_ATTENUATION_COEFF

SCHEMA_VERSION = "v4.calibration.1.0"
DataSourceType = Literal["synthetic_exact", "synthetic_noisy", "measured_bench"]
SplitType = Literal["calibration", "validation"]


class CalibrationDataError(ValueError):
    """Raised on invalid, contradictory, unaligned, out-of-limit, or mislabeled dataset inputs."""


PARAM_NAMES: Tuple[str, ...] = (
    "teng_conv_eff",
    "moisture_coeff",
    "piezo_conv_eff",
    "bus_ohm_per_m",
    "esr_ohm",
    "regulator_eff",
    "encap_wash_decay",
)

PARAM_BOUNDS: Mapping[str, Tuple[float, float]] = {
    "teng_conv_eff": (0.010, 0.120),
    "moisture_coeff": (0.80, 6.00),
    "piezo_conv_eff": (0.012, 0.090),
    "bus_ohm_per_m": (1.50, 25.00),
    "esr_ohm": (0.20, 20.00),
    "regulator_eff": (0.65, 0.98),
    "encap_wash_decay": (0.001, 0.030),
}

DEFAULT_EQUIPMENT_LIMITS: Dict[str, Tuple[float, float]] = {
    "temperature_c": (-10.0, 65.0),
    "humidity_rh": (0.0, 1.0),
    "sweat_level": (0.0, 1.0),
    "voltage_v": (0.0, 25.0),
    "current_a": (0.0, 2.0),
}


@dataclass(frozen=True)
class CalibratedParameterVector:
    """Physically admissible parameter tuple inside bounded parameter domain."""

    teng_conv_eff: float = 0.045
    moisture_coeff: float = 2.80
    piezo_conv_eff: float = 0.040
    bus_ohm_per_m: float = 4.50
    esr_ohm: float = 2.50
    regulator_eff: float = 0.88
    encap_wash_decay: float = 0.0085

    def to_array(self) -> np.ndarray:
        return np.array([getattr(self, k) for k in PARAM_NAMES], dtype=np.float64)

    @classmethod
    def from_array(cls, arr: Sequence[float]) -> "CalibratedParameterVector":
        return cls(**{k: float(v) for k, v in zip(PARAM_NAMES, arr)})


@dataclass(frozen=True)
class DatasetProvenance:
    """Instrument provenance, synthetic vs bench labeling, and measurement limits."""

    data_source_type: DataSourceType
    instrument_id: str
    calibration_date_iso: str
    operator_or_generator: str
    sampling_rate_hz: float
    equipment_limits: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_EQUIPMENT_LIMITS)
    )
    is_synthetic_fixture: Optional[bool] = None
    notes: str = ""

    def __post_init__(self) -> None:
        if self.data_source_type not in ("synthetic_exact", "synthetic_noisy", "measured_bench"):
            raise CalibrationDataError(f"Unsupported data_source_type: {self.data_source_type}")
        if not self.instrument_id.strip() or not self.calibration_date_iso.strip():
            raise CalibrationDataError("instrument_id and calibration_date_iso must be non-empty")
        if not math.isfinite(self.sampling_rate_hz) or self.sampling_rate_hz <= 0.0:
            raise CalibrationDataError("sampling_rate_hz must be positive and finite")
        is_syn = self.data_source_type in ("synthetic_exact", "synthetic_noisy")
        if self.is_synthetic_fixture is not None and self.is_synthetic_fixture and self.data_source_type == "measured_bench":
            raise CalibrationDataError(
                "CONTRADICTORY_PROVENANCE: synthetic fixture cannot claim data_source_type='measured_bench'"
            )
        if self.is_synthetic_fixture is False and is_syn:
            raise CalibrationDataError(
                "CONTRADICTORY_PROVENANCE: synthetic data_source_type requires is_synthetic_fixture=True"
            )
        if self.is_synthetic_fixture is None:
            object.__setattr__(self, "is_synthetic_fixture", is_syn)


@dataclass(frozen=True)
class HarvesterPulseRecord:
    """Validated harvester mechanical-to-electrical observation row."""

    record_id: str
    split: SplitType
    time_s: float
    duration_s: float
    mech_force_n: float
    displacement_m: float
    mech_input_energy_j: float
    teng_mech_share_j: float
    piezo_mech_share_j: float
    temperature_c: float
    humidity_rh: float
    sweat_level: float
    encapsulation_base: float
    wash_cycles: int
    flex_cycles: int
    impact_cycles: int
    harvested_teng_j: float
    harvested_piezo_j: float
    bus_delivered_j: float
    uncertainty_j: float
    bus_length_m: float = 1.15
    load_impedance_ohm: float = 180.0
    unit_energy: str = "J"
    unit_force: str = "N"
    unit_displacement: str = "m"

    def __post_init__(self) -> None:
        if self.split not in ("calibration", "validation"):
            raise CalibrationDataError(f"Invalid dataset split '{self.split}'")
        if self.unit_energy != "J" or self.unit_force != "N" or self.unit_displacement != "m":
            raise CalibrationDataError(
                f"Invalid SI units ({self.unit_energy}, {self.unit_force}, {self.unit_displacement}); expected (J, N, m)"
            )
        nums = (
            self.time_s,
            self.duration_s,
            self.mech_force_n,
            self.displacement_m,
            self.mech_input_energy_j,
            self.teng_mech_share_j,
            self.piezo_mech_share_j,
            self.temperature_c,
            self.humidity_rh,
            self.sweat_level,
            self.encapsulation_base,
            self.harvested_teng_j,
            self.harvested_piezo_j,
            self.bus_delivered_j,
            self.uncertainty_j,
            self.bus_length_m,
        )
        if not all(math.isfinite(x) for x in nums):
            raise CalibrationDataError(f"Non-finite numeric value in HarvesterPulseRecord '{self.record_id}'")
        if self.time_s < 0.0 or self.duration_s <= 0.0:
            raise CalibrationDataError("time_s must be >= 0 and duration_s > 0")
        if self.mech_force_n < 0.0 or self.displacement_m < 0.0 or self.mech_input_energy_j < 0.0:
            raise CalibrationDataError("Negative mechanical input quantities are physically invalid")
        if self.teng_mech_share_j < 0.0 or self.piezo_mech_share_j < 0.0:
            raise CalibrationDataError("Negative partitioned mechanical shares are invalid")
        if self.teng_mech_share_j + self.piezo_mech_share_j > self.mech_input_energy_j + 1e-10:
            raise CalibrationDataError(
                f"Contradictory mechanical partition in '{self.record_id}': shares exceed total mech_input_energy_j"
            )
        if not (0.0 <= self.humidity_rh <= 1.0) or not (0.0 <= self.sweat_level <= 1.0):
            raise CalibrationDataError("humidity_rh and sweat_level must lie in [0.0, 1.0]")
        if not (0.0 <= self.encapsulation_base <= 1.0):
            raise CalibrationDataError("encapsulation_base must lie in [0.0, 1.0]")
        if self.wash_cycles < 0 or self.flex_cycles < 0 or self.impact_cycles < 0:
            raise CalibrationDataError("Exposure cycle counters must be non-negative")
        if self.harvested_teng_j < 0.0 or self.harvested_piezo_j < 0.0 or self.bus_delivered_j < 0.0:
            raise CalibrationDataError("Harvested/routed electrical energies cannot be negative")
        if self.uncertainty_j <= 0.0:
            raise CalibrationDataError("Measurement uncertainty_j must be strictly positive")
        # Physical energy conservation guard (reject contradictory over-unity rows)
        if self.harvested_teng_j > self.teng_mech_share_j + 1e-10:
            raise CalibrationDataError(
                f"Contradictory over-unity TENG observation in '{self.record_id}': "
                f"{self.harvested_teng_j} J > {self.teng_mech_share_j} J"
            )
        if self.harvested_piezo_j > self.piezo_mech_share_j + 1e-10:
            raise CalibrationDataError(
                f"Contradictory over-unity Piezo observation in '{self.record_id}': "
                f"{self.harvested_piezo_j} J > {self.piezo_mech_share_j} J"
            )
        if self.bus_delivered_j > (self.harvested_teng_j + self.harvested_piezo_j) + 1e-10:
            raise CalibrationDataError(
                f"Contradictory over-unity bus observation in '{self.record_id}': delivered > harvested"
            )


@dataclass(frozen=True)
class StoragePmicObservationRecord:
    """Validated capacitive buffer, terminal voltage sag, current, and PMIC efficiency record."""

    record_id: str
    split: SplitType
    time_s: float
    capacitance_f: float
    v_oc_v: float
    load_power_mw: float
    burst_duration_s: float
    measured_v_term_v: float
    measured_current_ma: float
    measured_reg_efficiency: float
    observed_burst_success: bool
    uncertainty_v: float
    uncertainty_eff: float

    def __post_init__(self) -> None:
        if self.split not in ("calibration", "validation"):
            raise CalibrationDataError(f"Invalid split '{self.split}'")
        vals = (
            self.time_s,
            self.capacitance_f,
            self.v_oc_v,
            self.load_power_mw,
            self.burst_duration_s,
            self.measured_v_term_v,
            self.measured_current_ma,
            self.measured_reg_efficiency,
            self.uncertainty_v,
            self.uncertainty_eff,
        )
        if not all(math.isfinite(x) for x in vals):
            raise CalibrationDataError(f"Non-finite field in StoragePmicObservationRecord '{self.record_id}'")
        if self.time_s < 0.0 or self.capacitance_f <= 0.0 or self.burst_duration_s <= 0.0:
            raise CalibrationDataError("time_s >= 0, capacitance_f > 0, burst_duration_s > 0 required")
        if self.v_oc_v < 0.0 or self.measured_v_term_v < 0.0 or self.measured_current_ma < 0.0 or self.load_power_mw < 0.0:
            raise CalibrationDataError("Voltage, current, and load power must be non-negative")
        if not (0.0 < self.measured_reg_efficiency <= 1.0):
            raise CalibrationDataError(f"Regulator efficiency out of (0, 1]: {self.measured_reg_efficiency}")
        if self.measured_v_term_v > self.v_oc_v + 4.0 * self.uncertainty_v + 1e-6:
            raise CalibrationDataError(
                f"Contradictory storage discharge observation '{self.record_id}': V_term={self.measured_v_term_v} V > V_oc={self.v_oc_v} V"
            )
        if self.uncertainty_v <= 0.0 or self.uncertainty_eff <= 0.0:
            raise CalibrationDataError("Storage measurement uncertainties must be positive")


@dataclass(frozen=True)
class DegradationObservationRecord:
    """Validated environmental wash/sweat/flex/impact degradation observation row."""

    record_id: str
    split: SplitType
    cycle_index: int
    wash_cycles: int
    sweat_hours: float
    flex_cycles: int
    impact_cycles: int
    observed_encap_retention: float
    uncertainty_retention: float

    def __post_init__(self) -> None:
        if self.split not in ("calibration", "validation"):
            raise CalibrationDataError(f"Invalid split '{self.split}'")
        if self.cycle_index < 0 or self.wash_cycles < 0 or self.flex_cycles < 0 or self.impact_cycles < 0:
            raise CalibrationDataError("Exposure counters must be non-negative")
        if not math.isfinite(self.sweat_hours) or self.sweat_hours < 0.0:
            raise CalibrationDataError("sweat_hours must be finite and >= 0")
        if not math.isfinite(self.observed_encap_retention) or not (0.0 <= self.observed_encap_retention <= 1.25):
            raise CalibrationDataError("observed_encap_retention out of valid range [0, 1.25]")
        if not math.isfinite(self.uncertainty_retention) or self.uncertainty_retention <= 0.0:
            raise CalibrationDataError("uncertainty_retention must be finite and positive")


@dataclass(frozen=True)
class ExperimentalDataset:
    """Complete versioned dataset bundle validated cleanly before calibration or inference."""

    dataset_id: str
    provenance: DatasetProvenance
    harvester_records: List[HarvesterPulseRecord]
    storage_pmic_records: List[StoragePmicObservationRecord]
    degradation_records: List[DegradationObservationRecord]
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise CalibrationDataError(
                f"Unsupported dataset schema_version '{self.schema_version}'; expected '{SCHEMA_VERSION}'"
            )
        self.validate()

    def validate(self) -> None:
        """Enforce equipment limits, monotonic per-split timestamps, and non-empty calibration split."""
        lims = self.provenance.equipment_limits
        for rec in self.harvester_records:
            if "temperature_c" in lims:
                t_lo, t_hi = lims["temperature_c"]
                if not (t_lo <= rec.temperature_c <= t_hi):
                    raise CalibrationDataError(
                        f"Record '{rec.record_id}' temperature {rec.temperature_c} C outside limits [{t_lo}, {t_hi}]"
                    )
            if "humidity_rh" in lims:
                h_lo, h_hi = lims["humidity_rh"]
                if not (h_lo <= rec.humidity_rh <= h_hi):
                    raise CalibrationDataError(f"Record '{rec.record_id}' humidity outside equipment limits")

        for srec in self.storage_pmic_records:
            if "voltage_v" in lims:
                v_lo, v_hi = lims["voltage_v"]
                if not (v_lo <= srec.v_oc_v <= v_hi):
                    raise CalibrationDataError(f"Storage record '{srec.record_id}' voltage exceeds equipment limits")

        for split_name in ("calibration", "validation"):
            h_times = [r.time_s for r in self.harvester_records if r.split == split_name]
            if any(b < a - 1e-12 for a, b in zip(h_times[:-1], h_times[1:])):
                raise CalibrationDataError(f"Non-monotonic timestamps in harvester split='{split_name}'")
            s_times = [r.time_s for r in self.storage_pmic_records if r.split == split_name]
            if any(b < a - 1e-12 for a, b in zip(s_times[:-1], s_times[1:])):
                raise CalibrationDataError(f"Non-monotonic timestamps in storage split='{split_name}'")
            d_cycs = [r.cycle_index for r in self.degradation_records if r.split == split_name]
            if any(b < a for a, b in zip(d_cycs[:-1], d_cycs[1:])):
                raise CalibrationDataError(f"Non-monotonic cycle_index in degradation split='{split_name}'")

        n_cal = sum(1 for r in self.harvester_records if r.split == "calibration")
        if n_cal == 0:
            raise CalibrationDataError("Dataset must contain at least one calibration harvester record")


def _predict_single_harvester(theta: CalibratedParameterVector, rec: HarvesterPulseRecord) -> Tuple[float, float, float]:
    """Forward physical prediction matching Kinetic-Mesh layers 2 & 3."""
    h_encap = max(0.15, math.exp(-theta.encap_wash_decay * rec.wash_cycles))
    eff_encap = min(1.0, max(0.05, rec.encapsulation_base * h_encap))
    raw_m = 0.45 * rec.humidity_rh + 0.55 * rec.sweat_level
    moist_factor = math.exp(-theta.moisture_coeff * raw_m * (1.0 - eff_encap))
    wash_ret = max(0.65, 1.0 - 0.0025 * rec.wash_cycles)

    pred_teng_j = rec.teng_mech_share_j * theta.teng_conv_eff * moist_factor * wash_ret
    pred_piezo_j = rec.piezo_mech_share_j * theta.piezo_conv_eff
    # Distributed dual bus (suit transfer of TENG + part piezo)
    single_ohm = theta.bus_ohm_per_m * rec.bus_length_m * (1.0 + 0.018 * rec.wash_cycles + 0.022 * (rec.flex_cycles / 10_000.0))
    eff_bus_ohm = 0.5 * single_ohm
    ohm_eff = rec.load_impedance_ohm / (rec.load_impedance_ohm + eff_bus_ohm)
    # Approximate rect & coupler path
    pred_bus_j = (pred_teng_j * 0.72 + pred_piezo_j * 0.16) * ohm_eff * 0.98 * 0.96 + pred_piezo_j * 0.64 * 0.97
    return pred_teng_j, pred_piezo_j, pred_bus_j


def _predict_single_storage(theta: CalibratedParameterVector, rec: StoragePmicObservationRecord) -> Tuple[float, float, float]:
    """Forward circuit prediction matching V2.2 rationalized ESR + regulator physics."""
    p_load_w = rec.load_power_mw * 1e-3
    p_term_w = p_load_w / theta.regulator_eff
    v_oc = rec.v_oc_v
    disc = (v_oc ** 2) - 4.0 * theta.esr_ohm * p_term_w
    if disc < 0.0 or v_oc <= 0.0:
        return 0.0, 0.0, theta.regulator_eff
    cur_a = (2.0 * p_term_w) / (v_oc + math.sqrt(disc))
    v_term = max(0.0, v_oc - cur_a * theta.esr_ohm)
    return v_term, cur_a * 1000.0, theta.regulator_eff


def _predict_single_degradation(theta: CalibratedParameterVector, rec: DegradationObservationRecord) -> float:
    return max(0.15, math.exp(-theta.encap_wash_decay * rec.wash_cycles - 0.0008 * rec.sweat_hours))


def _calibration_residuals(arr: np.ndarray, dataset: ExperimentalDataset) -> np.ndarray:
    """Compute sigma-normalized residual vector over `split='calibration'` ONLY."""
    th = CalibratedParameterVector.from_array(arr)
    res: List[float] = []
    for rec in dataset.harvester_records:
        if rec.split != "calibration":
            continue
        p_teng, p_piezo, p_bus = _predict_single_harvester(th, rec)
        sig = rec.uncertainty_j
        res.append((p_teng - rec.harvested_teng_j) / sig)
        res.append((p_piezo - rec.harvested_piezo_j) / sig)
        res.append((p_bus - rec.bus_delivered_j) / max(sig, 1e-5))
    for srec in dataset.storage_pmic_records:
        if srec.split != "calibration":
            continue
        v_t, _, eff = _predict_single_storage(th, srec)
        res.append((v_t - srec.measured_v_term_v) / srec.uncertainty_v)
        res.append((eff - srec.measured_reg_efficiency) / srec.uncertainty_eff)
    for drec in dataset.degradation_records:
        if drec.split != "calibration":
            continue
        p_ret = _predict_single_degradation(th, drec)
        res.append((p_ret - drec.observed_encap_retention) / drec.uncertainty_retention)
    return np.asarray(res, dtype=np.float64)


def _hash_dataset_split(dataset: ExperimentalDataset, split: SplitType) -> str:
    """Compute canonical SHA-256 digest of ALL records & uncertainties in one split cleanly."""
    h_rows = [asdict(r) for r in dataset.harvester_records if r.split == split]
    s_rows = [asdict(r) for r in dataset.storage_pmic_records if r.split == split]
    d_rows = [asdict(r) for r in dataset.degradation_records if r.split == split]
    payload = {
        "schema_version": dataset.schema_version,
        "dataset_id": dataset.dataset_id,
        "provenance": asdict(dataset.provenance),
        "split": split,
        "harvester_records": sorted(h_rows, key=lambda x: x["record_id"]),
        "storage_pmic_records": sorted(s_rows, key=lambda x: x["record_id"]),
        "degradation_records": sorted(d_rows, key=lambda x: x["record_id"]),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AdmissibleParameterSet:
    """Bounded sampled parameter set Theta_adm plus identifiability, solver status, and scope warnings."""

    config_hash: str
    dataset_id: str
    data_source_type: DataSourceType
    seed: int
    nominal_fit: CalibratedParameterVector
    parameter_intervals: Dict[str, Dict[str, Any]]  # min, nominal, max, identifiability
    admissible_vectors: List[CalibratedParameterVector]
    jacobian_condition_number: float
    effective_rank: int
    total_parameters: int
    singular_values: List[float]
    correlated_pairs: List[Dict[str, Any]]
    non_identifiable_parameters: List[str]
    sensitivity_norms: Dict[str, float]
    calibration_residuals_rms_sigma: float
    calibration_domain: Dict[str, Tuple[float, float]]
    equivalent_fit_examples: List[Dict[str, Any]]
    sufficiency_status: Literal["SUFFICIENT_FOR_BOUNDED_INFERENCE", "INSUFFICIENT_EVIDENCE"]
    notes: List[str]
    calibration_data_hash: str = ""
    solver_success: bool = True
    solver_status_code: int = 0
    solver_message: str = ""
    nominal_max_z_sigma: float = 0.0
    nominal_mean_chi2: float = 0.0
    accepted_candidate_count: int = 0
    rejected_candidate_count: int = 0
    full_set_bounds_certified: bool = False
    extrema_scope_note: str = (
        "Sampled parameter extrema [min, max] from finite accepted candidates; "
        "NOT certified full continuous-set bounds."
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "calibration_data_hash": self.calibration_data_hash,
            "dataset_id": self.dataset_id,
            "data_source_type": self.data_source_type,
            "seed": self.seed,
            "nominal_fit": asdict(self.nominal_fit),
            "parameter_intervals": dict(self.parameter_intervals),
            "admissible_count": len(self.admissible_vectors),
            "accepted_candidate_count": self.accepted_candidate_count,
            "rejected_candidate_count": self.rejected_candidate_count,
            "solver_success": self.solver_success,
            "solver_status_code": self.solver_status_code,
            "solver_message": self.solver_message,
            "nominal_max_z_sigma": self.nominal_max_z_sigma,
            "nominal_mean_chi2": self.nominal_mean_chi2,
            "jacobian_condition_number": self.jacobian_condition_number,
            "effective_rank": self.effective_rank,
            "total_parameters": self.total_parameters,
            "singular_values": list(self.singular_values),
            "correlated_pairs": list(self.correlated_pairs),
            "non_identifiable_parameters": list(self.non_identifiable_parameters),
            "sensitivity_norms": dict(self.sensitivity_norms),
            "calibration_residuals_rms_sigma": self.calibration_residuals_rms_sigma,
            "calibration_domain": {k: list(v) for k, v in self.calibration_domain.items()},
            "equivalent_fit_examples": list(self.equivalent_fit_examples),
            "sufficiency_status": self.sufficiency_status,
            "full_set_bounds_certified": self.full_set_bounds_certified,
            "extrema_scope_note": self.extrema_scope_note,
            "notes": list(self.notes),
        }


def calibrate_parameters(
    dataset: ExperimentalDataset,
    *,
    seed: int = 42,
    n_candidates: int = 600,
    acceptance_z_sigma: float = 3.2,
    max_chi2_multiplier: float = 2.4,
) -> AdmissibleParameterSet:
    """Infer sampled admissible parameter set strictly from `split='calibration'`; never fall back on rejection."""
    dataset.validate()
    cal_harv = [r for r in dataset.harvester_records if r.split == "calibration"]
    cal_stor = [r for r in dataset.storage_pmic_records if r.split == "calibration"]
    cal_deg = [r for r in dataset.degradation_records if r.split == "calibration"]

    lb = np.array([PARAM_BOUNDS[k][0] for k in PARAM_NAMES], dtype=np.float64)
    ub = np.array([PARAM_BOUNDS[k][1] for k in PARAM_NAMES], dtype=np.float64)
    x0_vec = CalibratedParameterVector()
    x0 = x0_vec.to_array()

    cal_data_hash = _hash_dataset_split(dataset, "calibration")
    solver_method = "trf"
    solver_tol = 1e-10
    cfg_hash = hashlib.sha256(
        json.dumps(
            {
                "calibration_data_hash": cal_data_hash,
                "param_bounds": {k: list(v) for k, v in PARAM_BOUNDS.items()},
                "initial_guess": asdict(x0_vec),
                "seed": seed,
                "n_candidates": n_candidates,
                "acceptance_z_sigma": acceptance_z_sigma,
                "max_chi2_multiplier": max_chi2_multiplier,
                "solver": {"method": solver_method, "xtol": solver_tol, "ftol": solver_tol},
            },
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()[:16]

    cal_domain: Dict[str, Tuple[float, float]] = {
        "humidity_rh": (
            (min(r.humidity_rh for r in cal_harv), max(r.humidity_rh for r in cal_harv)) if cal_harv else (0.0, 0.0)
        ),
        "sweat_level": (
            (min(r.sweat_level for r in cal_harv), max(r.sweat_level for r in cal_harv)) if cal_harv else (0.0, 0.0)
        ),
        "wash_cycles": (
            (float(min(r.wash_cycles for r in cal_harv)), float(max(r.wash_cycles for r in cal_harv)))
            if cal_harv
            else (0.0, 0.0)
        ),
        "load_power_mw": (
            (min(r.load_power_mw for r in cal_stor), max(r.load_power_mw for r in cal_stor)) if cal_stor else (0.0, 0.0)
        ),
    }

    if len(cal_harv) + len(cal_stor) + len(cal_deg) == 0:
        rej_ints = {
            p: {
                "min": None,
                "nominal": round(float(x0[i]), 6),
                "max": None,
                "prior_width_fraction": None,
                "identifiability": "rejected_insufficient_evidence",
            }
            for i, p in enumerate(PARAM_NAMES)
        }
        return AdmissibleParameterSet(
            config_hash=cfg_hash,
            calibration_data_hash=cal_data_hash,
            dataset_id=dataset.dataset_id,
            data_source_type=dataset.provenance.data_source_type,
            seed=seed,
            nominal_fit=x0_vec,
            parameter_intervals=rej_ints,
            admissible_vectors=[],
            jacobian_condition_number=1e9,
            effective_rank=0,
            total_parameters=len(PARAM_NAMES),
            singular_values=[],
            correlated_pairs=[],
            non_identifiable_parameters=list(PARAM_NAMES),
            sensitivity_norms={p: 0.0 for p in PARAM_NAMES},
            calibration_residuals_rms_sigma=0.0,
            calibration_domain=cal_domain,
            equivalent_fit_examples=[],
            sufficiency_status="INSUFFICIENT_EVIDENCE",
            solver_success=False,
            solver_status_code=-1,
            solver_message="empty_calibration_split",
            nominal_max_z_sigma=0.0,
            nominal_mean_chi2=0.0,
            accepted_candidate_count=0,
            rejected_candidate_count=0,
            notes=["Rejected cleanly: empty calibration split."],
        )

    opt_res = least_squares(
        _calibration_residuals,
        x0,
        args=(dataset,),
        bounds=(lb, ub),
        method=solver_method,
        xtol=solver_tol,
        ftol=solver_tol,
    )
    x_mle = np.clip(opt_res.x, lb, ub)
    r_mle = _calibration_residuals(x_mle, dataset)
    rms_sigma = float(np.sqrt(np.mean(r_mle ** 2))) if len(r_mle) > 0 else 0.0
    max_z_mle = float(np.max(np.abs(r_mle))) if len(r_mle) > 0 else 0.0
    chi2_mle = float(np.mean(r_mle ** 2)) if len(r_mle) > 0 else 0.0

    # Jacobian SVD & parameter sensitivity normalization by parameter span
    spans = ub - lb
    J = np.asarray(opt_res.jac, dtype=np.float64)
    J_norm = J * spans[None, :]
    sens_norms = {
        k: round(float(np.linalg.norm(J_norm[:, i])), 4) for i, k in enumerate(PARAM_NAMES)
    }

    _, svals, vt = np.linalg.svd(J_norm, full_matrices=False)
    s_max = float(svals[0]) if len(svals) > 0 else 0.0
    s_min = float(svals[-1]) if len(svals) > 0 else 0.0
    cond = (s_max / s_min) if s_min > 1e-12 else 1e12
    eff_rank = int(np.sum(svals > max(1e-6, 0.02 * s_max))) if s_max > 0.0 else 0

    jtj = J_norm.T @ J_norm + 1e-6 * np.eye(len(PARAM_NAMES))
    cov = np.linalg.inv(jtj)
    diag = np.sqrt(np.maximum(1e-18, np.diag(cov)))
    corr = cov / np.outer(diag, diag)

    correlated_pairs: List[Dict[str, Any]] = []
    for i in range(len(PARAM_NAMES)):
        for j in range(i + 1, len(PARAM_NAMES)):
            cij = float(corr[i, j])
            if abs(cij) >= 0.72:
                correlated_pairs.append(
                    {
                        "param_a": PARAM_NAMES[i],
                        "param_b": PARAM_NAMES[j],
                        "correlation": round(cij, 4),
                    }
                )

    non_identifiable: List[str] = []
    for i, pname in enumerate(PARAM_NAMES):
        col_norm = float(np.linalg.norm(J_norm[:, i]))
        if col_norm < max(1.0, 0.03 * s_max):
            non_identifiable.append(pname)
        else:
            weak_energy = float(np.sum((vt[eff_rank:, i]) ** 2)) if eff_rank < len(PARAM_NAMES) else 0.0
            if weak_energy > 0.65:
                non_identifiable.append(pname)

    rng = np.random.default_rng(seed)
    cands: List[np.ndarray] = [x_mle]
    for _ in range(n_candidates // 2):
        step_dir = rng.normal(0.0, 1.0, size=len(PARAM_NAMES))
        weights = np.where(svals > max(1e-6, 0.05 * s_max), 0.12 / np.maximum(svals, 1e-6), 0.45)
        delta_u = (step_dir * weights) @ vt
        cands.append(np.clip(x_mle + delta_u * spans, lb, ub))
    for k in range(len(PARAM_NAMES)):
        if PARAM_NAMES[k] in non_identifiable:
            for frac in (0.05, 0.25, 0.50, 0.75, 0.95):
                vec = x_mle.copy()
                vec[k] = lb[k] + frac * spans[k]
                if eff_rank < len(PARAM_NAMES):
                    proj = np.zeros_like(vec)
                    for r_i in range(eff_rank, len(PARAM_NAMES)):
                        v_dir = vt[r_i]
                        if abs(v_dir[k]) > 1e-6:
                            scale = ((vec[k] - x_mle[k]) / spans[k]) / v_dir[k]
                            proj += scale * v_dir * spans
                    cand_comp = np.clip(x_mle + proj, lb, ub)
                    cands.append(cand_comp)
                cands.append(vec)
    for _ in range(max(0, n_candidates - len(cands))):
        cands.append(np.clip(x_mle + rng.uniform(-0.35, 0.35, size=len(PARAM_NAMES)) * spans, lb, ub))

    # Filter strictly by acceptance criteria (do NOT fall back to rejected nominal fit!)
    max_chi2 = max(1.5, chi2_mle * max_chi2_multiplier + 1.0)
    # Require absolute nominal fit also satisfies statistical threshold, preventing bad fit anchoring max_chi2
    abs_chi2_cap = max(2.25, acceptance_z_sigma ** 2 * 0.5)
    admissible_arrs: List[np.ndarray] = []
    admissible_rms: List[float] = []
    if opt_res.success:
        for cand in cands:
            rc = _calibration_residuals(cand, dataset)
            max_z = float(np.max(np.abs(rc))) if len(rc) > 0 else 0.0
            mean_c2 = float(np.mean(rc ** 2)) if len(rc) > 0 else 0.0
            if max_z <= acceptance_z_sigma and mean_c2 <= min(max_chi2, abs_chi2_cap):
                admissible_arrs.append(cand)
                admissible_rms.append(math.sqrt(mean_c2))

    rejected_cnt = len(cands) - len(admissible_arrs)
    has_adequate_split = (len(cal_harv) >= 2 and len(cal_stor) >= 1)

    if not opt_res.success or not admissible_arrs:
        intervals_rej = {
            pname: {
                "min": None,
                "nominal": round(float(x_mle[i]), 6),
                "max": None,
                "prior_width_fraction": None,
                "identifiability": "rejected_no_admissible_fit",
            }
            for i, pname in enumerate(PARAM_NAMES)
        }
        return AdmissibleParameterSet(
            config_hash=cfg_hash,
            calibration_data_hash=cal_data_hash,
            dataset_id=dataset.dataset_id,
            data_source_type=dataset.provenance.data_source_type,
            seed=seed,
            nominal_fit=CalibratedParameterVector.from_array(x_mle),
            parameter_intervals=intervals_rej,
            admissible_vectors=[],
            jacobian_condition_number=round(float(min(1e9, cond)), 3),
            effective_rank=eff_rank,
            total_parameters=len(PARAM_NAMES),
            singular_values=[round(float(s), 4) for s in svals],
            correlated_pairs=correlated_pairs,
            non_identifiable_parameters=sorted(set(non_identifiable)),
            sensitivity_norms=sens_norms,
            calibration_residuals_rms_sigma=round(rms_sigma, 4),
            calibration_domain=cal_domain,
            equivalent_fit_examples=[],
            sufficiency_status="INSUFFICIENT_EVIDENCE",
            solver_success=bool(opt_res.success),
            solver_status_code=int(opt_res.status),
            solver_message=str(opt_res.message),
            nominal_max_z_sigma=round(max_z_mle, 4),
            nominal_mean_chi2=round(chi2_mle, 4),
            accepted_candidate_count=0,
            rejected_candidate_count=rejected_cnt,
            notes=[
                f"Calibration REJECTED with 0 admissible vectors (solver_success={opt_res.success}, max_z={max_z_mle:.2f}, chi2={chi2_mle:.2f}).",
                "Rejected nominal fit is retained for diagnostics only and never promoted into Theta_adm.",
            ],
        )

    adm_mat = np.vstack(admissible_arrs)
    intervals: Dict[str, Dict[str, Any]] = {}
    for i, pname in enumerate(PARAM_NAMES):
        lo_v = float(np.min(adm_mat[:, i]))
        hi_v = float(np.max(adm_mat[:, i]))
        width_ratio = (hi_v - lo_v) / spans[i]
        status = (
            "non_identifiable"
            if (pname in non_identifiable or width_ratio > 0.45)
            else ("weakly_identifiable" if width_ratio > 0.18 else "well_identified")
        )
        intervals[pname] = {
            "min": round(lo_v, 6),
            "nominal": round(float(x_mle[i]), 6),
            "max": round(hi_v, 6),
            "prior_width_fraction": round(width_ratio, 4),
            "identifiability": status,
        }

    chosen_idxs = {0}
    for i in range(len(PARAM_NAMES)):
        chosen_idxs.add(int(np.argmin(adm_mat[:, i])))
        chosen_idxs.add(int(np.argmax(adm_mat[:, i])))
    rem_idxs = [k for k in range(len(admissible_arrs)) if k not in chosen_idxs]
    rng.shuffle(rem_idxs)
    for k in rem_idxs[: max(0, 48 - len(chosen_idxs))]:
        chosen_idxs.add(k)
    selected_vectors = [CalibratedParameterVector.from_array(admissible_arrs[k]) for k in sorted(chosen_idxs)]

    eq_examples = [
        {
            "rms_sigma": round(admissible_rms[k], 4),
            "params": asdict(CalibratedParameterVector.from_array(admissible_arrs[k])),
        }
        for k in sorted(chosen_idxs)[:4]
    ]

    suff: Literal["SUFFICIENT_FOR_BOUNDED_INFERENCE", "INSUFFICIENT_EVIDENCE"] = (
        "SUFFICIENT_FOR_BOUNDED_INFERENCE" if has_adequate_split else "INSUFFICIENT_EVIDENCE"
    )

    notes = [
        f"Data provenance: {dataset.provenance.data_source_type} (is_synthetic={dataset.provenance.is_synthetic_fixture}).",
        f"Calibrated exclusively on split='calibration' ({len(cal_harv)} harv, {len(cal_stor)} stor, {len(cal_deg)} deg).",
        f"Sampled extrema across {len(admissible_arrs)}/{len(cands)} accepted candidates ({len(selected_vectors)} retained); NOT certified full continuous-set bounds.",
        f"Jacobian condition number={cond:.1f}, effective rank={eff_rank}/{len(PARAM_NAMES)}; flagged non_identifiable={non_identifiable}.",
    ]
    return AdmissibleParameterSet(
        config_hash=cfg_hash,
        calibration_data_hash=cal_data_hash,
        dataset_id=dataset.dataset_id,
        data_source_type=dataset.provenance.data_source_type,
        seed=seed,
        nominal_fit=CalibratedParameterVector.from_array(x_mle),
        parameter_intervals=intervals,
        admissible_vectors=selected_vectors,
        jacobian_condition_number=round(float(min(1e9, cond)), 3),
        effective_rank=eff_rank,
        total_parameters=len(PARAM_NAMES),
        singular_values=[round(float(s), 4) for s in svals],
        correlated_pairs=correlated_pairs,
        non_identifiable_parameters=sorted(set(non_identifiable)),
        sensitivity_norms=sens_norms,
        calibration_residuals_rms_sigma=round(rms_sigma, 4),
        calibration_domain=cal_domain,
        equivalent_fit_examples=eq_examples,
        sufficiency_status=suff,
        solver_success=bool(opt_res.success),
        solver_status_code=int(opt_res.status),
        solver_message=str(opt_res.message),
        nominal_max_z_sigma=round(max_z_mle, 4),
        nominal_mean_chi2=round(chi2_mle, 4),
        accepted_candidate_count=len(admissible_arrs),
        rejected_candidate_count=rejected_cnt,
        notes=notes,
    )


@dataclass(frozen=True)
class HeldOutValidationReport:
    """Out-of-sample evaluation comparing predictions across Theta_adm against withheld data."""

    dataset_id: str
    admissible_set_hash: str
    held_out_data_hash: str
    n_validation_harvester: int
    n_validation_storage: int
    n_validation_degradation: int
    harvester_nominal_rmse_j: Optional[float]
    storage_voltage_nominal_rmse_v: Optional[float]
    burst_outcome_accuracy: Optional[float]
    degradation_nominal_rmse: Optional[float]
    admissible_interval_coverage_rate: Optional[float]
    nominal_point_coverage_rate: Optional[float]
    out_of_domain_points: int
    out_of_domain_warnings: List[str]
    per_record_discrepancies: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_on_held_out(
    dataset: ExperimentalDataset,
    admissible: AdmissibleParameterSet,
) -> HeldOutValidationReport:
    """Predict held-out `split='validation'` observations using frozen `admissible` (no re-tuning)."""
    held_out_hash = _hash_dataset_split(dataset, "validation")
    val_h = [r for r in dataset.harvester_records if r.split == "validation"]
    val_s = [r for r in dataset.storage_pmic_records if r.split == "validation"]
    val_d = [r for r in dataset.degradation_records if r.split == "validation"]
    has_adm = len(admissible.admissible_vectors) > 0

    dom = admissible.calibration_domain
    ood_count = 0
    ood_msgs: List[str] = []
    per_rec: List[Dict[str, Any]] = []

    covered_adm = 0
    covered_nom = 0
    total_checked = 0

    h_sq_errs: List[float] = []
    v_sq_errs: List[float] = []
    d_sq_errs: List[float] = []
    burst_hits = 0

    for rec in val_h:
        is_ood = (
            rec.humidity_rh < dom["humidity_rh"][0] - 0.02
            or rec.humidity_rh > dom["humidity_rh"][1] + 0.02
            or rec.sweat_level < dom["sweat_level"][0] - 0.02
            or rec.sweat_level > dom["sweat_level"][1] + 0.02
            or rec.wash_cycles > dom["wash_cycles"][1] + 2
        )
        if is_ood:
            ood_count += 1
            if len(ood_msgs) < 5:
                ood_msgs.append(
                    f"Out-of-domain harvester validation '{rec.record_id}': "
                    f"RH={rec.humidity_rh:.2f}, sweat={rec.sweat_level:.2f}, wash={rec.wash_cycles}"
                )

        _, _, bus_nom = _predict_single_harvester(admissible.nominal_fit, rec)
        if has_adm:
            bus_preds = [_predict_single_harvester(th, rec)[2] for th in admissible.admissible_vectors]
            lo_b = min(bus_preds) - 2.0 * rec.uncertainty_j
            hi_b = max(bus_preds) + 2.0 * rec.uncertainty_j
            in_adm = lo_b <= rec.bus_delivered_j <= hi_b
            covered_adm += int(in_adm)
            adm_iv: Optional[List[float]] = [round(lo_b, 6), round(hi_b, 6)]
        else:
            in_adm = False
            adm_iv = None
        in_nom = abs(bus_nom - rec.bus_delivered_j) <= 2.0 * rec.uncertainty_j
        covered_nom += int(in_nom)
        total_checked += 1
        h_sq_errs.append((bus_nom - rec.bus_delivered_j) ** 2)
        per_rec.append(
            {
                "record_id": rec.record_id,
                "kind": "harvester_bus_j",
                "observed": rec.bus_delivered_j,
                "nominal_pred": round(bus_nom, 6),
                "admissible_interval": adm_iv,
                "covered_by_admissible": in_adm if has_adm else None,
                "out_of_domain": is_ood,
            }
        )

    for srec in val_s:
        vt_nom, _, _ = _predict_single_storage(admissible.nominal_fit, srec)
        if has_adm:
            vt_preds = [_predict_single_storage(th, srec)[0] for th in admissible.admissible_vectors]
            lo_v = min(vt_preds) - 2.0 * srec.uncertainty_v
            hi_v = max(vt_preds) + 2.0 * srec.uncertainty_v
            in_adm = lo_v <= srec.measured_v_term_v <= hi_v
            covered_adm += int(in_adm)
            s_iv: Optional[List[float]] = [round(lo_v, 6), round(hi_v, 6)]
        else:
            in_adm = False
            s_iv = None
        in_nom = abs(vt_nom - srec.measured_v_term_v) <= 2.0 * srec.uncertainty_v
        covered_nom += int(in_nom)
        total_checked += 1
        v_sq_errs.append((vt_nom - srec.measured_v_term_v) ** 2)
        pred_ok = vt_nom >= 2.0
        if pred_ok == srec.observed_burst_success:
            burst_hits += 1
        per_rec.append(
            {
                "record_id": srec.record_id,
                "kind": "storage_v_term_v",
                "observed": srec.measured_v_term_v,
                "nominal_pred": round(vt_nom, 6),
                "admissible_interval": s_iv,
                "covered_by_admissible": in_adm if has_adm else None,
                "out_of_domain": False,
            }
        )

    for drec in val_d:
        d_nom = _predict_single_degradation(admissible.nominal_fit, drec)
        if has_adm:
            d_preds = [_predict_single_degradation(th, drec) for th in admissible.admissible_vectors]
            lo_d = min(d_preds) - 2.0 * drec.uncertainty_retention
            hi_d = max(d_preds) + 2.0 * drec.uncertainty_retention
            in_adm = lo_d <= drec.observed_encap_retention <= hi_d
            covered_adm += int(in_adm)
        in_nom = abs(d_nom - drec.observed_encap_retention) <= 2.0 * drec.uncertainty_retention
        covered_nom += int(in_nom)
        total_checked += 1
        d_sq_errs.append((d_nom - drec.observed_encap_retention) ** 2)

    return HeldOutValidationReport(
        dataset_id=dataset.dataset_id,
        admissible_set_hash=admissible.config_hash,
        held_out_data_hash=held_out_hash,
        n_validation_harvester=len(val_h),
        n_validation_storage=len(val_s),
        n_validation_degradation=len(val_d),
        harvester_nominal_rmse_j=round(math.sqrt(sum(h_sq_errs) / len(h_sq_errs)), 6) if h_sq_errs else None,
        storage_voltage_nominal_rmse_v=round(math.sqrt(sum(v_sq_errs) / len(v_sq_errs)), 6) if v_sq_errs else None,
        burst_outcome_accuracy=round(burst_hits / len(val_s), 4) if val_s else None,
        degradation_nominal_rmse=round(math.sqrt(sum(d_sq_errs) / len(d_sq_errs)), 6) if d_sq_errs else None,
        admissible_interval_coverage_rate=(round(covered_adm / total_checked, 4) if (total_checked > 0 and has_adm) else None),
        nominal_point_coverage_rate=round(covered_nom / total_checked, 4) if total_checked > 0 else None,
        out_of_domain_points=ood_count,
        out_of_domain_warnings=ood_msgs,
        per_record_discrepancies=per_rec,
    )


@dataclass(frozen=True)
class ProspectiveExperimentRecommendation:
    """Ranked candidate lab measurement ordered by Expected Reduction in Decision Uncertainty."""

    rank: int
    experiment_id: str
    title: str
    target_parameters: List[str]
    expected_parameter_variance_reduction_pct: float
    expected_decision_output_std_reduction_pct: float
    expected_decision_uncertainty_score: float
    rationale: str


def rank_prospective_experiments(
    admissible: AdmissibleParameterSet,
) -> List[ProspectiveExperimentRecommendation]:
    """Rank prospective bench experiments by expected uncertainty reduction on wearable decisions."""
    # Evaluate baseline variance across Theta_adm on high-humidity wearable proxy yield
    adm = admissible.admissible_vectors
    spans = {k: PARAM_BOUNDS[k][1] - PARAM_BOUNDS[k][0] for k in PARAM_NAMES}
    intervals = admissible.parameter_intervals

    def _spread(p: str) -> float:
        iv = intervals.get(p, {})
        if iv.get("min") is None or iv.get("max") is None:
            return 1.0
        return float(iv["max"] - iv["min"]) / spans[p]

    # Evaluate decision-output sensitivity (wearable yield spread under high sweat + high BLE load)
    def _decision_proxy(th: CalibratedParameterVector, humid: bool = True) -> float:
        h = 0.88 if humid else 0.40
        mf = math.exp(-th.moisture_coeff * h * 0.45)
        v_sag = (0.015 / th.regulator_eff / 2.2) * th.esr_ohm
        margin = (th.teng_conv_eff * mf * 12.0 + th.piezo_conv_eff * 8.0) / max(1.0, th.bus_ohm_per_m) - 0.1 * v_sag
        return margin

    if not adm:
        adm_eval = [
            CalibratedParameterVector.from_array(
                np.array([PARAM_BOUNDS[p][0] for p in PARAM_NAMES], dtype=np.float64)
            ),
            CalibratedParameterVector.from_array(
                np.array([PARAM_BOUNDS[p][1] for p in PARAM_NAMES], dtype=np.float64)
            ),
            admissible.nominal_fit,
        ]
    else:
        adm_eval = list(adm)
    base_outputs = np.array([_decision_proxy(t) for t in adm_eval], dtype=np.float64)
    base_std = float(np.std(base_outputs)) + 1e-9

    protocols: List[Tuple[str, str, List[str], str]] = [
        (
            "saline_humidity_teng_sweep",
            "Controlled Salinity & Humidity Chamber TENG Sweep (RH 30% -> 92%)",
            ["teng_conv_eff", "moisture_coeff"],
            "Breaks collinearity between baseline TENG yield and moisture attenuation exponential across sweat states.",
        ),
        (
            "multi_current_esr_pulse_test",
            "Multi-Current Pulse Discharge & PMIC Efficiency Sweep (2..30 mA)",
            ["esr_ohm", "regulator_eff"],
            "Separates series ESR ohmic voltage sag from buck/boost regulator conversion inefficiency under BLE loads.",
        ),
        (
            "accelerated_wash_encap_assay",
            "ISO 6330 Wash-Cycle Encapsulation Aging Assay (0..60 washes)",
            ["encap_wash_decay", "bus_ohm_per_m"],
            "Constrains long-horizon encapsulation hydrolysis and conductive yarn resistance drift.",
        ),
        (
            "biomechanical_impact_piezo_cal",
            "Instrumented Gait Plate PVDF Force-Sweep Calibration (500..2200 N)",
            ["piezo_conv_eff"],
            "Directly bounds footwear PVDF piezoelectric electromechanical efficiency.",
        ),
    ]

    ranked_raw: List[Tuple[float, ProspectiveExperimentRecommendation]] = []
    for exp_id, title, tgts, rationale in protocols:
        # Simulate freezing target parameters to post-measurement precision (10% of current width)
        var_red_frac = sum(_spread(p) ** 2 for p in tgts) / max(1e-9, sum(_spread(p) ** 2 for p in PARAM_NAMES))
        mean_th = admissible.nominal_fit
        reduced_outputs = []
        for t in adm_eval:
            d = asdict(t)
            for tp in tgts:
                # Shrunk post-measurement interval toward nominal
                d[tp] = 0.9 * getattr(mean_th, tp) + 0.1 * d[tp]
            reduced_outputs.append(_decision_proxy(CalibratedParameterVector(**d)))
        post_std = float(np.std(np.asarray(reduced_outputs, dtype=np.float64)))
        out_red_pct = max(0.0, (base_std - post_std) / base_std * 100.0)
        var_red_pct = min(99.0, var_red_frac * 90.0)
        score = 0.65 * out_red_pct + 0.35 * var_red_pct
        ranked_raw.append(
            (
                score,
                ProspectiveExperimentRecommendation(
                    rank=0,
                    experiment_id=exp_id,
                    title=title,
                    target_parameters=tgts,
                    expected_parameter_variance_reduction_pct=round(var_red_pct, 2),
                    expected_decision_output_std_reduction_pct=round(out_red_pct, 2),
                    expected_decision_uncertainty_score=round(score, 2),
                    rationale=rationale,
                ),
            )
        )

    ranked_raw.sort(key=lambda item: -item[0])
    return [
        ProspectiveExperimentRecommendation(
            rank=idx,
            experiment_id=rec.experiment_id,
            title=rec.title,
            target_parameters=rec.target_parameters,
            expected_parameter_variance_reduction_pct=rec.expected_parameter_variance_reduction_pct,
            expected_decision_output_std_reduction_pct=rec.expected_decision_output_std_reduction_pct,
            expected_decision_uncertainty_score=rec.expected_decision_uncertainty_score,
            rationale=rec.rationale,
        )
        for idx, (_, rec) in enumerate(ranked_raw, start=1)
    ]


def build_synthetic_dataset(
    *,
    kind: Literal["narrow_dry_unidentifiable", "rich_multi_stress"] = "narrow_dry_unidentifiable",
    noise_level: float = 0.0,
    seed: int = 42,
    true_params: Optional[CalibratedParameterVector] = None,
) -> Tuple[ExperimentalDataset, CalibratedParameterVector]:
    """Generate explicitly labeled synthetic fixture (`synthetic_exact` or `synthetic_noisy`).

    Never labeled as measured empirical data. Returns `(dataset, true_generating_params)`.
    """
    gt = true_params or CalibratedParameterVector(
        teng_conv_eff=0.052,
        moisture_coeff=3.60,     # Slightly higher moisture loss -> dangerous under high sweat if unobserved!
        piezo_conv_eff=0.041,
        bus_ohm_per_m=4.80,
        esr_ohm=3.20,
        regulator_eff=0.86,
        encap_wash_decay=0.011,
    )
    rng = np.random.default_rng(seed)
    source_type: DataSourceType = "synthetic_exact" if noise_level == 0.0 else "synthetic_noisy"

    def _noisy(val: float, sig: float) -> float:
        if noise_level == 0.0:
            return val
        return max(0.0, val + float(rng.normal(0.0, sig * noise_level)))

    prov = DatasetProvenance(
        data_source_type=source_type,
        instrument_id=f"synthetic_fixture_gen_{kind}",
        calibration_date_iso="2026-12-23",
        operator_or_generator="kinetic_mesh.calibration.build_synthetic_dataset",
        sampling_rate_hz=1000.0,
        is_synthetic_fixture=True,
        notes=f"Synthetic calibration fixture ({kind}, noise_level={noise_level}); NOT empirical measurements.",
    )

    harv: List[HarvesterPulseRecord] = []
    stor: List[StoragePmicObservationRecord] = []
    deg: List[DegradationObservationRecord] = []

    if kind == "narrow_dry_unidentifiable":
        # Calibration ONLY observes mild dry conditions (RH ~0.40, sweat ~0.20, wash=0..2),
        # leaving (teng_conv_eff, moisture_coeff) collinear and encap_wash_decay weakly bound!
        cal_points = [
            (0.0, 0.40, 0.20, 0, 1200.0, 8.0, 6.0),
            (1.0, 0.41, 0.21, 1, 1350.0, 8.5, 6.5),
            (2.0, 0.39, 0.19, 0, 1100.0, 7.5, 5.8),
            (3.0, 0.40, 0.20, 2, 1250.0, 8.2, 6.1),
        ]
    else:
        cal_points = [
            (0.0, 0.35, 0.15, 0, 1200.0, 8.0, 6.0),
            (1.0, 0.85, 0.82, 5, 1350.0, 8.5, 6.5),
            (2.0, 0.55, 0.45, 25, 1500.0, 9.0, 7.0),
            (3.0, 0.90, 0.88, 45, 1250.0, 8.2, 6.1),
        ]

    for idx, (ts, rh, sw, wash, f_n, tm, pm) in enumerate(cal_points):
        tmp_rec = HarvesterPulseRecord(
            record_id=f"h_cal_{idx}",
            split="calibration",
            time_s=ts,
            duration_s=10.0,
            mech_force_n=f_n,
            displacement_m=0.05,
            mech_input_energy_j=tm + pm + 5.0,
            teng_mech_share_j=tm,
            piezo_mech_share_j=pm,
            temperature_c=23.0,
            humidity_rh=rh,
            sweat_level=sw,
            encapsulation_base=0.72,
            wash_cycles=wash,
            flex_cycles=wash * 3000,
            impact_cycles=wash * 4000,
            harvested_teng_j=0.0,
            harvested_piezo_j=0.0,
            bus_delivered_j=0.0,
            uncertainty_j=0.008,
        )
        t_j, p_j, b_j = _predict_single_harvester(gt, tmp_rec)
        harv.append(
            HarvesterPulseRecord(
                **{
                    **asdict(tmp_rec),
                    "harvested_teng_j": min(tm, _noisy(t_j, 0.004)),
                    "harvested_piezo_j": min(pm, _noisy(p_j, 0.004)),
                    "bus_delivered_j": min(tm + pm, _noisy(b_j, 0.004)),
                }
            )
        )

    # Validation split ALWAYS tests severe humid/sweat/aged regime (out-of-domain for narrow_dry!)
    val_points = [
        (4.0, 0.88, 0.86, 35, 1280.0, 8.0, 6.0),
        (5.0, 0.92, 0.90, 50, 1400.0, 8.4, 6.4),
    ]
    for idx, (ts, rh, sw, wash, f_n, tm, pm) in enumerate(val_points):
        tmp_rec = HarvesterPulseRecord(
            record_id=f"h_val_{idx}",
            split="validation",
            time_s=ts,
            duration_s=10.0,
            mech_force_n=f_n,
            displacement_m=0.05,
            mech_input_energy_j=tm + pm + 5.0,
            teng_mech_share_j=tm,
            piezo_mech_share_j=pm,
            temperature_c=29.0,
            humidity_rh=rh,
            sweat_level=sw,
            encapsulation_base=0.72,
            wash_cycles=wash,
            flex_cycles=wash * 3000,
            impact_cycles=wash * 4000,
            harvested_teng_j=0.0,
            harvested_piezo_j=0.0,
            bus_delivered_j=0.0,
            uncertainty_j=0.008,
        )
        t_j, p_j, b_j = _predict_single_harvester(gt, tmp_rec)
        harv.append(
            HarvesterPulseRecord(
                **{
                    **asdict(tmp_rec),
                    "harvested_teng_j": min(tm, _noisy(t_j, 0.004)),
                    "harvested_piezo_j": min(pm, _noisy(p_j, 0.004)),
                    "bus_delivered_j": min(tm + pm, _noisy(b_j, 0.004)),
                }
            )
        )

    # Storage / PMIC records (narrow low load in narrow_dry, multi-current in rich)
    s_cal_pts = [(0.5, 3.0, 2.5)] if kind == "narrow_dry_unidentifiable" else [(0.5, 3.0, 2.5), (1.5, 3.2, 18.0)]
    for idx, (ts, voc, pmw) in enumerate(s_cal_pts):
        tmp_s = StoragePmicObservationRecord(
            record_id=f"s_cal_{idx}",
            split="calibration",
            time_s=ts,
            capacitance_f=0.005,
            v_oc_v=voc,
            load_power_mw=pmw,
            burst_duration_s=0.004,
            measured_v_term_v=voc,
            measured_current_ma=0.0,
            measured_reg_efficiency=gt.regulator_eff,
            observed_burst_success=True,
            uncertainty_v=0.03,
            uncertainty_eff=0.025,
        )
        vt, cur_ma, eff = _predict_single_storage(gt, tmp_s)
        stor.append(
            StoragePmicObservationRecord(
                **{
                    **asdict(tmp_s),
                    "measured_v_term_v": min(voc, _noisy(vt, 0.015)),
                    "measured_current_ma": _noisy(cur_ma, 0.2),
                    "measured_reg_efficiency": min(0.99, max(0.5, _noisy(eff, 0.01))),
                    "observed_burst_success": vt >= 2.0,
                }
            )
        )

    s_val = StoragePmicObservationRecord(
        record_id="s_val_0",
        split="validation",
        time_s=4.5,
        capacitance_f=0.005,
        v_oc_v=2.12,
        load_power_mw=15.0,
        burst_duration_s=0.004,
        measured_v_term_v=2.0,
        measured_current_ma=0.0,
        measured_reg_efficiency=gt.regulator_eff,
        observed_burst_success=True,
        uncertainty_v=0.03,
        uncertainty_eff=0.025,
    )
    vt_v, cur_v, eff_v = _predict_single_storage(gt, s_val)
    stor.append(
        StoragePmicObservationRecord(
            **{
                **asdict(s_val),
                "measured_v_term_v": min(s_val.v_oc_v, _noisy(vt_v, 0.015)),
                "measured_current_ma": _noisy(cur_v, 0.2),
                "measured_reg_efficiency": min(0.99, max(0.5, _noisy(eff_v, 0.01))),
                "observed_burst_success": vt_v >= 2.0,
            }
        )
    )

    deg_pts = [("calibration", 1, 2.0), ("validation", 40, 60.0)] if kind == "narrow_dry_unidentifiable" else [
        ("calibration", 2, 3.0),
        ("calibration", 30, 45.0),
        ("validation", 55, 82.0),
    ]
    for idx, (spl, w_c, sw_h) in enumerate(deg_pts):
        d_tmp = DegradationObservationRecord(
            record_id=f"d_{spl}_{idx}",
            split=spl,  # type: ignore[arg-type]
            cycle_index=w_c,
            wash_cycles=w_c,
            sweat_hours=sw_h,
            flex_cycles=w_c * 3000,
            impact_cycles=w_c * 4000,
            observed_encap_retention=1.0,
            uncertainty_retention=0.04,
        )
        ret = _predict_single_degradation(gt, d_tmp)
        deg.append(
            DegradationObservationRecord(
                **{
                    **asdict(d_tmp),
                    "observed_encap_retention": min(1.0, max(0.15, _noisy(ret, 0.02))),
                }
            )
        )

    return (
        ExperimentalDataset(
            dataset_id=f"synth_{kind}_seed{seed}",
            provenance=prov,
            harvester_records=harv,
            storage_pmic_records=stor,
            degradation_records=deg,
        ),
        gt,
    )
