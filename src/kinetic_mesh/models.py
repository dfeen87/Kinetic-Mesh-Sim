"""Typed domain models, strict energy invariants, and ledger verification (V2)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, FrozenSet, List, Literal, Optional


# Explicit IEEE-754 double-precision rounding tolerance ONLY (never physical slack).
EPS = 1e-12

VALID_BUS_NAMES: FrozenSet[str] = frozenset({"left_leg_bus", "right_leg_bus"})

OffloadMode = Literal["direct", "inductive"]
RailType = Literal["wearable", "board"]
TengPairType = Literal["fluoropolymer_nylon", "fluoropolymer_tpu", "fluoropolymer_polyester"]
PiezoMaterialType = Literal["pvdf_film", "pvdf_nanofiber"]
BusMaterialType = Literal["silver_nanowire", "graphene_yarn", "cnt_coating"]
TemporalFeasibilityClass = Literal["CONTINUOUS", "DUTY_CYCLED", "INSUFFICIENT"]
PulseQualificationClass = Literal[
    "QUALIFIED", "QUALIFIED_WITH_WARMUP", "PARTIAL_WINDOW", "DEGRADED", "INSUFFICIENT"
]


class EnergyConservationError(ValueError):
    """Raised when any physical invariant or energy conservation law is violated."""


PhysicsInvariantError = EnergyConservationError


def validate_finite_non_negative(value: float, label: str) -> float:
    """Validate that a physical quantity is finite and strictly non-negative."""
    fval = float(value)
    if not math.isfinite(fval):
        raise EnergyConservationError(f"Non-finite physical value for {label}: {value!r}")
    if fval < 0.0:
        raise EnergyConservationError(f"Negative physical value for {label}: {fval}")
    return fval


def _validate_unit_interval(value: float, label: str) -> float:
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{label} must be finite, got {value!r}")
    if not 0.0 <= fval <= 1.0:
        raise ValueError(f"{label} must lie in [0.0, 1.0], got {fval}")
    return fval


@dataclass(frozen=True)
class MotionProfile:
    """Biomechanical, environmental, and subsystem parameters for a simulation run.

    All numerical defaults and profile values represent first-order engineering
    parameters documented with explicit provenance prior to bench calibration.
    """

    name: str
    description: str
    duration_s: float = 600.0
    stride_freq_hz: float = 2.5
    arm_swing_intensity: float = 0.65
    torso_rotation_intensity: float = 0.50
    heel_impact_force_n: float = 1200.0
    forefoot_push_force_n: float = 1100.0
    lateral_cut_intensity: float = 0.20
    jump_rate_hz: float = 0.0
    impact_variance: float = 0.15
    garment_fit_factor: float = 0.85
    humidity_rh: float = 0.50
    sweat_level: float = 0.25
    encapsulation_protection: float = 0.78
    wash_cycles: int = 0
    flex_cycles: int = 0
    athlete_mass_kg: float = 75.0
    offload_duration_s: float = 120.0
    teng_pair: TengPairType = "fluoropolymer_nylon"
    piezo_material: PiezoMaterialType = "pvdf_film"
    bus_material: BusMaterialType = "silver_nanowire"
    bypass_to_sense: bool = False
    random_seed: int = 42

    def __post_init__(self) -> None:
        if not math.isfinite(self.duration_s) or self.duration_s <= 0.0:
            raise ValueError(f"duration_s must be finite and positive, got {self.duration_s}")
        if not math.isfinite(self.athlete_mass_kg) or self.athlete_mass_kg <= 0.0:
            raise ValueError(f"athlete_mass_kg must be finite and positive, got {self.athlete_mass_kg}")
        if not math.isfinite(self.offload_duration_s) or self.offload_duration_s < 0.0:
            raise ValueError(
                f"offload_duration_s must be finite and non-negative, got {self.offload_duration_s}"
            )
        for attr in (
            "stride_freq_hz",
            "arm_swing_intensity",
            "torso_rotation_intensity",
            "heel_impact_force_n",
            "forefoot_push_force_n",
            "lateral_cut_intensity",
            "jump_rate_hz",
            "impact_variance",
        ):
            val = float(getattr(self, attr))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{attr} must be finite and non-negative, got {val}")
        if self.wash_cycles < 0 or self.flex_cycles < 0:
            raise ValueError("wash_cycles and flex_cycles must be non-negative")
        for attr in ("garment_fit_factor", "humidity_rh", "sweat_level", "encapsulation_protection"):
            _validate_unit_interval(getattr(self, attr), attr)


@dataclass(frozen=True)
class LayerMetrics:
    """Strict energy and power accounting record for a single pipeline checkpoint."""

    layer_index: int
    stage_name: str
    description: str
    input_energy_j: float
    output_energy_j: float
    useful_bypass_j: float
    retained_energy_j: float
    loss_energy_j: float
    efficiency: float
    avg_power_mw: float
    peak_power_mw: float
    breakdown: Dict[str, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    @classmethod
    def from_energies(
        cls,
        *,
        layer_index: int,
        stage_name: str,
        description: str,
        input_energy_j: float,
        output_energy_j: float,
        duration_s: float,
        useful_bypass_j: float = 0.0,
        retained_energy_j: float = 0.0,
        peak_power_mw: float = 0.0,
        breakdown: Optional[Dict[str, float]] = None,
        notes: Optional[List[str]] = None,
    ) -> "LayerMetrics":
        """Build a LayerMetrics record while raising EnergyConservationError on any violation.

        Strictly forbids silent clamping: if downstream accounted energy (output + bypass
        + retained) exceeds input + EPS, raises EnergyConservationError immediately.
        """
        if not math.isfinite(duration_s) or duration_s <= 0.0:
            raise EnergyConservationError(f"duration_s must be positive and finite, got {duration_s}")

        in_j = validate_finite_non_negative(input_energy_j, f"{stage_name}.input_energy_j")
        out_j = validate_finite_non_negative(output_energy_j, f"{stage_name}.output_energy_j")
        bypass_j = validate_finite_non_negative(useful_bypass_j, f"{stage_name}.useful_bypass_j")
        retained_j = validate_finite_non_negative(retained_energy_j, f"{stage_name}.retained_energy_j")
        peak_mw = validate_finite_non_negative(peak_power_mw, f"{stage_name}.peak_power_mw")

        total_accounted_out_j = out_j + bypass_j + retained_j

        if in_j == 0.0:
            if total_accounted_out_j > EPS:
                raise EnergyConservationError(
                    f"Zero input energy at '{stage_name}' cannot produce positive output "
                    f"({total_accounted_out_j:.6g} J > EPS={EPS})."
                )
            eff = 0.0
            loss_j = 0.0
        else:
            if total_accounted_out_j > in_j + EPS:
                raise EnergyConservationError(
                    f"Energy conservation violated at '{stage_name}': "
                    f"accounted output {total_accounted_out_j:.6g} J "
                    f"(out={out_j:.6g}, bypass={bypass_j:.6g}, retained={retained_j:.6g}) "
                    f"exceeds input {in_j:.6g} J + EPS ({EPS})."
                )
            eff = min(1.0, total_accounted_out_j / in_j)
            loss_j = max(0.0, in_j - total_accounted_out_j)

        if not (0.0 <= eff <= 1.0) or not math.isfinite(eff):
            raise EnergyConservationError(f"Invalid efficiency {eff!r} at '{stage_name}'")

        for k, v in (breakdown or {}).items():
            if not math.isfinite(float(v)):
                raise EnergyConservationError(
                    f"Non-finite breakdown value at '{stage_name}.{k}': {v!r}"
                )

        avg_mw = ((out_j + bypass_j) * 1000.0) / duration_s
        return cls(
            layer_index=layer_index,
            stage_name=stage_name,
            description=description,
            input_energy_j=in_j,
            output_energy_j=out_j,
            useful_bypass_j=bypass_j,
            retained_energy_j=retained_j,
            loss_energy_j=loss_j,
            efficiency=eff,
            avg_power_mw=avg_mw,
            peak_power_mw=max(avg_mw, peak_mw),
            breakdown={k: float(v) for k, v in (breakdown or {}).items()},
            notes=list(notes or []),
        )


@dataclass(frozen=True)
class ElectricalBufferConfig:
    """Electrical circuit parameters for a capacitive buffer + PMIC regulator stage."""

    capacitance_f: float = 0.005
    v_max_v: float = 5.0
    v_min_cutoff_v: float = 1.8
    esr_ohm: float = 2.5
    max_discharge_current_ma: float = 25.0
    regulator_efficiency: float = 0.88
    leakage_power_mw: float = 0.005

    def __post_init__(self) -> None:
        if not math.isfinite(self.capacitance_f) or self.capacitance_f <= 0.0:
            raise ValueError(f"capacitance_f must be finite and positive, got {self.capacitance_f}")
        if not math.isfinite(self.v_max_v) or self.v_max_v <= 0.0:
            raise ValueError(f"v_max_v must be finite and positive, got {self.v_max_v}")
        if not math.isfinite(self.v_min_cutoff_v) or not (0.0 <= self.v_min_cutoff_v < self.v_max_v):
            raise ValueError(
                f"v_min_cutoff_v must lie in [0.0, v_max_v), got {self.v_min_cutoff_v}"
            )
        if not math.isfinite(self.esr_ohm) or self.esr_ohm < 0.0:
            raise ValueError(f"esr_ohm must be finite and >= 0, got {self.esr_ohm}")
        if not math.isfinite(self.max_discharge_current_ma) or self.max_discharge_current_ma <= 0.0:
            raise ValueError(
                f"max_discharge_current_ma must be finite and > 0, got {self.max_discharge_current_ma}"
            )
        if not math.isfinite(self.regulator_efficiency) or not (0.0 < self.regulator_efficiency <= 1.0):
            raise ValueError(
                f"regulator_efficiency must lie in (0.0, 1.0], got {self.regulator_efficiency}"
            )
        if not math.isfinite(self.leakage_power_mw) or self.leakage_power_mw < 0.0:
            raise ValueError(f"leakage_power_mw must be finite and >= 0, got {self.leakage_power_mw}")

    @property
    def max_energy_j(self) -> float:
        """Maximum electrostatic energy stored at v_max_v (0.5 * C * V_max^2)."""
        return 0.5 * self.capacitance_f * (self.v_max_v ** 2)


DEFAULT_WEARABLE_BUFFER = ElectricalBufferConfig(
    capacitance_f=0.005,           # 5 mF low-ESR wearable bypass capacitor (assumed)
    v_max_v=5.0,
    v_min_cutoff_v=1.8,
    esr_ohm=2.5,
    max_discharge_current_ma=25.0,
    regulator_efficiency=0.88,
    leakage_power_mw=0.005,        # 5 uW combined bypass cap & supervisor leakage (assumed)
)

DEFAULT_BOARD_BUFFER = ElectricalBufferConfig(
    capacitance_f=0.050,           # 50 mF ground-board intake supercap buffer (assumed)
    v_max_v=5.0,
    v_min_cutoff_v=1.8,
    esr_ohm=0.6,
    max_discharge_current_ma=50.0,
    regulator_efficiency=0.89,
    leakage_power_mw=0.012,        # 12 uW board supervisor & cap leakage (assumed)
)


@dataclass(frozen=True)
class LoadTarget:
    """Realistic low-power application target with explicit burst & electrical requirements."""

    name: str
    category: str
    active_power_mw: float
    duty_cycle: float
    description: str
    rail: RailType = "wearable"
    startup_cost_mj: float = 0.50
    min_operating_energy_mj: float = 1.00
    idle_power_mw: float = 0.0
    burst_duration_s: Optional[float] = None
    repetition_interval_s: Optional[float] = None
    min_operating_voltage_v: float = 2.0
    startup_voltage_v: float = 2.4

    def __post_init__(self) -> None:
        if self.rail not in ("wearable", "board"):
            raise ValueError(f"Unsupported load rail '{self.rail}'. Choose 'wearable' or 'board'.")
        if not math.isfinite(self.active_power_mw) or self.active_power_mw < 0.0:
            raise ValueError(f"active_power_mw must be finite and >= 0, got {self.active_power_mw}")
        if not math.isfinite(self.idle_power_mw) or self.idle_power_mw < 0.0:
            raise ValueError(f"idle_power_mw must be finite and >= 0, got {self.idle_power_mw}")
        _validate_unit_interval(self.duty_cycle, "duty_cycle")
        if not math.isfinite(self.startup_cost_mj) or self.startup_cost_mj < 0.0:
            raise ValueError(f"startup_cost_mj must be finite and >= 0, got {self.startup_cost_mj}")
        if not math.isfinite(self.min_operating_energy_mj) or self.min_operating_energy_mj < 0.0:
            raise ValueError(
                f"min_operating_energy_mj must be finite and >= 0, got {self.min_operating_energy_mj}"
            )
        if not math.isfinite(self.min_operating_voltage_v) or self.min_operating_voltage_v <= 0.0:
            raise ValueError("min_operating_voltage_v must be finite and positive")
        if not math.isfinite(self.startup_voltage_v) or self.startup_voltage_v < self.min_operating_voltage_v:
            raise ValueError("startup_voltage_v must be >= min_operating_voltage_v")

        # Derive coherent burst schedule if caller passed duty_cycle without explicit timings
        if self.burst_duration_s is None and self.repetition_interval_s is None:
            rep = 1.0
            burst = max(0.0, min(rep, self.duty_cycle * rep))
            object.__setattr__(self, "repetition_interval_s", rep)
            object.__setattr__(self, "burst_duration_s", burst)
        elif self.burst_duration_s is not None and self.repetition_interval_s is not None:
            if not math.isfinite(self.burst_duration_s) or self.burst_duration_s < 0.0:
                raise ValueError("burst_duration_s must be finite and >= 0")
            if not math.isfinite(self.repetition_interval_s) or self.repetition_interval_s <= 0.0:
                raise ValueError("repetition_interval_s must be finite and > 0")
            if self.burst_duration_s > self.repetition_interval_s + 1e-12:
                raise ValueError("burst_duration_s cannot exceed repetition_interval_s")
        else:
            raise ValueError("Provide both burst_duration_s and repetition_interval_s, or neither")

    @property
    def resolved_burst_duration_s(self) -> float:
        return float(self.burst_duration_s if self.burst_duration_s is not None else self.duty_cycle)

    @property
    def resolved_repetition_interval_s(self) -> float:
        return float(self.repetition_interval_s if self.repetition_interval_s is not None else 1.0)

    @property
    def burst_energy_mj(self) -> float:
        """Nominal useful energy demanded by one full active burst."""
        return self.active_power_mw * self.resolved_burst_duration_s

    @property
    def effective_power_mw(self) -> float:
        """Time-averaged power demand in milliwatts (active burst + idle sleep power)."""
        rep = self.resolved_repetition_interval_s
        dc = self.resolved_burst_duration_s / rep if rep > 0.0 else self.duty_cycle
        return self.active_power_mw * dc + self.idle_power_mw * (1.0 - dc)


DEFAULT_WEARABLE_LOAD_TARGETS: List[LoadTarget] = [
    LoadTarget(
        name="BLE Beacon Bursts (1 Hz)",
        category="wireless",
        active_power_mw=15.0,
        idle_power_mw=0.003,
        duty_cycle=0.004,
        burst_duration_s=0.004,
        repetition_interval_s=1.0,
        description="15 mW active for 4 ms every 1 s (0.06 mJ/burst) + 3 uW sleep idle.",
        rail="wearable",
        startup_cost_mj=1.20,
        min_operating_energy_mj=2.00,
        min_operating_voltage_v=2.0,
        startup_voltage_v=2.4,
    ),
    LoadTarget(
        name="Environmental Sensor Polling",
        category="sensing",
        active_power_mw=2.5,
        idle_power_mw=0.002,
        duty_cycle=0.02,
        burst_duration_s=0.100,
        repetition_interval_s=5.0,
        description="2.5 mW for 100 ms every 5 s (0.25 mJ/burst) + 2 uW idle.",
        rail="wearable",
        startup_cost_mj=0.35,
        min_operating_energy_mj=0.80,
        min_operating_voltage_v=1.8,
        startup_voltage_v=2.2,
    ),
    LoadTarget(
        name="IMU Motion Data Logging",
        category="sensing",
        active_power_mw=1.2,
        idle_power_mw=0.010,
        duty_cycle=0.35,
        burst_duration_s=0.014,
        repetition_interval_s=0.040,
        description="1.2 mW for 14 ms every 40 ms (25 Hz IMU burst) + 10 uW idle.",
        rail="wearable",
        startup_cost_mj=0.60,
        min_operating_energy_mj=1.50,
        min_operating_voltage_v=1.85,
        startup_voltage_v=2.2,
    ),
    LoadTarget(
        name="Indicator LED (Pulsed 5%)",
        category="indicator",
        active_power_mw=6.0,
        idle_power_mw=0.0,
        duty_cycle=0.05,
        burst_duration_s=0.050,
        repetition_interval_s=1.0,
        description="6.0 mW for 50 ms every 1 s (0.30 mJ/blink) + 0 uW idle.",
        rail="wearable",
        startup_cost_mj=0.25,
        min_operating_energy_mj=1.00,
        min_operating_voltage_v=2.1,
        startup_voltage_v=2.4,
    ),
    LoadTarget(
        name="Combined Telemetry Stack",
        category="bundle",
        active_power_mw=5.31,
        idle_power_mw=0.010,
        duty_cycle=0.10,
        burst_duration_s=0.050,
        repetition_interval_s=0.500,
        description="5.31 mW burst for 50 ms every 0.5 s (IMU+BLE+Env) + 10 uW idle.",
        rail="wearable",
        startup_cost_mj=1.80,
        min_operating_energy_mj=3.00,
        min_operating_voltage_v=2.0,
        startup_voltage_v=2.5,
    ),
]

DEFAULT_BOARD_LOAD_TARGETS: List[LoadTarget] = [
    LoadTarget(
        name="Board Asset/ID BLE Beacon",
        category="wireless",
        active_power_mw=15.0,
        idle_power_mw=0.003,
        duty_cycle=0.004,
        burst_duration_s=0.004,
        repetition_interval_s=1.0,
        description="15 mW for 4 ms every 1 s on ground board + 3 uW idle.",
        rail="board",
        startup_cost_mj=1.20,
        min_operating_energy_mj=2.00,
        min_operating_voltage_v=2.0,
        startup_voltage_v=2.4,
    ),
    LoadTarget(
        name="Board Environmental Node",
        category="sensing",
        active_power_mw=2.5,
        idle_power_mw=0.002,
        duty_cycle=0.02,
        burst_duration_s=0.100,
        repetition_interval_s=5.0,
        description="2.5 mW for 100 ms every 5 s on ground board + 2 uW idle.",
        rail="board",
        startup_cost_mj=0.35,
        min_operating_energy_mj=0.80,
        min_operating_voltage_v=1.8,
        startup_voltage_v=2.2,
    ),
    LoadTarget(
        name="Board Indicator LED (Continuous)",
        category="indicator",
        active_power_mw=2.5,
        idle_power_mw=0.0,
        duty_cycle=1.0,
        burst_duration_s=1.0,
        repetition_interval_s=1.0,
        description="Continuous status indicator on ground transfer board (~2.5 mW).",
        rail="board",
        startup_cost_mj=0.40,
        min_operating_energy_mj=2.00,
        min_operating_voltage_v=2.0,
        startup_voltage_v=2.3,
    ),
    LoadTarget(
        name="Board Accessory Trickle (10 mW)",
        category="accessory",
        active_power_mw=10.0,
        idle_power_mw=0.0,
        duty_cycle=1.0,
        burst_duration_s=1.0,
        repetition_interval_s=1.0,
        description="Low-power bench accessory draw during ground offload (10 mW).",
        rail="board",
        startup_cost_mj=1.50,
        min_operating_energy_mj=3.00,
        min_operating_voltage_v=2.0,
        startup_voltage_v=2.4,
    ),
]

DEFAULT_LOAD_TARGETS: List[LoadTarget] = (
    DEFAULT_WEARABLE_LOAD_TARGETS + DEFAULT_BOARD_LOAD_TARGETS
)


@dataclass(frozen=True)
class LoadCheck:
    """Session-averaged feasibility evaluation of a realistic load on its designated rail."""

    target_name: str
    rail: RailType
    category: str
    required_avg_power_mw: float
    available_avg_power_mw: float
    feasible: bool
    margin_mw: float
    achievable_duty_cycle: float
    energy_budget_hours_per_session: float
    notes: str


@dataclass(frozen=True)
class TemporalLoadReport:
    """Discrete time-stepped feasibility metrics capturing buffer SoC, cold boot, overflow, leakage, and brownouts."""

    target_name: str
    rail: RailType
    dt_s: float
    duration_s: float
    active_window_s: float
    required_avg_power_mw: float
    startup_cost_mj: float
    min_operating_energy_mj: float
    startup_threshold_mj: float
    brownout_count: int
    cold_boots: int
    uptime_fraction: float
    active_window_uptime_fraction: float
    max_continuous_runtime_s: float
    initial_buffer_soc: float
    final_buffer_soc: float
    peak_buffer_soc: float
    min_buffer_soc: float
    total_harvested_to_buffer_mj: float
    total_load_consumed_mj: float
    startup_energy_consumed_mj: float
    leakage_energy_mj: float
    buffer_overflow_mj: float
    classification: TemporalFeasibilityClass
    notes: str = ""


@dataclass(frozen=True)
class PulseResolvedReport:
    """Event-resolved electrical burst, voltage-sag, current-limit, and closed ledger report."""

    target_name: str
    rail: RailType
    solver_mode: Literal["event_driven", "fixed_grid", "analytical_reference"]
    duration_s: float
    active_window_s: float
    buffer_capacitance_f: float
    buffer_esr_ohm: float
    max_discharge_current_ma: float
    regulator_efficiency: float
    active_power_mw: float
    idle_power_mw: float
    burst_duration_s: float
    repetition_interval_s: float
    total_scheduled_bursts: int
    complete_scheduled_bursts: int
    active_window_scheduled_bursts: int
    active_window_successful_bursts: int
    successful_bursts: int
    partial_end_bursts: int
    missed_bursts: int
    cold_start_missed_bursts: int
    operational_missed_bursts: int
    interrupted_bursts: int
    burst_success_rate: Optional[float]
    active_window_burst_success_rate: Optional[float]
    startup_failures: int
    cold_boots: int
    brownout_count: int
    current_limit_events: int
    voltage_sag_events: int
    max_voltage_sag_v: float
    min_terminal_voltage_v: float
    peak_terminal_voltage_v: float
    peak_discharge_current_ma: float
    initial_buffer_energy_mj: float
    final_buffer_energy_mj: float
    total_harvested_to_buffer_mj: float
    load_delivered_mj: float
    startup_energy_mj: float
    regulator_loss_mj: float
    esr_loss_mj: float
    leakage_mj: float
    overflow_mj: float
    final_voltage_v: float
    final_soc: float
    uptime_fraction: float
    active_window_uptime_fraction: Optional[float]
    classification: PulseQualificationClass
    precharged_already_awake: bool = True
    notes: str = ""


@dataclass(frozen=True)
class EnergyBudgetResult:
    """Complete end-to-end 5-layer simulation output, dual-rail accounting ledger, and verification."""

    profile: MotionProfile
    offload_mode: OffloadMode
    duration_s: float
    offload_duration_s: float
    layers: List[LayerMetrics]
    total_mechanical_input_j: float
    athlete_mechanical_work_budget_j: float
    total_raw_harvested_j: float
    teng_raw_j: float
    piezo_raw_j: float
    rectified_j: float
    routed_j: float
    useful_bypass_j: float
    retained_stored_j: float
    offload_delivered_j: float
    storage_loss_j: float
    offload_intake_j: float
    regulated_output_j: float
    useful_energy_j: float
    total_electrical_losses_j: float
    wearable_rail_energy_j: float
    wearable_rail_avg_power_mw: float
    board_rail_energy_j: float
    board_rail_window_avg_power_mw: float
    board_rail_session_avg_power_mw: float
    regulated_avg_power_mw: float
    useful_avg_power_mw: float
    end_to_end_efficiency: float
    harvest_to_output_efficiency: float
    fault_state: str
    effective_parameters: Dict[str, Any]
    force_allocation_audit: Dict[str, Any]
    zone_contributions_mj: Dict[str, float]
    storage_telemetry: Dict[str, Any]
    pmu_events: Dict[str, Any]
    load_checks: List[LoadCheck]
    wearable_load_checks: List[LoadCheck]
    board_load_checks: List[LoadCheck]
    temporal_feasibility: List[TemporalLoadReport]
    wearable_temporal_feasibility: List[TemporalLoadReport]
    board_temporal_feasibility: List[TemporalLoadReport]
    pulse_qualification: List[PulseResolvedReport]
    wearable_pulse_qualification: List[PulseResolvedReport]
    board_pulse_qualification: List[PulseResolvedReport]
    average_vs_pulse_comparison: List[Dict[str, Any]]
    waterfall_losses_mj: Dict[str, float]
    parameter_provenance: Dict[str, Any]
    fault_summary: List[str] = field(default_factory=list)

    def verify_conservation(self) -> None:
        """Verify global conservation, stage monotonicity, and closed PMU balance."""
        verify_conservation(self)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize full result to a plain dictionary for strict JSON export."""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """Serialize to strict RFC 8259 JSON (rejecting NaN, Infinity, -Infinity)."""
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)


def verify_conservation(result: EnergyBudgetResult) -> None:
    """Enforce global physics invariants and exact accounting closure across all 5 layers."""
    numeric_fields = (
        ("total_mechanical_input_j", result.total_mechanical_input_j),
        ("athlete_mechanical_work_budget_j", result.athlete_mechanical_work_budget_j),
        ("total_raw_harvested_j", result.total_raw_harvested_j),
        ("teng_raw_j", result.teng_raw_j),
        ("piezo_raw_j", result.piezo_raw_j),
        ("rectified_j", result.rectified_j),
        ("routed_j", result.routed_j),
        ("useful_bypass_j", result.useful_bypass_j),
        ("retained_stored_j", result.retained_stored_j),
        ("offload_delivered_j", result.offload_delivered_j),
        ("storage_loss_j", result.storage_loss_j),
        ("offload_intake_j", result.offload_intake_j),
        ("regulated_output_j", result.regulated_output_j),
        ("useful_energy_j", result.useful_energy_j),
        ("total_electrical_losses_j", result.total_electrical_losses_j),
        ("wearable_rail_energy_j", result.wearable_rail_energy_j),
        ("wearable_rail_avg_power_mw", result.wearable_rail_avg_power_mw),
        ("board_rail_energy_j", result.board_rail_energy_j),
        ("board_rail_window_avg_power_mw", result.board_rail_window_avg_power_mw),
        ("board_rail_session_avg_power_mw", result.board_rail_session_avg_power_mw),
        ("regulated_avg_power_mw", result.regulated_avg_power_mw),
        ("useful_avg_power_mw", result.useful_avg_power_mw),
        ("end_to_end_efficiency", result.end_to_end_efficiency),
        ("harvest_to_output_efficiency", result.harvest_to_output_efficiency),
    )
    for name, val in numeric_fields:
        validate_finite_non_negative(val, name)

    # Verify rail isolation & causal boundary: wearable rail receives ONLY bypass energy
    if abs(result.wearable_rail_energy_j - result.useful_bypass_j) > EPS:
        raise EnergyConservationError(
            f"Wearable rail energy ({result.wearable_rail_energy_j}) != useful_bypass_j ({result.useful_bypass_j})"
        )
    if abs(result.board_rail_energy_j - result.regulated_output_j) > EPS:
        raise EnergyConservationError(
            f"Board rail energy ({result.board_rail_energy_j}) != regulated_output_j ({result.regulated_output_j})"
        )
    if not result.profile.bypass_to_sense and result.wearable_rail_energy_j > EPS:
        raise EnergyConservationError(
            "Causality violation: wearable rail received non-zero energy with bypass_to_sense disabled."
        )

    # 1. Verify each layer strictly obeys input == output + bypass + retained + loss
    for layer in result.layers:
        accounted = (
            layer.output_energy_j
            + layer.useful_bypass_j
            + layer.retained_energy_j
            + layer.loss_energy_j
        )
        if abs(accounted - layer.input_energy_j) > EPS:
            raise EnergyConservationError(
                f"Layer '{layer.stage_name}' ledger mismatch: "
                f"input={layer.input_energy_j:.12g} vs accounted={accounted:.12g}"
            )
        if not (0.0 <= layer.efficiency <= 1.0):
            raise EnergyConservationError(
                f"Layer '{layer.stage_name}' efficiency out of [0, 1]: {layer.efficiency}"
            )

    # 2. Verify mechanical work & anatomical zone bounds (no double-counting / over-unity)
    zone_total_j = sum(result.zone_contributions_mj.values()) / 1000.0
    if abs(zone_total_j - result.total_raw_harvested_j) > 1e-9:
        raise EnergyConservationError(
            f"Zone harvest sum ({zone_total_j:.9g} J) != raw harvested ({result.total_raw_harvested_j:.9g} J)"
        )
    if result.total_raw_harvested_j > result.total_mechanical_input_j + EPS:
        raise EnergyConservationError(
            f"Raw electrical harvest ({result.total_raw_harvested_j} J) exceeds "
            f"transducer mechanical input ({result.total_mechanical_input_j} J)"
        )
    if result.total_raw_harvested_j > result.athlete_mechanical_work_budget_j + EPS:
        raise EnergyConservationError(
            f"Raw electrical harvest ({result.total_raw_harvested_j} J) exceeds "
            f"athlete mechanical work budget ({result.athlete_mechanical_work_budget_j} J)"
        )

    # 3. Verify closed balance at the storage/PMU node:
    # input_to_pmu_j == stored_delta_j + useful_bypass_j + storage_loss_j + offload_delivered_j
    pmu_rhs = (
        result.retained_stored_j
        + result.useful_bypass_j
        + result.storage_loss_j
        + result.offload_delivered_j
    )
    if abs(result.routed_j - pmu_rhs) > EPS:
        raise EnergyConservationError(
            f"PMU/storage closed balance failed: routed_in={result.routed_j:.12g} J vs "
            f"retained({result.retained_stored_j:.12g}) + bypass({result.useful_bypass_j:.12g}) + "
            f"loss({result.storage_loss_j:.12g}) + offload({result.offload_delivered_j:.12g}) = {pmu_rhs:.12g} J"
        )

    # 4. Verify three-category electrical accounting closure:
    # raw_harvested == useful_energy + retained_stored + total_electrical_losses
    elec_rhs = result.useful_energy_j + result.retained_stored_j + result.total_electrical_losses_j
    if abs(result.total_raw_harvested_j - elec_rhs) > EPS:
        raise EnergyConservationError(
            f"Electrical accounting closure failed: raw={result.total_raw_harvested_j:.12g} J vs "
            f"useful({result.useful_energy_j:.12g}) + retained({result.retained_stored_j:.12g}) + "
            f"losses({result.total_electrical_losses_j:.12g}) = {elec_rhs:.12g} J"
        )

    # 5. Verify overall efficiency bounds and strict JSON serializability
    if not (0.0 <= result.end_to_end_efficiency <= 1.0):
        raise EnergyConservationError(
            f"end_to_end_efficiency out of bounds: {result.end_to_end_efficiency}"
        )
    if not (0.0 <= result.harvest_to_output_efficiency <= 1.0):
        raise EnergyConservationError(
            f"harvest_to_output_efficiency out of bounds: {result.harvest_to_output_efficiency}"
        )
    json.dumps(result.to_dict(), allow_nan=False)
