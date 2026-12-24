"""Athlete-first coupled hardware zone optimizer & multi-scenario Pareto solver (V3).

Evaluates anatomical harvesting subsets across ALL 13 modular TENG and PVDF piezo zones
with genuine multi-layer physical coupling:
- Zone activation gates raw TENG & Piezo harvesting and force-partitioned mechanical work
  (never double-counting ground reaction or upper-limb swing forces).
- Suite zone presence alters shared wiring harness topology (`shoe_internal`, `lower_leg`,
  `upper_torso`, `upper_limb`), leg bus resistance (`LEG_BUS_LENGTH_M` effective length),
  ankle coupler mass & loss exposure, total added athlete mass, and modeled stiffness fit coupling.
- Evaluates feasibility across multi-scenario environmental uncertainty suites (nominal,
  sweat/humidity/wash aged, and corroded/cell-faulted scenarios) rather than nominal point runs.
- Explicitly labels stiffness, comfort, and thermal burden metrics as modeled proxies, NOT
  measured human-subjects ergonomics.
- Supports exact exhaustive Pareto verification over candidate zone subsets.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Literal, Optional, Sequence, Tuple

if TYPE_CHECKING:
    from kinetic_mesh.calibration import AdmissibleParameterSet, CalibratedParameterVector
    from kinetic_mesh.scheduler import ScheduledTaskSpec

import numpy as np

from kinetic_mesh.failure_modes import FaultConfig
from kinetic_mesh.layers.offload import simulate_ground_offload
from kinetic_mesh.layers.piezoelectric import (
    MAX_SIMULATED_PULSES,
    PIEZO_MATERIAL_FACTORS,
    PIEZO_ZONE_SPECS,
    _compute_zone_force_allocations,
    compute_athlete_mechanical_work_budget_j,
)
from kinetic_mesh.layers.routing import (
    ANKLE_COUPLER_BASE_EFF,
    BUS_MATERIAL_SPECS,
    EQUIVALENT_BUS_LOAD_IMPEDANCE_OHM,
    PIEZO_RECTIFIER_BASE_EFF,
    SHOE_INTERNAL_TRACE_EFF,
    TENG_RECTIFIER_BASE_EFF,
    _single_bus_conductance,
)
from kinetic_mesh.layers.storage import simulate_storage_layer
from kinetic_mesh.layers.triboelectric import (
    BASE_MECH_WORK_J_PER_CYCLE_CM2,
    BASE_TENG_CONVERSION_EFF,
    MAX_WASH_RETENTION_FLOOR,
    MOISTURE_ATTENUATION_COEFF,
    REFERENCE_STRIDE_HZ,
    TENG_PAIR_FACTORS,
    TENG_ZONE_SPECS,
    WASH_AGING_RATE_PER_CYCLE,
)
from kinetic_mesh.models import EPS, EnergyConservationError, MotionProfile, OffloadMode

ProxyStatus = Literal["modeled_uncalibrated_proxy"]


@dataclass(frozen=True)
class AnatomicalZoneSpec:
    """Anatomical harvesting module metadata & modeled athlete burden proxies."""

    zone_id: str
    layer: Literal["teng", "piezo"]
    zone_name: str
    location: Literal["suit", "shoe"]
    routing_tier: Literal["shoe_internal", "lower_leg", "hip_torso", "upper_limb"]
    mass_g: float
    stiffness_index: float           # Modeled movement resistance proxy [0..10]
    thermal_burden_index: float      # Modeled sweat/thermal occlusion proxy [0..10]
    base_harvest_factor: float       # Relative normalized yield indicator (reference only)
    module_cost_usd: float           # Modeled modular replacement BOM proxy
    proxy_status: ProxyStatus = "modeled_uncalibrated_proxy"


ANATOMICAL_ZONES: Dict[str, AnatomicalZoneSpec] = {
    # --- Layer 2a: Modular Suit TENG Zones (5) ---
    "teng:thighs": AnatomicalZoneSpec(
        zone_id="teng:thighs",
        layer="teng",
        zone_name="thighs",
        location="suit",
        routing_tier="lower_leg",
        mass_g=16.0,
        stiffness_index=2.2,
        thermal_burden_index=3.0,
        base_harvest_factor=1.00,
        module_cost_usd=18.0,
    ),
    "teng:torso_side_panels": AnatomicalZoneSpec(
        zone_id="teng:torso_side_panels",
        layer="teng",
        zone_name="torso_side_panels",
        location="suit",
        routing_tier="hip_torso",
        mass_g=15.0,
        stiffness_index=1.8,
        thermal_burden_index=3.4,
        base_harvest_factor=0.72,
        module_cost_usd=17.0,
    ),
    "teng:upper_arms": AnatomicalZoneSpec(
        zone_id="teng:upper_arms",
        layer="teng",
        zone_name="upper_arms",
        location="suit",
        routing_tier="upper_limb",
        mass_g=11.0,
        stiffness_index=2.0,
        thermal_burden_index=2.3,
        base_harvest_factor=0.58,
        module_cost_usd=14.0,
    ),
    "teng:shoulder_seams": AnatomicalZoneSpec(
        zone_id="teng:shoulder_seams",
        layer="teng",
        zone_name="shoulder_seams",
        location="suit",
        routing_tier="upper_limb",
        mass_g=9.5,
        stiffness_index=2.4,
        thermal_burden_index=1.9,
        base_harvest_factor=0.45,
        module_cost_usd=13.0,
    ),
    "teng:inner_knee": AnatomicalZoneSpec(
        zone_id="teng:inner_knee",
        layer="teng",
        zone_name="inner_knee",
        location="suit",
        routing_tier="lower_leg",
        mass_g=8.5,
        stiffness_index=3.4,
        thermal_burden_index=2.1,
        base_harvest_factor=0.48,
        module_cost_usd=12.0,
    ),
    # --- Layer 2b: Suit PVDF Piezo Zones (5) ---
    "piezo:knees": AnatomicalZoneSpec(
        zone_id="piezo:knees",
        layer="piezo",
        zone_name="knees",
        location="suit",
        routing_tier="lower_leg",
        mass_g=9.0,
        stiffness_index=3.8,
        thermal_burden_index=1.6,
        base_harvest_factor=0.55,
        module_cost_usd=16.0,
    ),
    "piezo:hips": AnatomicalZoneSpec(
        zone_id="piezo:hips",
        layer="piezo",
        zone_name="hips",
        location="suit",
        routing_tier="hip_torso",
        mass_g=8.5,
        stiffness_index=2.8,
        thermal_burden_index=1.5,
        base_harvest_factor=0.40,
        module_cost_usd=15.0,
    ),
    "piezo:shoulders": AnatomicalZoneSpec(
        zone_id="piezo:shoulders",
        layer="piezo",
        zone_name="shoulders",
        location="suit",
        routing_tier="upper_limb",
        mass_g=7.5,
        stiffness_index=3.2,
        thermal_burden_index=1.2,
        base_harvest_factor=0.22,
        module_cost_usd=14.0,
    ),
    "piezo:elbows": AnatomicalZoneSpec(
        zone_id="piezo:elbows",
        layer="piezo",
        zone_name="elbows",
        location="suit",
        routing_tier="upper_limb",
        mass_g=6.5,
        stiffness_index=3.5,
        thermal_burden_index=1.0,
        base_harvest_factor=0.16,
        module_cost_usd=13.0,
    ),
    "piezo:lower_back": AnatomicalZoneSpec(
        zone_id="piezo:lower_back",
        layer="piezo",
        zone_name="lower_back",
        location="suit",
        routing_tier="hip_torso",
        mass_g=8.0,
        stiffness_index=2.2,
        thermal_burden_index=2.0,
        base_harvest_factor=0.20,
        module_cost_usd=14.0,
    ),
    # --- Layer 2b: Footwear PVDF Piezo Zones (3) ---
    "piezo:heel": AnatomicalZoneSpec(
        zone_id="piezo:heel",
        layer="piezo",
        zone_name="heel",
        location="shoe",
        routing_tier="shoe_internal",
        mass_g=7.0,
        stiffness_index=1.1,
        thermal_burden_index=0.6,
        base_harvest_factor=1.35,
        module_cost_usd=14.0,
    ),
    "piezo:metatarsal_head": AnatomicalZoneSpec(
        zone_id="piezo:metatarsal_head",
        layer="piezo",
        zone_name="metatarsal_head",
        location="shoe",
        routing_tier="shoe_internal",
        mass_g=5.5,
        stiffness_index=1.3,
        thermal_burden_index=0.5,
        base_harvest_factor=0.95,
        module_cost_usd=12.0,
    ),
    "piezo:lateral_forefoot": AnatomicalZoneSpec(
        zone_id="piezo:lateral_forefoot",
        layer="piezo",
        zone_name="lateral_forefoot",
        location="shoe",
        routing_tier="shoe_internal",
        mass_g=4.5,
        stiffness_index=1.2,
        thermal_burden_index=0.4,
        base_harvest_factor=0.65,
        module_cost_usd=11.0,
    ),
}

ALL_ZONE_IDS: Tuple[str, ...] = tuple(ANATOMICAL_ZONES.keys())

# Assumed shared hardware & wiring parameters (documented in provenance.py)
SHOE_INTERNAL_HARNESS_MASS_G = 3.5
LOWER_LEG_HARNESS_MASS_G = 9.0
HIP_TORSO_HARNESS_MASS_G = 14.5
UPPER_LIMB_HARNESS_MASS_G = 19.5
ANKLE_COUPLER_MASS_G = 7.5
MINIMAL_WEARABLE_STORAGE_MASS_G = 6.0
FULL_HYBRID_STORAGE_MASS_G = 22.0


@dataclass(frozen=True)
class OptimizationScenario:
    """Named operating condition (biomechanical profile + environmental/fault state)."""

    name: str
    profile: MotionProfile
    faults: FaultConfig
    offload_mode: OffloadMode = "direct"


@dataclass(frozen=True)
class ScenarioOutcome:
    """Single-scenario evaluation metrics for a zone configuration."""

    scenario_name: str
    raw_harvested_j: float
    routed_to_shoe_j: float
    useful_energy_j: float
    wearable_rail_energy_j: float
    board_rail_energy_j: float
    useful_avg_power_mw: float
    wearable_avg_power_mw: float
    fault_state: str
    feasible: bool
    shortfall_reason: str


@dataclass(frozen=True)
class DesignCandidate:
    """Evaluated multi-zone hardware configuration with coupled mass/topology/burden metrics."""

    zone_ids: Tuple[str, ...]
    n_zones: int
    zone_mass_g: float
    wiring_and_coupler_mass_g: float
    storage_mass_g: float
    total_mass_g: float
    effective_bus_length_m: float
    ankle_coupler_required: bool
    routing_topology_label: str
    stiffness_proxy_score: float
    thermal_burden_proxy_score: float
    comfort_proxy_score: float
    burden_proxy_status: ProxyStatus
    worst_case_useful_energy_j: float
    worst_case_avg_power_mw: float
    worst_case_wearable_energy_j: float
    worst_case_wearable_avg_mw: float
    mean_useful_energy_j: float
    feasible_all_scenarios: bool
    scenario_outcomes: List[ScenarioOutcome]


@dataclass(frozen=True)
class OptimizationReport:
    """Multi-scenario athlete-first Pareto frontier report with matched baselines."""

    config_hash: str
    scenario_names: List[str]
    target_energy_j: Optional[float]
    target_avg_mw: Optional[float]
    rail_target: Literal["total_useful", "wearable_bypass"]
    total_candidates_evaluated: int
    feasible_count: int
    infeasible_count: int
    failure_mode_breakdown: Dict[str, int]
    pareto_frontier: List[DesignCandidate]
    recommended_min_config: Optional[DesignCandidate]
    best_infeasible_candidate: Optional[DesignCandidate]
    matched_full_mesh_baseline: DesignCandidate
    matched_shoe_only_baseline: DesignCandidate
    proxy_warning: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize strictly finite JSON-safe optimization report."""
        return {
            "config_hash": self.config_hash,
            "scenario_names": list(self.scenario_names),
            "target_energy_j": self.target_energy_j,
            "target_avg_mw": self.target_avg_mw,
            "rail_target": self.rail_target,
            "total_candidates_evaluated": self.total_candidates_evaluated,
            "feasible_count": self.feasible_count,
            "infeasible_count": self.infeasible_count,
            "failure_mode_breakdown": dict(self.failure_mode_breakdown),
            "pareto_frontier": [asdict(c) for c in self.pareto_frontier],
            "recommended_min_config": (
                asdict(self.recommended_min_config) if self.recommended_min_config else None
            ),
            "best_infeasible_candidate": (
                asdict(self.best_infeasible_candidate) if self.best_infeasible_candidate else None
            ),
            "matched_full_mesh_baseline": asdict(self.matched_full_mesh_baseline),
            "matched_shoe_only_baseline": asdict(self.matched_shoe_only_baseline),
            "proxy_warning": self.proxy_warning,
        }


def build_default_uncertainty_scenarios(
    base_profile: MotionProfile,
    base_faults: Optional[FaultConfig] = None,
    offload_mode: OffloadMode = "direct",
) -> List[OptimizationScenario]:
    """Construct canonical 3-scenario uncertainty envelope from a baseline athlete profile."""
    flt = base_faults or FaultConfig()
    scen_nom = OptimizationScenario(name="nominal", profile=base_profile, faults=flt, offload_mode=offload_mode)

    scen_humid = OptimizationScenario(
        name="sweat_humid_aged30",
        profile=replace(
            base_profile,
            humidity_rh=max(base_profile.humidity_rh, 0.88),
            sweat_level=max(base_profile.sweat_level, 0.85),
            wash_cycles=max(base_profile.wash_cycles, 30),
            flex_cycles=max(base_profile.flex_cycles, 100_000),
            encapsulation_protection=min(base_profile.encapsulation_protection, 0.62),
        ),
        faults=flt,
        offload_mode=offload_mode,
    )

    scen_fault = OptimizationScenario(
        name="corroded_coupler_and_cadence_drop",
        profile=replace(
            base_profile,
            stride_freq_hz=base_profile.stride_freq_hz * 0.85,
            arm_swing_intensity=base_profile.arm_swing_intensity * 0.85,
            wash_cycles=max(base_profile.wash_cycles, 20),
            flex_cycles=max(base_profile.flex_cycles, 75_000),
        ),
        faults=replace(
            flt,
            ankle_coupler_corrosion_ohm=max(flt.ankle_coupler_corrosion_ohm, 18.0),
        ),
        offload_mode=offload_mode,
    )
    return [scen_nom, scen_humid, scen_fault]


def _derive_coupled_hardware_topology(
    selected: Sequence[str],
    include_full_hybrid_storage: bool,
) -> Dict[str, Any]:
    """Derive shared harness mass, series bus length, coupler need, and proxy burdens."""
    for zid in selected:
        if zid not in ANATOMICAL_ZONES:
            raise ValueError(f"Unknown anatomical zone '{zid}'. Valid: {sorted(ANATOMICAL_ZONES)}")

    specs = [ANATOMICAL_ZONES[z] for z in selected]
    zone_mass = sum(s.mass_g for s in specs)
    stiffness_raw = sum(s.stiffness_index for s in specs)
    thermal_raw = sum(s.thermal_burden_index for s in specs)

    tiers = {s.routing_tier for s in specs}
    has_shoe = "shoe_internal" in tiers
    has_suit = any(t != "shoe_internal" for t in tiers)

    wiring_mass_g = 0.0
    bus_length_m = 0.0
    coupler_required = False
    coupler_stiff = 0.0
    coupler_thermal = 0.0

    if has_shoe:
        wiring_mass_g += SHOE_INTERNAL_HARNESS_MASS_G
    if "upper_limb" in tiers:
        bus_length_m = 1.45
        wiring_mass_g += UPPER_LIMB_HARNESS_MASS_G
        topo_label = "full_upper_torso_leg_bus"
    elif "hip_torso" in tiers:
        bus_length_m = 1.15
        wiring_mass_g += HIP_TORSO_HARNESS_MASS_G
        topo_label = "torso_hip_to_ankle_bus"
    elif "lower_leg" in tiers:
        bus_length_m = 0.85
        wiring_mass_g += LOWER_LEG_HARNESS_MASS_G
        topo_label = "lower_leg_bus_only"
    elif has_shoe:
        bus_length_m = 0.0
        topo_label = "shoe_internal_only"
    else:
        bus_length_m = 0.0
        topo_label = "none"

    if has_suit:
        coupler_required = True
        wiring_mass_g += ANKLE_COUPLER_MASS_G
        coupler_stiff = 0.8
        coupler_thermal = 0.6

    storage_mass_g = FULL_HYBRID_STORAGE_MASS_G if include_full_hybrid_storage else MINIMAL_WEARABLE_STORAGE_MASS_G
    total_mass_g = zone_mass + wiring_mass_g + storage_mass_g

    stiffness_proxy = stiffness_raw + coupler_stiff + (0.04 * wiring_mass_g if has_suit else 0.0)
    thermal_proxy = thermal_raw + coupler_thermal
    # Modeled dimensionless comfort proxy [0..100], higher = more comfortable (uncalibrated)
    comfort_proxy = max(0.0, 100.0 - (1.8 * stiffness_proxy + 1.4 * thermal_proxy + 0.15 * total_mass_g))

    return {
        "zone_mass_g": zone_mass,
        "wiring_mass_g": wiring_mass_g,
        "storage_mass_g": storage_mass_g,
        "total_mass_g": total_mass_g,
        "bus_length_m": bus_length_m,
        "coupler_required": coupler_required,
        "topo_label": topo_label,
        "stiffness_proxy": stiffness_proxy,
        "thermal_proxy": thermal_proxy,
        "comfort_proxy": comfort_proxy,
    }


@dataclass
class _PrecomputedScenarioPhysics:
    """Invariant per-scenario deterministic zone yields prior to zone-mask & topology coupling."""

    scenario: OptimizationScenario
    eff_profile: MotionProfile
    teng_zone_mech_base_j: Dict[str, float]
    teng_zone_elec_base_j: Dict[str, float]
    piezo_zone_mech_j: Dict[str, float]
    piezo_zone_elec_j: Dict[str, float]
    pulse_overshoot_fraction: float
    peak_pulse_power_base_mw: float
    teng_rect_eff: float
    piezo_rect_eff: float
    suit_bus_eff_base: float  # Excluding bus length scaling (recomputed cleanly from bus_length_m!)
    single_bus_ohm_per_m_fatigued: float


def _precompute_scenario(scenario: OptimizationScenario) -> _PrecomputedScenarioPhysics:
    p = scenario.profile
    flt = scenario.faults
    eff_h = flt.humidity_override if flt.humidity_override is not None else p.humidity_rh
    eff_s = flt.sweat_override if flt.sweat_override is not None else p.sweat_level
    eff_profile = replace(p, humidity_rh=eff_h, sweat_level=eff_s)

    # TENG deterministic base per zone (normalized at garment_fit_factor=1.0 so hardware stiffness fits multiply cleanly)
    cycle_freq_hz = max(0.0, 0.5 * eff_profile.stride_freq_hz + 0.35 * eff_profile.lateral_cut_intensity)
    total_cycles = cycle_freq_hz * eff_profile.duration_s
    cadence_norm = min(1.5, eff_profile.stride_freq_hz / REFERENCE_STRIDE_HZ)
    pair_factor = TENG_PAIR_FACTORS[eff_profile.teng_pair]
    raw_m = 0.45 * eff_profile.humidity_rh + 0.55 * eff_profile.sweat_level
    moist_factor = math.exp(-MOISTURE_ATTENUATION_COEFF * raw_m * (1.0 - eff_profile.encapsulation_protection))
    wash_ret = max(MAX_WASH_RETENTION_FLOOR, 1.0 - WASH_AGING_RATE_PER_CYCLE * eff_profile.wash_cycles)

    fault_map: Dict[str, int] = {}
    for cf in flt.disabled_teng_cells:
        fault_map[cf.zone] = fault_map.get(cf.zone, 0) + 1

    teng_mech: Dict[str, float] = {}
    teng_elec: Dict[str, float] = {}
    for zn, spec in TENG_ZONE_SPECS.items():
        w0, w1, w2 = spec.motion_weights
        drive = max(0.0, min(1.6, w0 * cadence_norm + w1 * eff_profile.arm_swing_intensity + w2 * eff_profile.torso_rotation_intensity))
        m_unit_j = spec.total_area_cm2 * BASE_MECH_WORK_J_PER_CYCLE_CM2 * drive * total_cycles
        active_frac = max(0, spec.cells - fault_map.get(zn, 0)) / spec.cells
        eff = BASE_TENG_CONVERSION_EFF * pair_factor * spec.micro_texture_gain * moist_factor * wash_ret
        teng_mech[zn] = m_unit_j
        teng_elec[zn] = m_unit_j * eff * active_frac

    # Piezo deterministic force partition + precomputed RNG draws ONCE per scenario
    alloc_n, _ = _compute_zone_force_allocations(eff_profile)
    ev_rate = max(0.0, eff_profile.stride_freq_hz + 1.5 * eff_profile.jump_rate_hz)
    tot_evs = ev_rate * eff_profile.duration_s
    if tot_evs <= 0.0:
        mults = np.zeros(1, dtype=float)
        ev_scale = 0.0
    else:
        n_samp = min(MAX_SIMULATED_PULSES, max(1, int(round(tot_evs))))
        ev_scale = tot_evs / n_samp
        if eff_profile.impact_variance > 0.0:
            rng = np.random.default_rng(eff_profile.random_seed)
            s2 = math.log(1.0 + eff_profile.impact_variance ** 2)
            mults = rng.lognormal(mean=-0.5 * s2, sigma=math.sqrt(s2), size=n_samp)
            if n_samp >= 50:
                mults = np.clip(mults, 0.15, 4.5)
        else:
            mults = np.ones(n_samp, dtype=float)

    overshoot_mask = mults > 1.8
    overshoot = (
        float(np.sum(np.maximum(0.0, mults - 1.8) * overshoot_mask) / np.sum(mults))
        if float(np.sum(mults)) > 0.0
        else 0.0
    )
    mat_factor = PIEZO_MATERIAL_FACTORS[eff_profile.piezo_material]
    pf_counts: Dict[str, int] = {}
    for pf in flt.piezo_faults:
        pf_counts[pf.zone] = pf_counts.get(pf.zone, 0) + pf.failed_elements

    pie_mech: Dict[str, float] = {}
    pie_elec: Dict[str, float] = {}
    for zn, spec in PIEZO_ZONE_SPECS.items():
        pf_vec = alloc_n[zn] * mults
        strokes = np.minimum(spec.max_stroke_m, spec.compliance_stroke_coeff_m_per_n * pf_vec)
        c_scale = 0.5 * (spec.n_series * spec.n_parallel) * 0.25
        zm_j = float(np.sum(0.5 * pf_vec * strokes * c_scale)) * ev_scale
        surv = max(0, spec.n_parallel - pf_counts.get(zn, 0)) / spec.n_parallel
        ze_j = zm_j * (spec.conversion_efficiency * mat_factor) * surv
        pie_mech[zn] = zm_j
        pie_elec[zn] = ze_j

    teng_rect = TENG_RECTIFIER_BASE_EFF * max(0.60, 1.0 - 0.35 * overshoot)
    piezo_rect = PIEZO_RECTIFIER_BASE_EFF * max(0.65, 1.0 - 0.30 * overshoot)
    mat = BUS_MATERIAL_SPECS[eff_profile.bus_material]
    fat = 1.0 + mat.wash_fatigue_per_cycle * eff_profile.wash_cycles + mat.flex_fatigue_per_10k_cycles * (eff_profile.flex_cycles / 10_000.0)
    ohm_per_m = mat.base_resistance_ohm_per_m * fat
    max_mult = float(np.max(mults)) if tot_evs > 0.0 else 0.0

    return _PrecomputedScenarioPhysics(
        scenario=scenario,
        eff_profile=eff_profile,
        teng_zone_mech_base_j=teng_mech,
        teng_zone_elec_base_j=teng_elec,
        piezo_zone_mech_j=pie_mech,
        piezo_zone_elec_j=pie_elec,
        pulse_overshoot_fraction=overshoot,
        peak_pulse_power_base_mw=max_mult * 3.5,
        teng_rect_eff=teng_rect,
        piezo_rect_eff=piezo_rect,
        suit_bus_eff_base=max(0.0, 1.0 - mat.base_leakage_fraction) * ANKLE_COUPLER_BASE_EFF,
        single_bus_ohm_per_m_fatigued=ohm_per_m,
    )


def _evaluate_candidate_with_precomputed(
    *,
    selected_zones: Tuple[str, ...],
    precomputed: Sequence[_PrecomputedScenarioPhysics],
    target_energy_j: Optional[float],
    target_avg_mw: Optional[float],
    rail_target: Literal["total_useful", "wearable_bypass"],
    include_full_hybrid_storage: bool,
    early_exit_if_infeasible: bool = False,
) -> DesignCandidate:
    topo = _derive_coupled_hardware_topology(selected_zones, include_full_hybrid_storage)
    zone_set = set(selected_zones)

    outcomes: List[ScenarioOutcome] = []
    all_ok = True
    worst_useful_j = float("inf")
    worst_avg_mw = float("inf")
    worst_wear_j = float("inf")
    worst_wear_mw = float("inf")
    sum_useful_j = 0.0

    for pre in precomputed:
        prof = pre.eff_profile
        flt = pre.scenario.faults
        # Couple garment stiffness compliance & athlete hardware mass cleanly (preserve zero/poor fit!)
        mass_kg = prof.athlete_mass_kg + topo["total_mass_g"] / 1000.0
        stiffness_coupling = max(0.75, 1.0 - 0.004 * topo["stiffness_proxy"])
        eff_fit = max(0.0, min(1.0, prof.garment_fit_factor)) * stiffness_coupling
        prof_coupled = replace(prof, athlete_mass_kg=mass_kg, garment_fit_factor=eff_fit)
        work_budget_j = compute_athlete_mechanical_work_budget_j(prof_coupled)

        teng_mech_sum = 0.0
        teng_raw = 0.0
        piezo_mech_sum = 0.0
        suit_piezo_raw = 0.0
        shoe_piezo_raw = 0.0
        zone_contrib: Dict[str, float] = {}

        for zid in selected_zones:
            spec = ANATOMICAL_ZONES[zid]
            if spec.layer == "teng":
                zm = pre.teng_zone_mech_base_j[spec.zone_name] * eff_fit
                ze = pre.teng_zone_elec_base_j[spec.zone_name] * eff_fit
                teng_mech_sum += zm
                teng_raw += ze
                zone_contrib[zid] = ze
            else:
                zm = pre.piezo_zone_mech_j[spec.zone_name]
                ze = pre.piezo_zone_elec_j[spec.zone_name]
                piezo_mech_sum += zm
                zone_contrib[zid] = ze
                if spec.location == "shoe":
                    shoe_piezo_raw += ze
                else:
                    suit_piezo_raw += ze

        tot_mech = teng_mech_sum + piezo_mech_sum
        tot_raw = teng_raw + suit_piezo_raw + shoe_piezo_raw
        if tot_mech > work_budget_j + EPS or tot_raw > work_budget_j + EPS:
            raise EnergyConservationError("Optimizer zone subset exceeded athlete work budget")

        rect_suit_j = teng_raw * pre.teng_rect_eff + suit_piezo_raw * pre.piezo_rect_eff
        rect_shoe_j = shoe_piezo_raw * pre.piezo_rect_eff

        # Coupled topology bus resistance from actual active wiring tier
        if not topo["coupler_required"] or rect_suit_j == 0.0:
            suit_delivered_j = 0.0
            fault_state = "NOMINAL_SHOE_ONLY" if not topo["coupler_required"] else "NOMINAL"
        else:
            single_bus_ohm = max(0.05, pre.single_bus_ohm_per_m_fatigued * topo["bus_length_m"])
            g_l = _single_bus_conductance("left_leg_bus", single_bus_ohm, flt)
            g_r = _single_bus_conductance("right_leg_bus", single_bus_ohm, flt)
            g_tot = g_l + g_r
            if g_tot <= 0.0 or flt.ankle_coupler_disconnected:
                suit_delivered_j = 0.0
                fault_state = "ISOLATED_TOTAL_BUS_LOSS" if g_tot <= 0.0 else "ISOLATED_ANKLE_DISCONNECT"
            else:
                eff_ohm = (1.0 / g_tot) + flt.ankle_coupler_corrosion_ohm
                ohm_eff = EQUIVALENT_BUS_LOAD_IMPEDANCE_OHM / (EQUIVALENT_BUS_LOAD_IMPEDANCE_OHM + eff_ohm)
                suit_delivered_j = rect_suit_j * ohm_eff * pre.suit_bus_eff_base
                fault_state = (
                    "DEGRADED_SINGLE_BUS"
                    if flt.cracked_buses
                    else ("DEGRADED_CORRODED_COUPLER" if flt.ankle_coupler_corrosion_ohm > 0.0 else "NOMINAL")
                )

        shoe_delivered_j = rect_shoe_j * SHOE_INTERNAL_TRACE_EFF
        routed_j = suit_delivered_j + shoe_delivered_j

        avg_p_mw = ((suit_piezo_raw + shoe_piezo_raw) * 1000.0) / prof.duration_s
        peak_mw = max(avg_p_mw, avg_p_mw * pre.peak_pulse_power_base_mw) if pre.peak_pulse_power_base_mw > 0 else avg_p_mw

        storage_out = simulate_storage_layer(
            prof_coupled,
            routed_energy_j=routed_j,
            peak_pulse_power_mw=peak_mw,
            zone_contributions_j=zone_contrib,
        )
        offload_out = simulate_ground_offload(
            offload_delivered_j=storage_out.offload_delivered_j,
            mode=pre.scenario.offload_mode,
            faults=flt,
        )

        wear_j = storage_out.useful_bypass_j
        board_j = offload_out.regulated_output_j
        useful_j = wear_j + board_j
        useful_mw = (useful_j * 1000.0) / prof.duration_s
        wear_mw = (wear_j * 1000.0) / prof.duration_s

        metric_j = wear_j if rail_target == "wearable_bypass" else useful_j
        metric_mw = wear_mw if rail_target == "wearable_bypass" else useful_mw

        ok_scen = True
        reasons: List[str] = []
        if target_energy_j is not None and metric_j + EPS < target_energy_j:
            ok_scen = False
            reasons.append(f"energy {metric_j:.4f} J < {target_energy_j:.4f} J")
        if target_avg_mw is not None and metric_mw + 1e-9 < target_avg_mw:
            ok_scen = False
            reasons.append(f"avg_mw {metric_mw:.4f} mW < {target_avg_mw:.4f} mW")
        if not zone_set:
            ok_scen = False
            reasons.append("empty zone set")

        if not ok_scen:
            all_ok = False
            if early_exit_if_infeasible:
                worst_useful_j = min(worst_useful_j, useful_j)
                worst_avg_mw = min(worst_avg_mw, useful_mw)
                worst_wear_j = min(worst_wear_j, wear_j)
                worst_wear_mw = min(worst_wear_mw, wear_mw)
                sum_useful_j += useful_j
                return DesignCandidate(
                    zone_ids=tuple(sorted(selected_zones)),
                    n_zones=len(selected_zones),
                    zone_mass_g=topo["zone_mass_g"],
                    wiring_and_coupler_mass_g=topo["wiring_mass_g"],
                    storage_mass_g=topo["storage_mass_g"],
                    total_mass_g=topo["total_mass_g"],
                    effective_bus_length_m=topo["bus_length_m"],
                    ankle_coupler_required=topo["coupler_required"],
                    routing_topology_label=topo["topo_label"],
                    stiffness_proxy_score=round(topo["stiffness_proxy"], 4),
                    thermal_burden_proxy_score=round(topo["thermal_proxy"], 4),
                    comfort_proxy_score=round(topo["comfort_proxy"], 4),
                    burden_proxy_status="modeled_uncalibrated_proxy",
                    worst_case_useful_energy_j=worst_useful_j,
                    worst_case_avg_power_mw=worst_avg_mw,
                    worst_case_wearable_energy_j=worst_wear_j,
                    worst_case_wearable_avg_mw=worst_wear_mw,
                    mean_useful_energy_j=sum_useful_j,
                    feasible_all_scenarios=False,
                    scenario_outcomes=outcomes,
                )
        worst_useful_j = min(worst_useful_j, useful_j)
        worst_avg_mw = min(worst_avg_mw, useful_mw)
        worst_wear_j = min(worst_wear_j, wear_j)
        worst_wear_mw = min(worst_wear_mw, wear_mw)
        sum_useful_j += useful_j

        outcomes.append(
            ScenarioOutcome(
                scenario_name=pre.scenario.name,
                raw_harvested_j=tot_raw,
                routed_to_shoe_j=routed_j,
                useful_energy_j=useful_j,
                wearable_rail_energy_j=wear_j,
                board_rail_energy_j=board_j,
                useful_avg_power_mw=useful_mw,
                wearable_avg_power_mw=wear_mw,
                fault_state=fault_state,
                feasible=ok_scen,
                shortfall_reason="; ".join(reasons) if reasons else "feasible",
            )
        )

    return DesignCandidate(
        zone_ids=tuple(sorted(selected_zones)),
        n_zones=len(selected_zones),
        zone_mass_g=topo["zone_mass_g"],
        wiring_and_coupler_mass_g=topo["wiring_mass_g"],
        storage_mass_g=topo["storage_mass_g"],
        total_mass_g=topo["total_mass_g"],
        effective_bus_length_m=topo["bus_length_m"],
        ankle_coupler_required=topo["coupler_required"],
        routing_topology_label=topo["topo_label"],
        stiffness_proxy_score=round(topo["stiffness_proxy"], 4),
        thermal_burden_proxy_score=round(topo["thermal_proxy"], 4),
        comfort_proxy_score=round(topo["comfort_proxy"], 4),
        burden_proxy_status="modeled_uncalibrated_proxy",
        worst_case_useful_energy_j=worst_useful_j,
        worst_case_avg_power_mw=worst_avg_mw,
        worst_case_wearable_energy_j=worst_wear_j,
        worst_case_wearable_avg_mw=worst_wear_mw,
        mean_useful_energy_j=sum_useful_j / len(precomputed),
        feasible_all_scenarios=all_ok,
        scenario_outcomes=outcomes,
    )


def _dominates(a: DesignCandidate, b: DesignCandidate) -> bool:
    """Return True if candidate `a` Pareto-dominates `b` (minimizing zone count, mass, stiffness, thermal)."""
    objs_a = (a.n_zones, a.total_mass_g, a.stiffness_proxy_score, a.thermal_burden_proxy_score)
    objs_b = (b.n_zones, b.total_mass_g, b.stiffness_proxy_score, b.thermal_burden_proxy_score)
    le_all = all(x <= y + 1e-12 for x, y in zip(objs_a, objs_b))
    lt_any = any(x < y - 1e-12 for x, y in zip(objs_a, objs_b))
    return le_all and lt_any


def _extract_pareto_frontier(candidates: Sequence[DesignCandidate]) -> List[DesignCandidate]:
    """Extract exact sorted non-dominated Pareto set."""
    frontier: List[DesignCandidate] = []
    for cand in candidates:
        if not any(_dominates(other, cand) for other in candidates if other is not cand):
            frontier.append(cand)
    frontier.sort(key=lambda c: (c.total_mass_g, c.n_zones, c.stiffness_proxy_score, -c.worst_case_useful_energy_j))
    return frontier


def optimize_zone_configuration(
    *,
    scenarios: Sequence[OptimizationScenario],
    target_energy_j: Optional[float] = None,
    target_avg_mw: Optional[float] = None,
    rail_target: Literal["total_useful", "wearable_bypass"] = "total_useful",
    candidate_zone_ids: Optional[Sequence[str]] = None,
    include_full_hybrid_storage: Optional[bool] = None,
) -> OptimizationReport:
    """Find the complete non-dominated Pareto frontier meeting multi-scenario energy constraints."""
    if not scenarios:
        raise ValueError("scenarios must be non-empty")
    if target_energy_j is None and target_avg_mw is None:
        raise ValueError("Provide at least one target_energy_j or target_avg_mw")
    if target_energy_j is not None and (not math.isfinite(target_energy_j) or target_energy_j < 0.0):
        raise ValueError(f"target_energy_j must be finite and >= 0, got {target_energy_j}")
    if target_avg_mw is not None and (not math.isfinite(target_avg_mw) or target_avg_mw < 0.0):
        raise ValueError(f"target_avg_mw must be finite and >= 0, got {target_avg_mw}")

    zones = tuple(candidate_zone_ids) if candidate_zone_ids is not None else ALL_ZONE_IDS
    for zid in zones:
        if zid not in ANATOMICAL_ZONES:
            raise ValueError(f"Unknown zone_id '{zid}'")
    if len(zones) > 14:
        raise ValueError(f"Exact search supports <= 14 zones, got {len(zones)}")

    full_storage = (rail_target == "total_useful") if include_full_hybrid_storage is None else include_full_hybrid_storage

    cfg_hash = hashlib.sha256(
        json.dumps(
            {
                "scenarios": [
                    {
                        "name": s.name,
                        "offload_mode": s.offload_mode,
                        "profile": asdict(s.profile),
                        "faults": asdict(s.faults),
                    }
                    for s in scenarios
                ],
                "target_energy_j": target_energy_j,
                "target_avg_mw": target_avg_mw,
                "rail_target": rail_target,
                "zones": list(zones),
                "full_storage": full_storage,
            },
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()[:16]

    precomputed = [_precompute_scenario(s) for s in scenarios]
    n_z = len(zones)
    feasible: List[DesignCandidate] = []
    infeasible_failures: Dict[str, int] = {}
    best_infeasible: Optional[DesignCandidate] = None
    infeasible_count = 0
    total_eval = (1 << n_z) - 1

    for mask in range(1, 1 << n_z):
        sel = tuple(zones[i] for i in range(n_z) if (mask >> i) & 1)
        cand = _evaluate_candidate_with_precomputed(
            selected_zones=sel,
            precomputed=precomputed,
            target_energy_j=target_energy_j,
            target_avg_mw=target_avg_mw,
            rail_target=rail_target,
            include_full_hybrid_storage=full_storage,
        )
        if cand.feasible_all_scenarios:
            feasible.append(cand)
        else:
            infeasible_count += 1
            for outc in cand.scenario_outcomes:
                if not outc.feasible:
                    key = f"{outc.scenario_name}"
                    infeasible_failures[key] = infeasible_failures.get(key, 0) + 1
            if best_infeasible is None:
                best_infeasible = cand
            else:
                curr_m = cand.worst_case_wearable_energy_j if rail_target == "wearable_bypass" else cand.worst_case_useful_energy_j
                best_m = best_infeasible.worst_case_wearable_energy_j if rail_target == "wearable_bypass" else best_infeasible.worst_case_useful_energy_j
                if curr_m > best_m:
                    best_infeasible = cand

    pareto = _extract_pareto_frontier(feasible)
    recommended = pareto[0] if pareto else None

    shoe_ids = tuple(z for z in ALL_ZONE_IDS if ANATOMICAL_ZONES[z].location == "shoe")
    full_baseline = _evaluate_candidate_with_precomputed(
        selected_zones=ALL_ZONE_IDS,
        precomputed=precomputed,
        target_energy_j=target_energy_j,
        target_avg_mw=target_avg_mw,
        rail_target=rail_target,
        include_full_hybrid_storage=full_storage,
    )
    shoe_baseline = _evaluate_candidate_with_precomputed(
        selected_zones=shoe_ids,
        precomputed=precomputed,
        target_energy_j=target_energy_j,
        target_avg_mw=target_avg_mw,
        rail_target=rail_target,
        include_full_hybrid_storage=full_storage,
    )

    return OptimizationReport(
        config_hash=cfg_hash,
        scenario_names=[s.name for s in scenarios],
        target_energy_j=target_energy_j,
        target_avg_mw=target_avg_mw,
        rail_target=rail_target,
        total_candidates_evaluated=total_eval,
        feasible_count=len(feasible),
        infeasible_count=infeasible_count,
        failure_mode_breakdown=infeasible_failures,
        pareto_frontier=pareto,
        recommended_min_config=recommended,
        best_infeasible_candidate=best_infeasible if not pareto else None,
        matched_full_mesh_baseline=full_baseline,
        matched_shoe_only_baseline=shoe_baseline,
        proxy_warning=(
            "stiffness_proxy_score, thermal_burden_proxy_score, and comfort_proxy_score are "
            "modeled engineering proxies prior to human-subjects biomechanical testing."
        ),
    )


UncertaintyOptStatus = Literal["FEASIBLE", "NO_FEASIBLE_DESIGN", "INSUFFICIENT_EVIDENCE"]


@dataclass(frozen=True)
class WorkloadContractVerification:
    """Result of executing the V4.1 certified runtime burst/deadline contract across ALL checked realizations."""

    zone_ids: Tuple[str, ...]
    n_zones: int
    total_mass_g: float
    stiffness_proxy_score: float
    thermal_burden_proxy_score: float
    routing_topology_label: str
    worst_case_wearable_energy_j: float
    worst_case_wearable_avg_mw: float
    critical_tasks_arrived: int
    critical_deadlines_met: int
    critical_deadline_hit_rate: float
    brownout_count: int
    insufficient_evidence_certs: int
    passes_workload_contract: bool
    failure_reason: str
    realizations_evaluated: int = 1
    realizations_passed: int = 0
    realizations_failed: int = 0
    operational_scenarios_evaluated: int = 1
    admissible_vectors_evaluated: int = 1
    initial_buffer_soc: float = 0.50
    initial_usable_energy_j: float = 0.0
    buffer_capacitance_f: float = 0.22
    observation_horizon_s: float = 20.0
    worst_case_harvested_wearable_j: float = 0.0
    worst_case_final_buffer_energy_j: float = 0.0
    worst_case_net_buffer_delta_j: float = 0.0
    short_horizon_buffer_funded: bool = True
    harvest_sustainable: bool = False
    cold_start_deadline_hit_rate: float = 0.0
    sustainability_classification: str = "SHORT_HORIZON_PRECHARGE_ASSISTED"
    scenario_level_counts: Dict[str, Dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class UncertaintyOptimizationReport:
    """Comparison of nominal-optimum vs calibration-uncertainty-aware hardware Pareto optimization."""

    config_hash: str
    status: UncertaintyOptStatus
    admissible_dataset_id: str
    checked_admissible_vectors: int
    checked_operational_scenarios: int
    total_realizations_checked: int
    guarantee_scope: str
    continuous_bound_certified: bool
    min_critical_deadline_hit_rate: float
    max_brownouts: int
    nominal_optimum: Optional[WorkloadContractVerification]
    nominal_optimum_fails_under_uncertainty: bool
    nominal_under_uncertainty_eval: Optional[WorkloadContractVerification]
    recommended_uncertainty_aware: Optional[WorkloadContractVerification]
    uncertainty_pareto_frontier: List[DesignCandidate]
    matched_full_mesh_uncertainty_eval: Optional[WorkloadContractVerification]
    matched_shoe_only_uncertainty_eval: Optional[WorkloadContractVerification]
    proxy_warning: str
    notes: List[str]
    screening_admissible_vectors: int = 0
    total_realizations_screened: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "status": self.status,
            "admissible_dataset_id": self.admissible_dataset_id,
            "checked_admissible_vectors": self.checked_admissible_vectors,
            "screening_admissible_vectors": self.screening_admissible_vectors,
            "checked_operational_scenarios": self.checked_operational_scenarios,
            "total_realizations_screened": self.total_realizations_screened,
            "total_realizations_checked": self.total_realizations_checked,
            "guarantee_scope": self.guarantee_scope,
            "continuous_bound_certified": self.continuous_bound_certified,
            "min_critical_deadline_hit_rate": self.min_critical_deadline_hit_rate,
            "max_brownouts": self.max_brownouts,
            "nominal_optimum": asdict(self.nominal_optimum) if self.nominal_optimum else None,
            "nominal_optimum_fails_under_uncertainty": self.nominal_optimum_fails_under_uncertainty,
            "nominal_under_uncertainty_eval": (
                asdict(self.nominal_under_uncertainty_eval) if self.nominal_under_uncertainty_eval else None
            ),
            "recommended_uncertainty_aware": (
                asdict(self.recommended_uncertainty_aware) if self.recommended_uncertainty_aware else None
            ),
            "uncertainty_pareto_frontier": [asdict(c) for c in self.uncertainty_pareto_frontier],
            "matched_full_mesh_uncertainty_eval": (
                asdict(self.matched_full_mesh_uncertainty_eval)
                if self.matched_full_mesh_uncertainty_eval
                else None
            ),
            "matched_shoe_only_uncertainty_eval": (
                asdict(self.matched_shoe_only_uncertainty_eval)
                if self.matched_shoe_only_uncertainty_eval
                else None
            ),
            "proxy_warning": self.proxy_warning,
            "notes": list(self.notes),
        }


def _precompute_calibrated_scenario(
    scenario: OptimizationScenario,
    theta: "CalibratedParameterVector",
) -> _PrecomputedScenarioPhysics:
    """Precompute single `(operational_scenario, parameter_vector)` yield state without skipping coupling."""
    p = scenario.profile
    flt = scenario.faults
    eff_h = flt.humidity_override if flt.humidity_override is not None else p.humidity_rh
    eff_s = flt.sweat_override if flt.sweat_override is not None else p.sweat_level
    eff_profile = replace(p, humidity_rh=eff_h, sweat_level=eff_s)

    cycle_freq_hz = max(0.0, 0.5 * eff_profile.stride_freq_hz + 0.35 * eff_profile.lateral_cut_intensity)
    total_cycles = cycle_freq_hz * eff_profile.duration_s
    cadence_norm = min(1.5, eff_profile.stride_freq_hz / REFERENCE_STRIDE_HZ)
    pair_factor = TENG_PAIR_FACTORS[eff_profile.teng_pair]

    h_encap = max(0.15, math.exp(-theta.encap_wash_decay * eff_profile.wash_cycles))
    eff_encap = min(1.0, max(0.05, eff_profile.encapsulation_protection * h_encap))
    raw_m = 0.45 * eff_profile.humidity_rh + 0.55 * eff_profile.sweat_level
    moist_factor = math.exp(-theta.moisture_coeff * raw_m * (1.0 - eff_encap))
    wash_ret = max(MAX_WASH_RETENTION_FLOOR, 1.0 - WASH_AGING_RATE_PER_CYCLE * eff_profile.wash_cycles)

    fault_map: Dict[str, int] = {}
    for cf in flt.disabled_teng_cells:
        fault_map[cf.zone] = fault_map.get(cf.zone, 0) + 1

    teng_mech: Dict[str, float] = {}
    teng_elec: Dict[str, float] = {}
    for zn, spec in TENG_ZONE_SPECS.items():
        w0, w1, w2 = spec.motion_weights
        drive = max(0.0, min(1.6, w0 * cadence_norm + w1 * eff_profile.arm_swing_intensity + w2 * eff_profile.torso_rotation_intensity))
        m_unit_j = spec.total_area_cm2 * BASE_MECH_WORK_J_PER_CYCLE_CM2 * drive * total_cycles
        active_frac = max(0, spec.cells - fault_map.get(zn, 0)) / spec.cells
        eff = theta.teng_conv_eff * pair_factor * spec.micro_texture_gain * moist_factor * wash_ret
        eff = min(1.0, max(0.0, eff))
        teng_mech[zn] = m_unit_j
        teng_elec[zn] = m_unit_j * eff * active_frac

    alloc_n, _ = _compute_zone_force_allocations(eff_profile)
    ev_rate = max(0.0, eff_profile.stride_freq_hz + 1.5 * eff_profile.jump_rate_hz)
    tot_evs = ev_rate * eff_profile.duration_s
    if tot_evs <= 0.0:
        mults = np.zeros(1, dtype=float)
        ev_scale = 0.0
    else:
        n_samp = min(MAX_SIMULATED_PULSES, max(1, int(round(tot_evs))))
        ev_scale = tot_evs / n_samp
        if eff_profile.impact_variance > 0.0:
            rng = np.random.default_rng(eff_profile.random_seed)
            s2 = math.log(1.0 + eff_profile.impact_variance ** 2)
            mults = rng.lognormal(mean=-0.5 * s2, sigma=math.sqrt(s2), size=n_samp)
            if n_samp >= 50:
                mults = np.clip(mults, 0.15, 4.5)
        else:
            mults = np.ones(n_samp, dtype=float)

    overshoot_mask = mults > 1.8
    overshoot = (
        float(np.sum(np.maximum(0.0, mults - 1.8) * overshoot_mask) / np.sum(mults))
        if float(np.sum(mults)) > 0.0
        else 0.0
    )
    mat_factor = PIEZO_MATERIAL_FACTORS[eff_profile.piezo_material]
    pf_counts: Dict[str, int] = {}
    for pf in flt.piezo_faults:
        pf_counts[pf.zone] = pf_counts.get(pf.zone, 0) + pf.failed_elements

    pie_mech: Dict[str, float] = {}
    pie_elec: Dict[str, float] = {}
    piezo_scale = theta.piezo_conv_eff / 0.040
    for zn, spec in PIEZO_ZONE_SPECS.items():
        pf_vec = alloc_n[zn] * mults
        strokes = np.minimum(spec.max_stroke_m, spec.compliance_stroke_coeff_m_per_n * pf_vec)
        c_scale = 0.5 * (spec.n_series * spec.n_parallel) * 0.25
        zm_j = float(np.sum(0.5 * pf_vec * strokes * c_scale)) * ev_scale
        surv = max(0, spec.n_parallel - pf_counts.get(zn, 0)) / spec.n_parallel
        eff = min(1.0, max(0.0, spec.conversion_efficiency * piezo_scale * mat_factor))
        ze_j = zm_j * eff * surv
        pie_mech[zn] = zm_j
        pie_elec[zn] = ze_j

    teng_rect = TENG_RECTIFIER_BASE_EFF * max(0.60, 1.0 - 0.35 * overshoot)
    piezo_rect = PIEZO_RECTIFIER_BASE_EFF * max(0.65, 1.0 - 0.30 * overshoot)
    mat = BUS_MATERIAL_SPECS[eff_profile.bus_material]
    fat = 1.0 + mat.wash_fatigue_per_cycle * eff_profile.wash_cycles + mat.flex_fatigue_per_10k_cycles * (eff_profile.flex_cycles / 10_000.0)
    ohm_per_m = theta.bus_ohm_per_m * fat
    max_mult = float(np.max(mults)) if tot_evs > 0.0 else 0.0

    return _PrecomputedScenarioPhysics(
        scenario=scenario,
        eff_profile=eff_profile,
        teng_zone_mech_base_j=teng_mech,
        teng_zone_elec_base_j=teng_elec,
        piezo_zone_mech_j=pie_mech,
        piezo_zone_elec_j=pie_elec,
        pulse_overshoot_fraction=overshoot,
        peak_pulse_power_base_mw=max_mult * 3.5,
        teng_rect_eff=teng_rect,
        piezo_rect_eff=piezo_rect,
        suit_bus_eff_base=max(0.0, 1.0 - mat.base_leakage_fraction) * ANKLE_COUPLER_BASE_EFF,
        single_bus_ohm_per_m_fatigued=ohm_per_m,
    )


def optimize_under_admissible_uncertainty(
    *,
    admissible: "AdmissibleParameterSet",
    scenarios: Sequence[OptimizationScenario],
    workload_tasks: Optional[Sequence["ScheduledTaskSpec"]] = None,
    target_wearable_avg_mw: float = 0.08,
    min_critical_deadline_hit_rate: float = 0.90,
    max_brownouts: int = 0,
    initial_buffer_soc: float = 0.50,
    candidate_zone_ids: Optional[Sequence[str]] = None,
    runtime_eval_duration_s: float = 20.0,
    require_harvest_sustainable: bool = False,
) -> UncertaintyOptimizationReport:
    """Optimize zones across finite checked admissible parameters Theta_adm & V4 runtime burst contract."""
    from kinetic_mesh.certified_runtime import (
        CertificationBounds,
        DEFAULT_V4_WORKLOAD,
        run_certified_runtime,
    )
    from kinetic_mesh.models import DEFAULT_WEARABLE_BUFFER, ElectricalBufferConfig
    from kinetic_mesh.pulse import build_wearable_harvest_events

    if not scenarios:
        raise ValueError("scenarios must be non-empty")
    if not (0.0 <= min_critical_deadline_hit_rate <= 1.0):
        raise ValueError("min_critical_deadline_hit_rate must lie in [0, 1]")
    if max_brownouts < 0:
        raise ValueError("max_brownouts must be >= 0")
    if not (0.0 <= initial_buffer_soc <= 1.0) or not math.isfinite(initial_buffer_soc):
        raise ValueError("initial_buffer_soc must lie in [0, 1]")
    if not math.isfinite(runtime_eval_duration_s) or runtime_eval_duration_s <= 0.0:
        raise ValueError("runtime_eval_duration_s must be finite and > 0")
    tasks = list(workload_tasks or DEFAULT_V4_WORKLOAD)
    zones = tuple(candidate_zone_ids) if candidate_zone_ids is not None else ALL_ZONE_IDS
    if len(zones) > 14:
        raise ValueError(f"Exact search supports <= 14 zones, got {len(zones)}")

    cfg_hash = hashlib.sha256(
        json.dumps(
            {
                "admissible_hash": admissible.config_hash,
                "calibration_data_hash": getattr(admissible, "calibration_data_hash", ""),
                "scenarios": [
                    {
                        "name": s.name,
                        "offload_mode": s.offload_mode,
                        "profile": asdict(s.profile),
                        "faults": asdict(s.faults),
                    }
                    for s in scenarios
                ],
                "target_wearable_avg_mw": target_wearable_avg_mw,
                "min_critical_deadline_hit_rate": min_critical_deadline_hit_rate,
                "max_brownouts": max_brownouts,
                "initial_buffer_soc": initial_buffer_soc,
                "runtime_eval_duration_s": runtime_eval_duration_s,
                "require_harvest_sustainable": require_harvest_sustainable,
                "workload_tasks": [asdict(t) for t in tasks],
                "zones": list(zones),
            },
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()[:16]

    intervals = admissible.parameter_intervals
    intervals_incomplete = any(
        (intervals.get(p, {}).get("min") is None or intervals.get(p, {}).get("max") is None)
        for p in ("esr_ohm", "regulator_eff", "teng_conv_eff", "piezo_conv_eff", "moisture_coeff", "bus_ohm_per_m", "encap_wash_decay")
    )
    if (
        admissible.sufficiency_status != "SUFFICIENT_FOR_BOUNDED_INFERENCE"
        or not admissible.admissible_vectors
        or intervals_incomplete
    ):
        return UncertaintyOptimizationReport(
            config_hash=cfg_hash,
            status="INSUFFICIENT_EVIDENCE",
            admissible_dataset_id=admissible.dataset_id,
            checked_admissible_vectors=len(admissible.admissible_vectors),
            screening_admissible_vectors=0,
            checked_operational_scenarios=len(scenarios),
            total_realizations_screened=0,
            total_realizations_checked=0,
            guarantee_scope="insufficient_calibration_evidence",
            continuous_bound_certified=False,
            min_critical_deadline_hit_rate=min_critical_deadline_hit_rate,
            max_brownouts=max_brownouts,
            nominal_optimum=None,
            nominal_optimum_fails_under_uncertainty=False,
            nominal_under_uncertainty_eval=None,
            recommended_uncertainty_aware=None,
            uncertainty_pareto_frontier=[],
            matched_full_mesh_uncertainty_eval=None,
            matched_shoe_only_uncertainty_eval=None,
            proxy_warning="Optimization halted: calibration evidence insufficient or interval bounds rejected.",
            notes=["Admissible parameter set reported INSUFFICIENT_EVIDENCE; zero designs recommended."],
        )

    # Select worst-case bounding vertices across Theta_adm for fast 8191-mask screening
    adm_list = admissible.admissible_vectors
    corner_picks: List[Any] = [
        min(adm_list, key=lambda t: t.teng_conv_eff),
        max(adm_list, key=lambda t: t.moisture_coeff),
        min(adm_list, key=lambda t: t.piezo_conv_eff),
        max(adm_list, key=lambda t: t.bus_ohm_per_m),
        max(adm_list, key=lambda t: t.esr_ohm),
        min(adm_list, key=lambda t: t.regulator_eff),
        max(adm_list, key=lambda t: t.encap_wash_decay),
        admissible.nominal_fit,
    ]
    checked_thetas: List[Any] = []
    seen_th = set()
    for th in corner_picks + list(adm_list):
        if th not in seen_th:
            checked_thetas.append(th)
            seen_th.add(th)
        if len(checked_thetas) >= 9:
            break

    # Put harsh environmental scenario first so early_exit prunes infeasible masks quickly
    ordered_scenarios = sorted(
        scenarios,
        key=lambda sc: -(sc.profile.humidity_rh + sc.profile.sweat_level + 0.01 * sc.profile.wash_cycles),
    )

    bounds_from_adm = CertificationBounds(
        capacitance_lower_f=DEFAULT_WEARABLE_BUFFER.capacitance_f * 0.90,
        capacitance_upper_f=DEFAULT_WEARABLE_BUFFER.capacitance_f * 1.10,
        esr_upper_ohm=float(intervals["esr_ohm"]["max"]),
        reg_eff_lower=float(intervals["regulator_eff"]["min"]),
        leakage_upper_mw=DEFAULT_WEARABLE_BUFFER.leakage_power_mw * 1.25,
        max_current_lower_ma=DEFAULT_WEARABLE_BUFFER.max_discharge_current_ma * 0.95,
    )

    nom_pre = [_precompute_calibrated_scenario(s, admissible.nominal_fit) for s in ordered_scenarios]
    # Extremal screening realizations for 2^13-1 subset filtering
    all_screen_pre: List[Tuple[OptimizationScenario, Any, _PrecomputedScenarioPhysics]] = []
    for s in ordered_scenarios:
        for th in checked_thetas:
            all_screen_pre.append((s, th, _precompute_calibrated_scenario(s, th)))

    # Complete finite sampled verification realizations (ALL admissible vectors x ALL operational scenarios)
    all_full_pre: List[Tuple[OptimizationScenario, Any, _PrecomputedScenarioPhysics]] = []
    for s in ordered_scenarios:
        for th in adm_list:
            all_full_pre.append((s, th, _precompute_calibrated_scenario(s, th)))
    all_full_objs = [item[2] for item in all_full_pre]

    def _verify_runtime_contract(
        cand: DesignCandidate,
        pre_list: Sequence[Tuple[OptimizationScenario, Any, _PrecomputedScenarioPhysics]],
        use_worst_bounds: bool,
        *,
        fail_fast: bool = False,
    ) -> WorkloadContractVerification:
        """Evaluate certified runtime contract across EVERY single realization in `pre_list`."""
        if not pre_list:
            raise ValueError("Empty scenario realization list")

        cap_f = DEFAULT_WEARABLE_BUFFER.capacitance_f
        e_max_buf = 0.5 * cap_f * (DEFAULT_WEARABLE_BUFFER.v_max_v ** 2)
        e_cut_buf = 0.5 * cap_f * (DEFAULT_WEARABLE_BUFFER.v_min_cutoff_v ** 2)
        e_init_nominal = initial_buffer_soc * e_max_buf
        init_usable_j = max(0.0, e_init_nominal - e_cut_buf)

        crit_prio_ids = {t.task_id for t in tasks if t.priority >= 7}
        real_passed = 0
        real_failed = 0
        worst_hit_rate = float("inf")
        worst_hit_arr = 0
        worst_hit_met = 0
        worst_brownouts = 0
        total_insuff = 0
        worst_harv_j = float("inf")
        worst_final_e_j = float("inf")
        worst_net_delta_j = float("inf")
        worst_eval_dur = runtime_eval_duration_s
        fail_reasons_set: List[str] = []
        scen_counts: Dict[str, Dict[str, Any]] = {}
        # Start with lowest-harvest realization so doomed candidates prune on iteration 0 cleanly
        eval_order = sorted(range(len(pre_list)), key=lambda i: cand.scenario_outcomes[i].wearable_rail_energy_j)
        worst_real_idx = eval_order[0]

        for idx in eval_order:
            scen_r, theta_r, _ = pre_list[idx]
            out_r = cand.scenario_outcomes[idx]
            eval_dur = min(scen_r.profile.duration_s, runtime_eval_duration_s)
            worst_eval_dur = eval_dur
            scaled_wear_j = out_r.wearable_rail_energy_j * (eval_dur / scen_r.profile.duration_s)
            prof_eval = replace(scen_r.profile, duration_s=eval_dur)
            evts = build_wearable_harvest_events(prof_eval, scaled_wear_j)

            if use_worst_bounds:
                buf_eval = ElectricalBufferConfig(
                    capacitance_f=cap_f,
                    v_max_v=DEFAULT_WEARABLE_BUFFER.v_max_v,
                    v_min_cutoff_v=DEFAULT_WEARABLE_BUFFER.v_min_cutoff_v,
                    esr_ohm=float(intervals["esr_ohm"]["max"]),
                    max_discharge_current_ma=DEFAULT_WEARABLE_BUFFER.max_discharge_current_ma,
                    regulator_efficiency=float(intervals["regulator_eff"]["min"]),
                    leakage_power_mw=DEFAULT_WEARABLE_BUFFER.leakage_power_mw,
                )
                cert_b = bounds_from_adm
            else:
                buf_eval = ElectricalBufferConfig(
                    capacitance_f=cap_f,
                    v_max_v=DEFAULT_WEARABLE_BUFFER.v_max_v,
                    v_min_cutoff_v=DEFAULT_WEARABLE_BUFFER.v_min_cutoff_v,
                    esr_ohm=theta_r.esr_ohm,
                    max_discharge_current_ma=DEFAULT_WEARABLE_BUFFER.max_discharge_current_ma,
                    regulator_efficiency=theta_r.regulator_eff,
                    leakage_power_mw=DEFAULT_WEARABLE_BUFFER.leakage_power_mw,
                )
                cert_b = CertificationBounds.from_buffer(buf_eval, esr_uncertainty_frac=0.0, reg_eff_margin=0.0)

            v4_res = run_certified_runtime(
                tasks=tasks,
                duration_s=eval_dur,
                harvest_events=evts,
                buf=buf_eval,
                bounds=cert_b,
                initial_buffer_soc=initial_buffer_soc,
                record_trace=False,
            )
            m = v4_res.metrics
            crit_arr = sum(v["arrived"] for k, v in m.per_task_breakdown.items() if k in crit_prio_ids)
            crit_met = sum(v["deadlines_met"] for k, v in m.per_task_breakdown.items() if k in crit_prio_ids)
            hit_rate = (crit_met / crit_arr) if crit_arr > 0 else 0.0
            insuff = v4_res.certificate_counts.get("INSUFFICIENT_EVIDENCE", 0)
            energy_ok = out_r.wearable_avg_power_mw >= target_wearable_avg_mw - 1e-9
            net_d = m.final_buffer_energy_j - m.initial_buffer_energy_j
            sust_fail_now = require_harvest_sustainable and (net_d < -1e-6)
            ok_r = (
                energy_ok
                and hit_rate >= min_critical_deadline_hit_rate - 1e-9
                and m.brownout_count <= max_brownouts
                and insuff == 0
                and (not sust_fail_now)
            )
            if ok_r:
                real_passed += 1
            else:
                real_failed += 1
                if len(fail_reasons_set) < 4:
                    if not energy_ok:
                        fail_reasons_set.append(f"{scen_r.name}:wearable_mw={out_r.wearable_avg_power_mw:.4f}<{target_wearable_avg_mw:.4f}")
                    if hit_rate < min_critical_deadline_hit_rate - 1e-9:
                        fail_reasons_set.append(f"{scen_r.name}:crit_hit={hit_rate:.3f}<{min_critical_deadline_hit_rate:.3f}")
                    if m.brownout_count > max_brownouts:
                        fail_reasons_set.append(f"{scen_r.name}:brownouts={m.brownout_count}>{max_brownouts}")
                    if insuff > 0:
                        fail_reasons_set.append(f"{scen_r.name}:insufficient_evidence={insuff}")
                    if sust_fail_now:
                        fail_reasons_set.append(f"{scen_r.name}:net_buffer_drain={net_d*1e3:.2f}mJ")

            if hit_rate < worst_hit_rate - 1e-12 or (
                abs(hit_rate - worst_hit_rate) <= 1e-12 and crit_met < worst_hit_met
            ):
                worst_hit_rate = hit_rate
                worst_hit_arr = crit_arr
                worst_hit_met = crit_met
            if m.total_harvested_j < worst_harv_j:
                worst_real_idx = idx
            worst_brownouts = max(worst_brownouts, m.brownout_count)
            total_insuff += insuff
            worst_harv_j = min(worst_harv_j, m.total_harvested_j)
            worst_final_e_j = min(worst_final_e_j, m.final_buffer_energy_j)
            worst_net_delta_j = min(worst_net_delta_j, net_d)

            sc_entry = scen_counts.setdefault(
                scen_r.name,
                {"evaluated": 0, "passed": 0, "failed": 0, "worst_deadline_hit_rate": 1.0, "max_brownouts": 0},
            )
            sc_entry["evaluated"] += 1
            sc_entry["passed" if ok_r else "failed"] += 1
            sc_entry["worst_deadline_hit_rate"] = round(min(sc_entry["worst_deadline_hit_rate"], hit_rate), 4)
            sc_entry["max_brownouts"] = max(sc_entry["max_brownouts"], m.brownout_count)
            if fail_fast and not ok_r:
                break

        if fail_fast and real_failed > 0:
            worst_out_e = min(cand.scenario_outcomes, key=lambda o: o.wearable_avg_power_mw)
            return WorkloadContractVerification(
                zone_ids=cand.zone_ids,
                n_zones=cand.n_zones,
                total_mass_g=cand.total_mass_g,
                stiffness_proxy_score=cand.stiffness_proxy_score,
                thermal_burden_proxy_score=cand.thermal_burden_proxy_score,
                routing_topology_label=cand.routing_topology_label,
                worst_case_wearable_energy_j=worst_out_e.wearable_rail_energy_j,
                worst_case_wearable_avg_mw=worst_out_e.wearable_avg_power_mw,
                critical_tasks_arrived=worst_hit_arr,
                critical_deadlines_met=worst_hit_met,
                critical_deadline_hit_rate=round(worst_hit_rate, 4),
                brownout_count=worst_brownouts,
                insufficient_evidence_certs=total_insuff,
                passes_workload_contract=False,
                failure_reason="; ".join(fail_reasons_set) if fail_reasons_set else "failed_contract_search",
                realizations_evaluated=real_passed + real_failed,
                realizations_passed=real_passed,
                realizations_failed=real_failed,
                operational_scenarios_evaluated=len(scen_counts),
                admissible_vectors_evaluated=1,
                initial_buffer_soc=initial_buffer_soc,
                initial_usable_energy_j=round(init_usable_j, 6),
                buffer_capacitance_f=cap_f,
                observation_horizon_s=worst_eval_dur,
                worst_case_harvested_wearable_j=round(worst_harv_j, 6),
                worst_case_final_buffer_energy_j=round(worst_final_e_j, 6),
                worst_case_net_buffer_delta_j=round(worst_net_delta_j, 6),
                short_horizon_buffer_funded=True,
                harvest_sustainable=False,
                cold_start_deadline_hit_rate=0.0,
                sustainability_classification="INSUFFICIENT_FOR_CONTRACT",
                scenario_level_counts=scen_counts,
            )

        # Probe zero-initial-charge (cold start) on worst-harvest realization to distinguish precharge aid!
        scen_w, theta_w, _ = pre_list[worst_real_idx]
        out_w = cand.scenario_outcomes[worst_real_idx]
        eval_w = min(scen_w.profile.duration_s, runtime_eval_duration_s)
        evts_w = build_wearable_harvest_events(replace(scen_w.profile, duration_s=eval_w), out_w.wearable_rail_energy_j * (eval_w / scen_w.profile.duration_s))
        buf_cold = ElectricalBufferConfig(
            capacitance_f=cap_f,
            v_max_v=DEFAULT_WEARABLE_BUFFER.v_max_v,
            v_min_cutoff_v=DEFAULT_WEARABLE_BUFFER.v_min_cutoff_v,
            esr_ohm=float(intervals["esr_ohm"]["max"]) if use_worst_bounds else theta_w.esr_ohm,
            max_discharge_current_ma=DEFAULT_WEARABLE_BUFFER.max_discharge_current_ma,
            regulator_efficiency=float(intervals["regulator_eff"]["min"]) if use_worst_bounds else theta_w.regulator_eff,
            leakage_power_mw=DEFAULT_WEARABLE_BUFFER.leakage_power_mw,
        )
        cold_b = bounds_from_adm if use_worst_bounds else CertificationBounds.from_buffer(buf_cold, esr_uncertainty_frac=0.0, reg_eff_margin=0.0)
        cold_res = run_certified_runtime(
            tasks=tasks,
            duration_s=eval_w,
            harvest_events=evts_w,
            buf=buf_cold,
            bounds=cold_b,
            initial_buffer_soc=0.0,
            precharged_already_awake=False,
            record_trace=False,
        )
        cold_arr = sum(v["arrived"] for k, v in cold_res.metrics.per_task_breakdown.items() if k in crit_prio_ids)
        cold_met = sum(v["deadlines_met"] for k, v in cold_res.metrics.per_task_breakdown.items() if k in crit_prio_ids)
        cold_hit = (cold_met / cold_arr) if cold_arr > 0 else 0.0

        cold_ok = cold_hit >= min_critical_deadline_hit_rate - 1e-9
        precharge_dominated = init_usable_j > worst_harv_j + 1e-6
        is_harvest_sustainable = bool((real_failed == 0) and worst_net_delta_j >= -1e-6 and cold_ok)
        if not (real_failed == 0 and real_passed == len(pre_list)):
            sust_cls = "INSUFFICIENT_FOR_CONTRACT"
        elif worst_net_delta_j < -1e-6:
            sust_cls = "SHORT_HORIZON_INITIAL_CHARGE_DRAINED"
        elif is_harvest_sustainable:
            sust_cls = "HARVEST_SUSTAINABLE"
        else:
            sust_cls = "SHORT_HORIZON_PRECHARGE_ASSISTED"

        passes = (real_failed == 0 and real_passed == len(pre_list)) and (
            is_harvest_sustainable if require_harvest_sustainable else True
        )
        if require_harvest_sustainable and (real_failed == 0) and not is_harvest_sustainable:
            fail_reasons_set.append(f"not_harvest_sustainable({sust_cls},net_delta={worst_net_delta_j*1e3:.2f}mJ)")

        worst_out_energy = min(cand.scenario_outcomes, key=lambda o: o.wearable_avg_power_mw)
        distinct_thetas = len({th for _, th, _ in pre_list})
        distinct_scens = len({s.name for s, _, _ in pre_list})
        return WorkloadContractVerification(
            zone_ids=cand.zone_ids,
            n_zones=cand.n_zones,
            total_mass_g=cand.total_mass_g,
            stiffness_proxy_score=cand.stiffness_proxy_score,
            thermal_burden_proxy_score=cand.thermal_burden_proxy_score,
            routing_topology_label=cand.routing_topology_label,
            worst_case_wearable_energy_j=worst_out_energy.wearable_rail_energy_j,
            worst_case_wearable_avg_mw=worst_out_energy.wearable_avg_power_mw,
            critical_tasks_arrived=worst_hit_arr,
            critical_deadlines_met=worst_hit_met,
            critical_deadline_hit_rate=round(worst_hit_rate, 4),
            brownout_count=worst_brownouts,
            insufficient_evidence_certs=total_insuff,
            passes_workload_contract=passes,
            failure_reason="; ".join(fail_reasons_set) if fail_reasons_set else "feasible_contract_met",
            realizations_evaluated=len(pre_list),
            realizations_passed=real_passed,
            realizations_failed=real_failed,
            operational_scenarios_evaluated=distinct_scens,
            admissible_vectors_evaluated=distinct_thetas,
            initial_buffer_soc=initial_buffer_soc,
            initial_usable_energy_j=round(init_usable_j, 6),
            buffer_capacitance_f=cap_f,
            observation_horizon_s=worst_eval_dur,
            worst_case_harvested_wearable_j=round(worst_harv_j, 6),
            worst_case_final_buffer_energy_j=round(worst_final_e_j, 6),
            worst_case_net_buffer_delta_j=round(worst_net_delta_j, 6),
            short_horizon_buffer_funded=bool(precharge_dominated or (worst_net_delta_j < -1e-6) or not cold_ok),
            harvest_sustainable=is_harvest_sustainable,
            cold_start_deadline_hit_rate=round(cold_hit, 4),
            sustainability_classification=sust_cls,
            scenario_level_counts=scen_counts,
        )

    # 1. Nominal point optimum search
    n_z = len(zones)
    nom_feasible: List[DesignCandidate] = []
    nom_pre_tuples = [(s, admissible.nominal_fit, pre) for s, pre in zip(ordered_scenarios, nom_pre)]
    for mask in range(1, 1 << n_z):
        sel = tuple(zones[i] for i in range(n_z) if (mask >> i) & 1)
        cand = _evaluate_candidate_with_precomputed(
            selected_zones=sel,
            precomputed=nom_pre,
            target_energy_j=None,
            target_avg_mw=target_wearable_avg_mw,
            rail_target="wearable_bypass",
            include_full_hybrid_storage=False,
            early_exit_if_infeasible=True,
        )
        if cand.feasible_all_scenarios:
            nom_feasible.append(cand)
    nom_pareto = _extract_pareto_frontier(nom_feasible)
    nom_opt_verif: Optional[WorkloadContractVerification] = None
    nom_under_unc: Optional[WorkloadContractVerification] = None
    nom_fails_under_unc = False
    for n_cand in nom_pareto:
        ver_n = _verify_runtime_contract(n_cand, nom_pre_tuples, use_worst_bounds=False)
        if ver_n.passes_workload_contract:
            nom_opt_verif = ver_n
            # Stress-test nominal optimum across ALL finite sampled admissible realizations!
            unc_eval_of_nom = _evaluate_candidate_with_precomputed(
                selected_zones=n_cand.zone_ids,
                precomputed=all_full_objs,
                target_energy_j=None,
                target_avg_mw=target_wearable_avg_mw,
                rail_target="wearable_bypass",
                include_full_hybrid_storage=False,
            )
            nom_under_unc = _verify_runtime_contract(unc_eval_of_nom, all_full_pre, use_worst_bounds=True)
            nom_fails_under_unc = not nom_under_unc.passes_workload_contract
            break

    # 2. Screen subsets over extremal corners, then verify EVERY finite sampled realization in Theta_adm
    screen_pre_objs = [item[2] for item in all_screen_pre]
    unc_screen_feasible: List[DesignCandidate] = []
    for mask in range(1, 1 << n_z):
        sel = tuple(zones[i] for i in range(n_z) if (mask >> i) & 1)
        cand_scr = _evaluate_candidate_with_precomputed(
            selected_zones=sel,
            precomputed=screen_pre_objs,
            target_energy_j=None,
            target_avg_mw=target_wearable_avg_mw,
            rail_target="wearable_bypass",
            include_full_hybrid_storage=False,
            early_exit_if_infeasible=True,
        )
        if cand_scr.feasible_all_scenarios:
            unc_screen_feasible.append(cand_scr)

    unc_screen_feasible.sort(key=lambda c: (c.total_mass_g, c.n_zones, c.stiffness_proxy_score, -c.worst_case_wearable_energy_j))
    unc_contract_feasible: List[DesignCandidate] = []
    verified_cache: Dict[Tuple[str, ...], WorkloadContractVerification] = {}

    # Exact global upper bound for strict harvest sustainability: if even the maximum wearable yield
    # across all screened subsets (with +15% safety headroom) cannot maintain non-negative buffer delta
    # and cold-start deadlines, no subset can be harvest-sustainable (prevents 4000-subset search waste).
    sustainability_possible = True
    if require_harvest_sustainable and unc_screen_feasible:
        best_max_mw = max(max(o.wearable_avg_power_mw for o in c.scenario_outcomes) for c in unc_screen_feasible)
        ref_scen = ordered_scenarios[-1]  # Most favorable scenario
        ref_eval_dur = min(ref_scen.profile.duration_s, runtime_eval_duration_s)
        max_evts_ub = build_wearable_harvest_events(
            replace(ref_scen.profile, duration_s=ref_eval_dur),
            (best_max_mw * 1.15 * 1e-3) * ref_eval_dur,
        )
        ub_buf = ElectricalBufferConfig(
            capacitance_f=DEFAULT_WEARABLE_BUFFER.capacitance_f,
            v_max_v=DEFAULT_WEARABLE_BUFFER.v_max_v,
            v_min_cutoff_v=DEFAULT_WEARABLE_BUFFER.v_min_cutoff_v,
            esr_ohm=float(intervals["esr_ohm"]["max"]),
            max_discharge_current_ma=DEFAULT_WEARABLE_BUFFER.max_discharge_current_ma,
            regulator_efficiency=float(intervals["regulator_eff"]["min"]),
            leakage_power_mw=DEFAULT_WEARABLE_BUFFER.leakage_power_mw,
        )
        ub_res = run_certified_runtime(
            tasks=tasks,
            duration_s=ref_eval_dur,
            harvest_events=max_evts_ub,
            buf=ub_buf,
            bounds=bounds_from_adm,
            initial_buffer_soc=0.0,
            precharged_already_awake=False,
            record_trace=False,
        )
        crit_ids_ub = {t.task_id for t in tasks if t.priority >= 7}
        c_arr_ub = sum(v["arrived"] for k, v in ub_res.metrics.per_task_breakdown.items() if k in crit_ids_ub)
        c_met_ub = sum(v["deadlines_met"] for k, v in ub_res.metrics.per_task_breakdown.items() if k in crit_ids_ub)
        c_hit_ub = (c_met_ub / c_arr_ub) if c_arr_ub > 0 else 0.0
        if c_hit_ub < min_critical_deadline_hit_rate - 1e-9:
            sustainability_possible = False

    if sustainability_possible:
        for cand_scr in unc_screen_feasible:
            if any(_dominates(v_cand, cand_scr) for v_cand in unc_contract_feasible):
                continue
            # Check screening candidate quickly first before evaluating all 48xS vectors!
            if fail_fast_screen := _verify_runtime_contract(cand_scr, all_screen_pre, use_worst_bounds=True, fail_fast=True):
                if not fail_fast_screen.passes_workload_contract:
                    continue
            # Now evaluate ALL finite sampled vectors in Theta_adm
            cand_full = _evaluate_candidate_with_precomputed(
                selected_zones=cand_scr.zone_ids,
                precomputed=all_full_objs,
                target_energy_j=None,
                target_avg_mw=target_wearable_avg_mw,
                rail_target="wearable_bypass",
                include_full_hybrid_storage=False,
            )
            if not cand_full.feasible_all_scenarios:
                continue
            v_res = _verify_runtime_contract(cand_full, all_full_pre, use_worst_bounds=True, fail_fast=True)
            if v_res.passes_workload_contract:
                unc_contract_feasible.append(cand_full)
                verified_cache[cand_full.zone_ids] = v_res

    unc_pareto = _extract_pareto_frontier(unc_contract_feasible)
    rec_verif = verified_cache[unc_pareto[0].zone_ids] if unc_pareto else None

    shoe_ids = tuple(z for z in ALL_ZONE_IDS if ANATOMICAL_ZONES[z].location == "shoe")
    full_cand_u = _evaluate_candidate_with_precomputed(
        selected_zones=ALL_ZONE_IDS,
        precomputed=all_full_objs,
        target_energy_j=None,
        target_avg_mw=target_wearable_avg_mw,
        rail_target="wearable_bypass",
        include_full_hybrid_storage=False,
    )
    shoe_cand_u = _evaluate_candidate_with_precomputed(
        selected_zones=shoe_ids,
        precomputed=all_full_objs,
        target_energy_j=None,
        target_avg_mw=target_wearable_avg_mw,
        rail_target="wearable_bypass",
        include_full_hybrid_storage=False,
    )
    full_verif_u = _verify_runtime_contract(full_cand_u, all_full_pre, use_worst_bounds=True)
    shoe_verif_u = _verify_runtime_contract(shoe_cand_u, all_full_pre, use_worst_bounds=True)

    status: UncertaintyOptStatus = "FEASIBLE" if rec_verif is not None else "NO_FEASIBLE_DESIGN"
    scope_str = (
        f"exhaustively_verified_over_{len(all_full_pre)}_finite_sampled_realizations_"
        f"({len(adm_list)}_sampled_admissible_vectors_x_{len(scenarios)}_scenarios)_screened_from_{len(all_screen_pre)}_extremal_realizations_NOT_continuous_bound"
    )
    notes = [
        f"Zone masks screened on {len(checked_thetas)} extremal vectors x {len(scenarios)} scenarios = {len(all_screen_pre)} realizations.",
        f"Contract verification executed run_certified_runtime across ALL {len(adm_list)} sampled admissible vectors x {len(scenarios)} scenarios = {len(all_full_pre)} realizations (never min-power-only).",
        "Extrema & feasibility guarantees apply ONLY over finite sampled vectors; NOT a certified continuous-domain bound and extremal mask screening could miss internal non-monotonic optima.",
    ]
    if nom_fails_under_unc and nom_opt_verif is not None and nom_under_unc is not None:
        notes.append(
            f"Nominal optimum {list(nom_opt_verif.zone_ids)} ({nom_opt_verif.total_mass_g:.1f} g) passed at nominal MLE fit "
            f"yet FAILED under admissible uncertainty ({nom_under_unc.failure_reason})."
        )
    if status == "NO_FEASIBLE_DESIGN":
        notes.append(
            "NO_FEASIBLE_DESIGN: No subset of anatomical zones satisfied wearable energy, deadline, and brownout constraints across all checked realizations."
        )

    return UncertaintyOptimizationReport(
        config_hash=cfg_hash,
        status=status,
        admissible_dataset_id=admissible.dataset_id,
        checked_admissible_vectors=len(adm_list),
        screening_admissible_vectors=len(checked_thetas),
        checked_operational_scenarios=len(scenarios),
        total_realizations_screened=len(all_screen_pre),
        total_realizations_checked=len(all_full_pre),
        guarantee_scope=scope_str,
        continuous_bound_certified=False,
        min_critical_deadline_hit_rate=min_critical_deadline_hit_rate,
        max_brownouts=max_brownouts,
        nominal_optimum=nom_opt_verif,
        nominal_optimum_fails_under_uncertainty=nom_fails_under_unc,
        nominal_under_uncertainty_eval=nom_under_unc,
        recommended_uncertainty_aware=rec_verif,
        uncertainty_pareto_frontier=unc_pareto,
        matched_full_mesh_uncertainty_eval=full_verif_u,
        matched_shoe_only_uncertainty_eval=shoe_verif_u,
        proxy_warning=(
            "stiffness_proxy_score and thermal_burden_proxy_score are uncalibrated modeled proxies; "
            "guarantees hold strictly over finite sampled admissible vectors and explicitly mark initial-precharge dependency."
        ),
        notes=notes,
    )
