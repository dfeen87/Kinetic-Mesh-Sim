"""Layer 1/2b: PVDF-based flexible piezoelectric harvester simulator (V2).

Implements Section 3 of the source paper with strict force-allocation accounting:
- Shared ground-reaction forces (`heel_impact_force_n`, `forefoot_push_force_n`) and
  upper-limb swing forces are explicitly partitioned across anatomical zones so total
  allocation fractions sum to 1.0 (zero double-counting across adjacent zones).
- Computes an explicit athlete mechanical work budget (`athlete_mechanical_work_budget_j`)
  bounding total transducer mechanical input and harvested energy.
- Localized series-parallel PVDF clusters preserve surviving branch current under fault.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from kinetic_mesh.failure_modes import PiezoElementFault
from kinetic_mesh.models import (
    EPS,
    EnergyConservationError,
    MotionProfile,
    PiezoMaterialType,
)


@dataclass(frozen=True)
class PiezoZoneSpec:
    """First-order structural and wiring definition for a piezoelectric zone."""

    name: str
    location: str  # "shoe" or "suit"
    n_series: int
    n_parallel: int
    effective_area_cm2: float
    compliance_stroke_coeff_m_per_n: float
    max_stroke_m: float
    conversion_efficiency: float
    force_channel: str  # "heel_strike", "forefoot_push", "upper_limb", "torso_back"


# Non-overlapping heel-strike shockwave partition along calcaneus -> knee -> hip kinetic chain.
HEEL_STRIKE_FORCE_ALLOCATION: Mapping[str, float] = {
    "heel": 0.65,
    "knees": 0.22,
    "hips": 0.13,
}

# Non-overlapping upper-limb swing inertial force partition across shoulder & elbow flexors.
UPPER_LIMB_FORCE_ALLOCATION: Mapping[str, float] = {
    "shoulders": 0.55,
    "elbows": 0.45,
}

# First-order PVDF harvester cluster specifications across Section 3 zones.
PIEZO_ZONE_SPECS: Dict[str, PiezoZoneSpec] = {
    "heel": PiezoZoneSpec(
        name="heel",
        location="shoe",
        n_series=2,
        n_parallel=3,
        effective_area_cm2=24.0,
        compliance_stroke_coeff_m_per_n=6.2e-8,
        max_stroke_m=1.2e-4,
        conversion_efficiency=0.044,
        force_channel="heel_strike",
    ),
    "metatarsal_head": PiezoZoneSpec(
        name="metatarsal_head",
        location="shoe",
        n_series=2,
        n_parallel=2,
        effective_area_cm2=20.0,
        compliance_stroke_coeff_m_per_n=4.8e-8,
        max_stroke_m=1.0e-4,
        conversion_efficiency=0.042,
        force_channel="forefoot_push",
    ),
    "lateral_forefoot": PiezoZoneSpec(
        name="lateral_forefoot",
        location="shoe",
        n_series=2,
        n_parallel=2,
        effective_area_cm2=14.0,
        compliance_stroke_coeff_m_per_n=4.4e-8,
        max_stroke_m=9.0e-5,
        conversion_efficiency=0.040,
        force_channel="forefoot_push",
    ),
    "knees": PiezoZoneSpec(
        name="knees",
        location="suit",
        n_series=2,
        n_parallel=2,
        effective_area_cm2=32.0,
        compliance_stroke_coeff_m_per_n=2.2e-8,
        max_stroke_m=5.0e-5,
        conversion_efficiency=0.036,
        force_channel="heel_strike",
    ),
    "hips": PiezoZoneSpec(
        name="hips",
        location="suit",
        n_series=2,
        n_parallel=2,
        effective_area_cm2=28.0,
        compliance_stroke_coeff_m_per_n=1.8e-8,
        max_stroke_m=4.5e-5,
        conversion_efficiency=0.035,
        force_channel="heel_strike",
    ),
    "shoulders": PiezoZoneSpec(
        name="shoulders",
        location="suit",
        n_series=2,
        n_parallel=2,
        effective_area_cm2=24.0,
        compliance_stroke_coeff_m_per_n=1.6e-8,
        max_stroke_m=4.0e-5,
        conversion_efficiency=0.034,
        force_channel="upper_limb",
    ),
    "elbows": PiezoZoneSpec(
        name="elbows",
        location="suit",
        n_series=2,
        n_parallel=2,
        effective_area_cm2=18.0,
        compliance_stroke_coeff_m_per_n=1.4e-8,
        max_stroke_m=3.5e-5,
        conversion_efficiency=0.033,
        force_channel="upper_limb",
    ),
    "lower_back": PiezoZoneSpec(
        name="lower_back",
        location="suit",
        n_series=2,
        n_parallel=2,
        effective_area_cm2=24.0,
        compliance_stroke_coeff_m_per_n=1.1e-8,
        max_stroke_m=3.5e-5,
        conversion_efficiency=0.033,
        force_channel="torso_back",
    ),
}

PIEZO_MATERIAL_FACTORS: Mapping[PiezoMaterialType, float] = {
    "pvdf_film": 1.00,
    "pvdf_nanofiber": 1.12,
}

MAX_SIMULATED_PULSES = 20000


@dataclass(frozen=True)
class PiezoelectricOutput:
    """Outputs, force partition audit, and cluster diagnostics from the piezo layer."""

    mechanical_input_j: float
    athlete_mechanical_work_budget_j: float
    raw_electrical_j: float
    suit_piezo_j: float
    shoe_piezo_j: float
    zone_outputs_j: Dict[str, float]
    zone_mechanical_inputs_j: Dict[str, float]
    allocated_forces_n: Dict[str, float]
    force_allocation_audit: Dict[str, Any]
    peak_pulse_power_mw: float
    pulse_overshoot_fraction: float
    pulse_cv: float
    notes: List[str]


def compute_athlete_mechanical_work_budget_j(profile: MotionProfile) -> float:
    """Estimate gross external biomechanical work (J) performed over the session.

    First-order lower bound combining center-of-mass gait work per stride, vertical
    jump work, and upper-body swing work so harvested energy stays strictly bounded.
    """
    effective_com_stroke_m = 0.06
    gait_work_per_step_j = (
        0.55 * profile.heel_impact_force_n + 0.45 * profile.forefoot_push_force_n
    ) * effective_com_stroke_m
    swing_work_per_step_j = (
        12.0 * profile.arm_swing_intensity + 10.0 * profile.torso_rotation_intensity
    )
    step_work_j = (gait_work_per_step_j + swing_work_per_step_j) * (
        profile.stride_freq_hz * profile.duration_s
    )
    jump_work_j = (
        profile.athlete_mass_kg * 9.81 * 0.32 * profile.jump_rate_hz * profile.duration_s
    )
    return max(0.0, step_work_j + jump_work_j)


def _compute_zone_force_allocations(profile: MotionProfile) -> tuple[Dict[str, float], Dict[str, float]]:
    """Partition shared mechanical forces cleanly without double-counting."""
    heel_total_n = profile.heel_impact_force_n * (1.0 + 0.15 * profile.jump_rate_hz)
    forefoot_total_n = profile.forefoot_push_force_n * (1.0 + 0.18 * profile.jump_rate_hz)

    # Dynamic forefoot split modulated by lateral cutting: always sums to 1.0
    lateral_share = min(0.50, max(0.20, 0.22 + 0.28 * profile.lateral_cut_intensity))
    metatarsal_share = 1.0 - lateral_share
    forefoot_alloc = {
        "metatarsal_head": metatarsal_share,
        "lateral_forefoot": lateral_share,
    }

    upper_limb_total_n = 320.0 * (0.35 + 0.85 * profile.arm_swing_intensity)
    torso_back_total_n = 360.0 * (0.30 + 0.80 * profile.torso_rotation_intensity)

    heel_sum = sum(HEEL_STRIKE_FORCE_ALLOCATION.values())
    forefoot_sum = sum(forefoot_alloc.values())
    upper_sum = sum(UPPER_LIMB_FORCE_ALLOCATION.values())
    if (
        abs(heel_sum - 1.0) > EPS
        or abs(forefoot_sum - 1.0) > EPS
        or abs(upper_sum - 1.0) > EPS
    ):
        raise EnergyConservationError(
            "Force allocation partition violated unity: "
            f"heel={heel_sum}, forefoot={forefoot_sum}, upper={upper_sum}"
        )

    allocated_n: Dict[str, float] = {
        "heel": heel_total_n * HEEL_STRIKE_FORCE_ALLOCATION["heel"],
        "knees": heel_total_n * HEEL_STRIKE_FORCE_ALLOCATION["knees"],
        "hips": heel_total_n * HEEL_STRIKE_FORCE_ALLOCATION["hips"],
        "metatarsal_head": forefoot_total_n * forefoot_alloc["metatarsal_head"],
        "lateral_forefoot": forefoot_total_n * forefoot_alloc["lateral_forefoot"],
        "shoulders": upper_limb_total_n * UPPER_LIMB_FORCE_ALLOCATION["shoulders"],
        "elbows": upper_limb_total_n * UPPER_LIMB_FORCE_ALLOCATION["elbows"],
        "lower_back": torso_back_total_n,
    }
    sums = {
        "heel_strike_partition_sum": heel_sum,
        "forefoot_push_partition_sum": forefoot_sum,
        "upper_limb_partition_sum": upper_sum,
        "heel_total_n": heel_total_n,
        "forefoot_total_n": forefoot_total_n,
    }
    return allocated_n, sums


def simulate_piezoelectric_layer(
    profile: MotionProfile,
    piezo_faults: Optional[Sequence[PiezoElementFault]] = None,
) -> PiezoelectricOutput:
    """Simulate series-parallel PVDF piezoelectric harvesting in shoe and suit zones."""
    fault_counts: Dict[str, int] = {}
    for pfault in piezo_faults or ():
        if pfault.zone not in PIEZO_ZONE_SPECS:
            raise ValueError(
                f"Unknown piezo zone '{pfault.zone}'. Valid zones: {sorted(PIEZO_ZONE_SPECS)}"
            )
        fault_counts[pfault.zone] = fault_counts.get(pfault.zone, 0) + pfault.failed_elements

    allocated_forces_n, partition_sums = _compute_zone_force_allocations(profile)
    athlete_work_budget_j = compute_athlete_mechanical_work_budget_j(profile)

    event_rate_hz = max(0.0, profile.stride_freq_hz + 1.5 * profile.jump_rate_hz)
    total_events = event_rate_hz * profile.duration_s

    if total_events <= 0.0:
        pulse_multipliers = np.zeros(1, dtype=float)
        event_scale = 0.0
    else:
        n_samples = min(MAX_SIMULATED_PULSES, max(1, int(round(total_events))))
        event_scale = total_events / n_samples
        if profile.impact_variance > 0.0:
            rng = np.random.default_rng(profile.random_seed)
            sigma2 = math.log(1.0 + profile.impact_variance ** 2)
            sigma = math.sqrt(sigma2)
            mu = -0.5 * sigma2
            pulse_multipliers = rng.lognormal(mean=mu, sigma=sigma, size=n_samples)
            if n_samples >= 50:
                pulse_multipliers = np.clip(pulse_multipliers, 0.15, 4.5)
        else:
            pulse_multipliers = np.ones(n_samples, dtype=float)

    material_factor = PIEZO_MATERIAL_FACTORS[profile.piezo_material]
    mean_mult = float(np.mean(pulse_multipliers)) if total_events > 0.0 else 0.0
    overshoot_mask = pulse_multipliers > 1.8
    if float(np.sum(pulse_multipliers)) > 0.0:
        overshoot_fraction = float(
            np.sum(np.maximum(0.0, pulse_multipliers - 1.8) * overshoot_mask)
            / np.sum(pulse_multipliers)
        )
    else:
        overshoot_fraction = 0.0

    total_mech_j = 0.0
    total_elec_j = 0.0
    suit_elec_j = 0.0
    shoe_elec_j = 0.0
    zone_outputs: Dict[str, float] = {}
    zone_mech_inputs: Dict[str, float] = {}
    notes: List[str] = []

    for zone_name, spec in PIEZO_ZONE_SPECS.items():
        nominal_force = allocated_forces_n[zone_name]
        pulse_forces = nominal_force * pulse_multipliers
        strokes = np.minimum(spec.max_stroke_m, spec.compliance_stroke_coeff_m_per_n * pulse_forces)
        cluster_scale = 0.5 * (spec.n_series * spec.n_parallel) * 0.25
        per_sample_mech_j = 0.5 * pulse_forces * strokes * cluster_scale
        zone_mech_j = float(np.sum(per_sample_mech_j)) * event_scale
        total_mech_j += zone_mech_j
        zone_mech_inputs[zone_name] = zone_mech_j

        failed = fault_counts.get(zone_name, 0)
        surviving_branches = max(0, spec.n_parallel - failed)
        branch_factor = surviving_branches / spec.n_parallel

        eff = spec.conversion_efficiency * material_factor
        if not (0.0 <= eff <= 1.0):
            raise EnergyConservationError(f"Invalid piezo efficiency {eff} in '{zone_name}'")

        zone_elec_j = zone_mech_j * eff * branch_factor
        if zone_elec_j > zone_mech_j + EPS:
            raise EnergyConservationError(
                f"Piezo zone '{zone_name}' electrical output {zone_elec_j} J > mechanical input {zone_mech_j} J"
            )
        zone_outputs[zone_name] = zone_elec_j
        total_elec_j += zone_elec_j

        if spec.location == "shoe":
            shoe_elec_j += zone_elec_j
        else:
            suit_elec_j += zone_elec_j

        if failed > 0:
            notes.append(
                f"Piezo zone '{zone_name}' ({spec.n_series}S x {spec.n_parallel}P): "
                f"{failed} element fault(s) reduced active branches to {surviving_branches}/{spec.n_parallel}."
            )

    avg_elec_mw = (total_elec_j * 1000.0) / profile.duration_s
    max_mult = float(np.max(pulse_multipliers)) if total_events > 0.0 else 0.0
    peak_power_mw = max(avg_elec_mw, avg_elec_mw * max_mult * 3.5)
    pulse_cv = float(np.std(pulse_multipliers) / mean_mult) if mean_mult > 0.0 else 0.0

    audit: Dict[str, Any] = {
        **partition_sums,
        "double_counting_prevented": True,
        "allocated_forces_n": {k: round(v, 2) for k, v in allocated_forces_n.items()},
    }

    return PiezoelectricOutput(
        mechanical_input_j=total_mech_j,
        athlete_mechanical_work_budget_j=athlete_work_budget_j,
        raw_electrical_j=total_elec_j,
        suit_piezo_j=suit_elec_j,
        shoe_piezo_j=shoe_elec_j,
        zone_outputs_j=zone_outputs,
        zone_mechanical_inputs_j=zone_mech_inputs,
        allocated_forces_n=allocated_forces_n,
        force_allocation_audit=audit,
        peak_pulse_power_mw=peak_power_mw,
        pulse_overshoot_fraction=overshoot_fraction,
        pulse_cv=pulse_cv,
        notes=notes,
    )
