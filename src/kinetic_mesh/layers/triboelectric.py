"""Layer 1/2a: Modular textile triboelectric nanogenerator (TENG) mesh simulator (V2).

Implements Section 2 of the source paper:
- Anatomical panel zones: upper_arms, thighs, torso_side_panels, inner_knee, shoulder_seams.
- Non-overlapping kinematic motion channels decoupled from shoe/joint impact loading.
- Modular generator cells per panel so damaged regions can be isolated without
  disabling the full garment.
- Negative/positive triboelectric pairs (fluoropolymer paired with nylon/TPU/polyester).
- Hydrophobic breathable encapsulation and monotonic sweat/humidity attenuation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from kinetic_mesh.failure_modes import TengCellFault
from kinetic_mesh.models import EPS, EnergyConservationError, MotionProfile, TengPairType


@dataclass(frozen=True)
class TengZoneSpec:
    """First-order geometric and biomechanical coupling profile for a TENG textile zone."""

    name: str
    cells: int
    total_area_cm2: float
    # Convex weights on (stride_cadence_norm, arm_swing_intensity, torso_rotation_intensity)
    motion_weights: Tuple[float, float, float]
    micro_texture_gain: float


# First-order modular textile panel specifications aligned with Section 2 zones.
# Motion weights sum to 1.0 within each zone and draw strictly from textile shear displacement.
TENG_ZONE_SPECS: Dict[str, TengZoneSpec] = {
    "upper_arms": TengZoneSpec(
        name="upper_arms",
        cells=4,
        total_area_cm2=140.0,
        motion_weights=(0.25, 0.65, 0.10),
        micro_texture_gain=1.25,
    ),
    "thighs": TengZoneSpec(
        name="thighs",
        cells=4,
        total_area_cm2=220.0,
        motion_weights=(0.75, 0.10, 0.15),
        micro_texture_gain=1.25,
    ),
    "torso_side_panels": TengZoneSpec(
        name="torso_side_panels",
        cells=4,
        total_area_cm2=200.0,
        motion_weights=(0.20, 0.35, 0.45),
        micro_texture_gain=1.20,
    ),
    "inner_knee": TengZoneSpec(
        name="inner_knee",
        cells=4,
        total_area_cm2=90.0,
        motion_weights=(0.85, 0.05, 0.10),
        micro_texture_gain=1.30,
    ),
    "shoulder_seams": TengZoneSpec(
        name="shoulder_seams",
        cells=4,
        total_area_cm2=110.0,
        motion_weights=(0.15, 0.55, 0.30),
        micro_texture_gain=1.20,
    ),
}

TENG_PAIR_FACTORS: Mapping[TengPairType, float] = {
    "fluoropolymer_nylon": 1.00,
    "fluoropolymer_tpu": 0.92,
    "fluoropolymer_polyester": 0.86,
}

# First-order parameters linked to provenance.py
BASE_MECH_WORK_J_PER_CYCLE_CM2 = 2.4e-5
BASE_TENG_CONVERSION_EFF = 0.045
MOISTURE_ATTENUATION_COEFF = 2.80
WASH_AGING_RATE_PER_CYCLE = 0.0025
MAX_WASH_RETENTION_FLOOR = 0.65
REFERENCE_STRIDE_HZ = 3.5


@dataclass(frozen=True)
class TriboelectricOutput:
    """Outputs and diagnostics from the modular textile TENG layer."""

    mechanical_input_j: float
    raw_electrical_j: float
    zone_outputs_j: Dict[str, float]
    zone_mechanical_inputs_j: Dict[str, float]
    zone_active_cells: Dict[str, int]
    total_cells: int
    active_cells: int
    isolated_cells: int
    moisture_attenuation_factor: float
    wash_retention_factor: float
    notes: List[str]


def simulate_triboelectric_layer(
    profile: MotionProfile,
    cell_faults: Optional[Sequence[TengCellFault]] = None,
) -> TriboelectricOutput:
    """Simulate modular textile TENG energy capture across all five garment zones."""
    fault_map: Dict[str, Dict[int, str]] = {zone: {} for zone in TENG_ZONE_SPECS}
    for fault in cell_faults or ():
        if fault.zone not in TENG_ZONE_SPECS:
            raise ValueError(
                f"Unknown TENG zone '{fault.zone}'. Valid zones: {sorted(TENG_ZONE_SPECS)}"
            )
        spec = TENG_ZONE_SPECS[fault.zone]
        if fault.cell_index >= spec.cells:
            raise ValueError(
                f"Invalid cell_index {fault.cell_index} for zone '{fault.zone}' "
                f"(valid range: 0..{spec.cells - 1})"
            )
        fault_map[fault.zone][fault.cell_index] = fault.mode

    cycle_freq_hz = max(0.0, 0.5 * profile.stride_freq_hz + 0.35 * profile.lateral_cut_intensity)
    total_cycles = cycle_freq_hz * profile.duration_s

    cadence_norm = min(1.5, profile.stride_freq_hz / REFERENCE_STRIDE_HZ)
    pair_factor = TENG_PAIR_FACTORS[profile.teng_pair]

    raw_moisture_index = 0.45 * profile.humidity_rh + 0.55 * profile.sweat_level
    exposed_moisture = raw_moisture_index * (1.0 - profile.encapsulation_protection)
    moisture_factor = math.exp(-MOISTURE_ATTENUATION_COEFF * exposed_moisture)

    wash_retention = max(
        MAX_WASH_RETENTION_FLOOR,
        1.0 - WASH_AGING_RATE_PER_CYCLE * profile.wash_cycles,
    )

    total_mech_j = 0.0
    total_elec_j = 0.0
    zone_outputs: Dict[str, float] = {}
    zone_mech_inputs: Dict[str, float] = {}
    zone_active_cells: Dict[str, int] = {}
    total_cells = 0
    active_cells = 0
    isolated_cells = 0
    notes: List[str] = []

    for zone_name, spec in TENG_ZONE_SPECS.items():
        w_cadence, w_arm, w_torso = spec.motion_weights
        if abs((w_cadence + w_arm + w_torso) - 1.0) > 1e-9:
            raise EnergyConservationError(
                f"TENG motion_weights for '{zone_name}' must sum to 1.0"
            )
        zone_drive = (
            w_cadence * cadence_norm
            + w_arm * profile.arm_swing_intensity
            + w_torso * profile.torso_rotation_intensity
        )
        zone_drive = max(0.0, min(1.6, zone_drive))

        zone_mech_j = (
            spec.total_area_cm2
            * BASE_MECH_WORK_J_PER_CYCLE_CM2
            * zone_drive
            * profile.garment_fit_factor
            * total_cycles
        )
        total_mech_j += zone_mech_j
        zone_mech_inputs[zone_name] = zone_mech_j

        zone_faults = fault_map[zone_name]
        n_isolated = len(zone_faults)
        n_active = max(0, spec.cells - n_isolated)
        total_cells += spec.cells
        active_cells += n_active
        isolated_cells += n_isolated
        zone_active_cells[zone_name] = n_active

        active_fraction = n_active / spec.cells
        effective_conv_eff = (
            BASE_TENG_CONVERSION_EFF
            * pair_factor
            * spec.micro_texture_gain
            * moisture_factor
            * wash_retention
        )
        if not (0.0 <= effective_conv_eff <= 1.0):
            raise EnergyConservationError(
                f"Invalid TENG conversion efficiency {effective_conv_eff} in '{zone_name}'"
            )

        zone_elec_j = zone_mech_j * effective_conv_eff * active_fraction
        if zone_elec_j > zone_mech_j + EPS:
            raise EnergyConservationError(
                f"TENG zone '{zone_name}' electrical output {zone_elec_j} J > mechanical input {zone_mech_j} J"
            )
        zone_outputs[zone_name] = zone_elec_j
        total_elec_j += zone_elec_j

        if n_isolated > 0:
            modes = ",".join(f"c{idx}:{mode}" for idx, mode in sorted(zone_faults.items()))
            notes.append(
                f"Isolated {n_isolated}/{spec.cells} modular TENG cell(s) in '{zone_name}' ({modes}); "
                f"surviving {n_active} cell(s) remain online."
            )

    if moisture_factor < 0.50:
        notes.append(
            f"Severe sweat/humidity TENG charge attenuation (factor={moisture_factor:.2f}, "
            f"encapsulation={profile.encapsulation_protection:.2f})."
        )

    return TriboelectricOutput(
        mechanical_input_j=total_mech_j,
        raw_electrical_j=total_elec_j,
        zone_outputs_j=zone_outputs,
        zone_mechanical_inputs_j=zone_mech_inputs,
        zone_active_cells=zone_active_cells,
        total_cells=total_cells,
        active_cells=active_cells,
        isolated_cells=isolated_cells,
        moisture_attenuation_factor=moisture_factor,
        wash_retention_factor=wash_retention,
        notes=notes,
    )
