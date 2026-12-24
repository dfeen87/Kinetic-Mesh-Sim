"""Layer 3: Local rectification/conditioning & distributed dual-bus routing (V2).

Hardened V2 guarantees:
- Validates bus names strictly against VALID_BUS_NAMES.
- Eliminates `Infinity` / `NaN` when both conductive buses are severed by returning
  `effective_bus_resistance_ohm=None`, `suit_delivered_j=0.0`, and explicit
  `fault_state="ISOLATED_TOTAL_BUS_LOSS"`.
- Preserves shoe-internal piezoelectric energy routing when garment buses fail.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional

from kinetic_mesh.failure_modes import FaultConfig
from kinetic_mesh.models import (
    BusMaterialType,
    EnergyConservationError,
    MotionProfile,
    VALID_BUS_NAMES,
    validate_finite_non_negative,
)


@dataclass(frozen=True)
class BusMaterialSpec:
    """First-order electrical and mechanical-fatigue parameters for conductive yarns/traces."""

    base_resistance_ohm_per_m: float
    wash_fatigue_per_cycle: float
    flex_fatigue_per_10k_cycles: float
    base_leakage_fraction: float


BUS_MATERIAL_SPECS: Mapping[BusMaterialType, BusMaterialSpec] = {
    "silver_nanowire": BusMaterialSpec(
        base_resistance_ohm_per_m=4.5,
        wash_fatigue_per_cycle=0.018,
        flex_fatigue_per_10k_cycles=0.022,
        base_leakage_fraction=0.020,
    ),
    "graphene_yarn": BusMaterialSpec(
        base_resistance_ohm_per_m=11.0,
        wash_fatigue_per_cycle=0.004,
        flex_fatigue_per_10k_cycles=0.005,
        base_leakage_fraction=0.018,
    ),
    "cnt_coating": BusMaterialSpec(
        base_resistance_ohm_per_m=8.0,
        wash_fatigue_per_cycle=0.007,
        flex_fatigue_per_10k_cycles=0.009,
        base_leakage_fraction=0.020,
    ),
}

TENG_RECTIFIER_BASE_EFF = 0.72
PIEZO_RECTIFIER_BASE_EFF = 0.80
LEG_BUS_LENGTH_M = 1.15
EQUIVALENT_BUS_LOAD_IMPEDANCE_OHM = 180.0
ANKLE_COUPLER_BASE_EFF = 0.96
SHOE_INTERNAL_TRACE_EFF = 0.97


@dataclass(frozen=True)
class RoutingOutput:
    """Energy checkpoints, finite bus metrics, and explicit fault state for Layer 3."""

    rectified_total_j: float
    rectified_suit_j: float
    rectified_shoe_j: float
    rectified_teng_j: float
    rectified_suit_piezo_j: float
    routed_to_shoe_j: float
    suit_delivered_j: float
    shoe_delivered_j: float
    effective_bus_resistance_ohm: Optional[float]
    bus_open_circuit: bool
    fault_state: str
    suit_bus_efficiency: float
    bus_health_summary: Dict[str, str]
    notes: List[str]


def _single_bus_conductance(
    bus_name: str,
    base_bus_ohm: float,
    faults: FaultConfig,
) -> float:
    """Compute effective conductance (1/R) for one validated leg bus."""
    if bus_name not in VALID_BUS_NAMES:
        raise ValueError(f"Unknown bus name '{bus_name}'. Valid buses: {sorted(VALID_BUS_NAMES)}")
    if bus_name not in faults.cracked_buses:
        return 1.0 / base_bus_ohm
    if faults.bus_crack_severity >= 1.0:
        return 0.0
    degraded_ohm = base_bus_ohm / max(0.05, 1.0 - faults.bus_crack_severity)
    return 1.0 / degraded_ohm


def simulate_routing_layer(
    profile: MotionProfile,
    teng_raw_j: float,
    suit_piezo_raw_j: float,
    shoe_piezo_raw_j: float,
    pulse_overshoot_fraction: float,
    faults: FaultConfig,
) -> RoutingOutput:
    """Simulate local rectification/buffering followed by dual-bus routing to the shoe."""
    teng_raw = validate_finite_non_negative(teng_raw_j, "routing.teng_raw_j")
    suit_raw = validate_finite_non_negative(suit_piezo_raw_j, "routing.suit_piezo_raw_j")
    shoe_raw = validate_finite_non_negative(shoe_piezo_raw_j, "routing.shoe_piezo_raw_j")
    notes: List[str] = []

    # Sub-layer 3a: Local rectification, impedance matching, and surge-clamp clipping.
    teng_clamp_factor = max(0.60, 1.0 - 0.35 * pulse_overshoot_fraction)
    piezo_clamp_factor = max(0.65, 1.0 - 0.30 * pulse_overshoot_fraction)

    teng_rect_eff = TENG_RECTIFIER_BASE_EFF * teng_clamp_factor
    piezo_rect_eff = PIEZO_RECTIFIER_BASE_EFF * piezo_clamp_factor
    if not (0.0 <= teng_rect_eff <= 1.0) or not (0.0 <= piezo_rect_eff <= 1.0):
        raise EnergyConservationError("Rectifier efficiency exceeded physical bounds [0, 1]")

    rectified_teng_j = teng_raw * teng_rect_eff
    rectified_suit_piezo_j = suit_raw * piezo_rect_eff
    rectified_suit_j = rectified_teng_j + rectified_suit_piezo_j
    rectified_shoe_j = shoe_raw * piezo_rect_eff
    rectified_total_j = rectified_suit_j + rectified_shoe_j

    if pulse_overshoot_fraction > 0.08:
        notes.append(
            f"Irregular impact spikes caused ~{pulse_overshoot_fraction * 100:.1f}% transient overshoot, "
            "increasing local voltage-clamp clipping."
        )

    # Sub-layer 3b: Distributed dual-bus conductive network (suit -> ankle coupler -> shoe).
    mat = BUS_MATERIAL_SPECS[profile.bus_material]
    fatigue_multiplier = (
        1.0
        + mat.wash_fatigue_per_cycle * profile.wash_cycles
        + mat.flex_fatigue_per_10k_cycles * (profile.flex_cycles / 10_000.0)
    )
    single_bus_ohm = mat.base_resistance_ohm_per_m * LEG_BUS_LENGTH_M * fatigue_multiplier

    g_left = _single_bus_conductance("left_leg_bus", single_bus_ohm, faults)
    g_right = _single_bus_conductance("right_leg_bus", single_bus_ohm, faults)
    total_conductance = g_left + g_right

    bus_health: Dict[str, str] = {
        "left_leg_bus": "intact" if g_left > 0.0 and "left_leg_bus" not in faults.cracked_buses else (
            "severed" if g_left == 0.0 else "cracked"
        ),
        "right_leg_bus": "intact" if g_right > 0.0 and "right_leg_bus" not in faults.cracked_buses else (
            "severed" if g_right == 0.0 else "cracked"
        ),
    }

    bus_open_circuit = False
    effective_bus_ohm: Optional[float]
    if total_conductance <= 0.0:
        # Strict finite metrics: never emit float("inf") into results or JSON.
        effective_bus_ohm = None
        bus_open_circuit = True
        suit_bus_eff = 0.0
        suit_delivered_j = 0.0
        fault_state = "ISOLATED_TOTAL_BUS_LOSS"
        notes.append(
            "ISOLATED_TOTAL_BUS_LOSS: both conductive leg buses severed; "
            "suit-to-shoe delivery is 0.0 J while footwear piezo remains active."
        )
    elif faults.ankle_coupler_disconnected:
        effective_bus_ohm = 1.0 / total_conductance
        bus_open_circuit = True
        suit_bus_eff = 0.0
        suit_delivered_j = 0.0
        fault_state = "ISOLATED_ANKLE_DISCONNECT"
        notes.append(
            "Ankle/shoe-collar coupler disconnected: suit energy isolated safely while shoe piezo feeds hub."
        )
    else:
        effective_bus_ohm = (1.0 / total_conductance) + faults.ankle_coupler_corrosion_ohm
        ohmic_transfer_eff = EQUIVALENT_BUS_LOAD_IMPEDANCE_OHM / (
            EQUIVALENT_BUS_LOAD_IMPEDANCE_OHM + effective_bus_ohm
        )
        leakage_retention = max(0.0, 1.0 - mat.base_leakage_fraction)
        suit_bus_eff = ohmic_transfer_eff * leakage_retention * ANKLE_COUPLER_BASE_EFF
        if not (0.0 <= suit_bus_eff <= 1.0):
            raise EnergyConservationError(f"Suit bus efficiency out of [0, 1]: {suit_bus_eff}")
        suit_delivered_j = rectified_suit_j * suit_bus_eff

        if faults.cracked_buses:
            fault_state = "DEGRADED_SINGLE_BUS"
            notes.append(
                f"Single-bus crack fault ({','.join(faults.cracked_buses)}): remaining conductive path "
                f"carries suit current with elevated resistance ({effective_bus_ohm:.1f} ohm)."
            )
        elif faults.ankle_coupler_corrosion_ohm > 0.0:
            fault_state = "DEGRADED_CORRODED_COUPLER"
            notes.append(
                f"Corroded ankle coupler added {faults.ankle_coupler_corrosion_ohm:.1f} ohm "
                "contact resistance."
            )
        else:
            fault_state = "NOMINAL"

    # Footwear internal piezo clusters bypass the leg bus and ankle coupler completely.
    shoe_delivered_j = rectified_shoe_j * SHOE_INTERNAL_TRACE_EFF
    routed_to_shoe_j = suit_delivered_j + shoe_delivered_j

    return RoutingOutput(
        rectified_total_j=rectified_total_j,
        rectified_suit_j=rectified_suit_j,
        rectified_shoe_j=rectified_shoe_j,
        rectified_teng_j=rectified_teng_j,
        rectified_suit_piezo_j=rectified_suit_piezo_j,
        routed_to_shoe_j=routed_to_shoe_j,
        suit_delivered_j=suit_delivered_j,
        shoe_delivered_j=shoe_delivered_j,
        effective_bus_resistance_ohm=effective_bus_ohm,
        bus_open_circuit=bus_open_circuit,
        fault_state=fault_state,
        suit_bus_efficiency=suit_bus_eff,
        bus_health_summary=bus_health,
        notes=notes,
    )
