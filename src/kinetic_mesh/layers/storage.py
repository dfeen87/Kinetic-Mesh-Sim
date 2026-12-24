"""Layer 4: Footwear hybrid storage hub & energy-aware PMU with closed energy ledger (V2).

Enforces the exact closed PMU/storage balance equation (within EPS):
    input_to_pmu_j == stored_delta_j + useful_bypass_j + storage_loss_j + offload_delivered_j

Key V2 fixes:
- Useful energy routed directly to sensors (`useful_bypass_j`) is tracked in its own
  explicit bucket and NEVER lumped into `storage_loss_j`.
- Retained energy remaining in the supercapacitor / micro-battery at session end
  (`stored_delta_j`) is explicitly separated from losses and offloaded transfer energy.
- Discharge during finite offload transfer windows accounts for supercapacitor and
  battery discharge efficiencies plus minimum PMU keep-alive reserve.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from kinetic_mesh.models import (
    EPS,
    EnergyConservationError,
    MotionProfile,
    validate_finite_non_negative,
)


# First-order footwear hybrid storage & PMU constants
SUPERCAP_CAPACITANCE_F = 0.22
SUPERCAP_MAX_V = 5.0
SUPERCAP_MIN_V = 1.8
SUPERCAP_MAX_USABLE_J = 0.5 * SUPERCAP_CAPACITANCE_F * (SUPERCAP_MAX_V**2 - SUPERCAP_MIN_V**2)
SUPERCAP_ACCEPTANCE_EFF = 0.93
SUPERCAP_DISCHARGE_EFF = 0.96

MICROBATTERY_CAPACITY_MWH = 38.0  # ~10 mAh @ 3.8 V solid-state flexible cell
MICROBATTERY_CAPACITY_J = MICROBATTERY_CAPACITY_MWH * 3.6
MICROBATTERY_CHARGE_EFF = 0.89
MICROBATTERY_DISCHARGE_EFF = 0.93

PMU_QUIESCENT_AND_LEAKAGE_MW = 0.012  # ~12 uW combined quiescent + self-discharge drain
BYPASS_PASS_EFF = 0.95
MAX_BYPASS_SENSING_POWER_MW = 0.40
PMU_RETENTION_RESERVE_FRACTION = 0.08  # 8% keep-alive / deep-discharge protection floor
MAX_OFFLOAD_DISCHARGE_POWER_MW = 120.0


@dataclass(frozen=True)
class StorageOutput:
    """Closed energy ledger and PMU telemetry for the footwear hybrid storage hub."""

    input_to_pmu_j: float
    stored_delta_j: float
    useful_bypass_j: float
    offload_delivered_j: float
    storage_loss_j: float
    supercap_retained_j: float
    battery_retained_j: float
    supercap_overflow_to_battery_j: float
    battery_overcharge_overflow_j: float
    leakage_loss_j: float
    telemetry: Dict[str, Any]
    pmu_events: Dict[str, Any]
    notes: List[str]


def simulate_storage_layer(
    profile: MotionProfile,
    routed_energy_j: float,
    peak_pulse_power_mw: float,
    zone_contributions_j: Dict[str, float],
) -> StorageOutput:
    """Simulate hybrid supercap/micro-battery storage and enforce closed PMU accounting."""
    input_to_pmu_j = validate_finite_non_negative(routed_energy_j, "storage.input_to_pmu_j")
    notes: List[str] = []
    remaining_in_j = input_to_pmu_j

    # 1. PMU voltage clamp / surge shunt under irregular high peaks (actual dissipation loss)
    surge_clamp_threshold_mw = 60.0
    surge_events_clamped = 0
    surge_shunted_j = 0.0
    if peak_pulse_power_mw > surge_clamp_threshold_mw and remaining_in_j > 0.0:
        excess_ratio = min(0.06, (peak_pulse_power_mw - surge_clamp_threshold_mw) / 1000.0)
        surge_shunted_j = remaining_in_j * excess_ratio
        remaining_in_j -= surge_shunted_j
        surge_events_clamped = max(1, int(round(profile.jump_rate_hz * profile.duration_s * 0.25)) or 1)
        notes.append(
            f"PMU voltage clamp triggered {surge_events_clamped}x on peak spikes "
            f"({peak_pulse_power_mw:.1f} mW peak), shunting {surge_shunted_j * 1000:.2f} mJ safely."
        )

    # 2. Direct sensor bypass path (tracked explicitly as useful_bypass_j, never a loss)
    useful_bypass_j = 0.0
    bypass_pass_loss_j = 0.0
    if profile.bypass_to_sense and remaining_in_j > 0.0:
        max_bypass_in_j = (MAX_BYPASS_SENSING_POWER_MW / 1000.0) * profile.duration_s
        bypass_in_j = min(remaining_in_j * 0.25, max_bypass_in_j)
        useful_bypass_j = bypass_in_j * BYPASS_PASS_EFF
        bypass_pass_loss_j = bypass_in_j - useful_bypass_j
        remaining_in_j -= bypass_in_j
        notes.append(
            f"PMU bypass-to-sense delivered {useful_bypass_j * 1000:.2f} mJ directly to on-shoe sensors "
            f"(pass-FET loss={bypass_pass_loss_j * 1000:.2f} mJ)."
        )

    # 3. Supercapacitor pulse buffer acceptance
    sc_gross_j = remaining_in_j * SUPERCAP_ACCEPTANCE_EFF
    sc_accept_loss_j = remaining_in_j - sc_gross_j
    sc_kept_j = min(sc_gross_j, SUPERCAP_MAX_USABLE_J)
    overflow_to_battery_in_j = max(0.0, sc_gross_j - sc_kept_j)

    # 4. Solid-state micro-battery charge acceptance & overcharge protection
    batt_charged_raw_j = overflow_to_battery_in_j * MICROBATTERY_CHARGE_EFF
    batt_charge_loss_j = overflow_to_battery_in_j - batt_charged_raw_j
    overcharge_events = 0
    overcharge_clamped_j = 0.0
    if batt_charged_raw_j > MICROBATTERY_CAPACITY_J:
        overcharge_events = 1
        overcharge_clamped_j = batt_charged_raw_j - MICROBATTERY_CAPACITY_J
        batt_kept_j = MICROBATTERY_CAPACITY_J
        notes.append(
            "PMU overcharge protection engaged: micro-battery reached 100% capacity; excess clamped."
        )
    else:
        batt_kept_j = batt_charged_raw_j

    # 5. Quiescent PMU draw + self-discharge leakage during session
    raw_leakage_j = (PMU_QUIESCENT_AND_LEAKAGE_MW / 1000.0) * profile.duration_s
    gross_accum_j = sc_kept_j + batt_kept_j
    leakage_loss_j = min(gross_accum_j, raw_leakage_j)

    if gross_accum_j > 0.0:
        retention_scale = (gross_accum_j - leakage_loss_j) / gross_accum_j
    else:
        retention_scale = 0.0

    sc_after_leak_j = sc_kept_j * retention_scale
    batt_after_leak_j = batt_kept_j * retention_scale

    # 6. Finite ground-board offload window withdrawal vs. retained end-of-session reserve
    max_sc_withdrawable = sc_after_leak_j * (1.0 - PMU_RETENTION_RESERVE_FRACTION)
    max_batt_withdrawable = batt_after_leak_j * (1.0 - PMU_RETENTION_RESERVE_FRACTION)
    max_offload_extract_j = (MAX_OFFLOAD_DISCHARGE_POWER_MW / 1000.0) * profile.offload_duration_s

    target_extract_j = min(max_sc_withdrawable + max_batt_withdrawable, max_offload_extract_j)
    sc_drawn_j = min(max_sc_withdrawable, target_extract_j)
    batt_drawn_j = min(max_batt_withdrawable, max(0.0, target_extract_j - sc_drawn_j))

    sc_retained_j = sc_after_leak_j - sc_drawn_j
    batt_retained_j = batt_after_leak_j - batt_drawn_j
    stored_delta_j = sc_retained_j + batt_retained_j

    sc_out_j = sc_drawn_j * SUPERCAP_DISCHARGE_EFF
    batt_out_j = batt_drawn_j * MICROBATTERY_DISCHARGE_EFF
    offload_delivered_j = sc_out_j + batt_out_j
    discharge_loss_j = (sc_drawn_j - sc_out_j) + (batt_drawn_j - batt_out_j)

    storage_loss_j = (
        surge_shunted_j
        + bypass_pass_loss_j
        + sc_accept_loss_j
        + batt_charge_loss_j
        + overcharge_clamped_j
        + leakage_loss_j
        + discharge_loss_j
    )

    # Closed PMU balance invariant verification (no silent drift)
    reconciled_sum = stored_delta_j + useful_bypass_j + storage_loss_j + offload_delivered_j
    if abs(reconciled_sum - input_to_pmu_j) > EPS:
        raise EnergyConservationError(
            f"Storage/PMU balance mismatch: input={input_to_pmu_j:.12g} J vs "
            f"sum={reconciled_sum:.12g} J"
        )

    dominant_zone = (
        max(zone_contributions_j, key=zone_contributions_j.get) if zone_contributions_j else "none"
    )
    telemetry: Dict[str, Any] = {
        "supercap_capacity_j": round(SUPERCAP_MAX_USABLE_J, 4),
        "supercap_pre_offload_j": round(sc_after_leak_j, 6),
        "supercap_retained_j": round(sc_retained_j, 6),
        "supercap_overflow_to_battery_j": round(overflow_to_battery_in_j, 6),
        "supercap_pre_offload_soc": round(sc_after_leak_j / SUPERCAP_MAX_USABLE_J, 4),
        "battery_capacity_j": round(MICROBATTERY_CAPACITY_J, 2),
        "battery_pre_offload_j": round(batt_after_leak_j, 6),
        "battery_retained_j": round(batt_retained_j, 6),
        "battery_overcharge_overflow_j": round(overcharge_clamped_j, 6),
        "battery_pre_offload_soc": round(batt_after_leak_j / MICROBATTERY_CAPACITY_J, 5),
        "stored_delta_j": round(stored_delta_j, 6),
        "useful_bypass_j": round(useful_bypass_j, 6),
        "offload_delivered_j": round(offload_delivered_j, 6),
        "storage_loss_j": round(storage_loss_j, 6),
        "offload_window_s": profile.offload_duration_s,
        "dominant_anatomical_zone": dominant_zone,
    }
    pmu_events: Dict[str, Any] = {
        "surge_clamp_active": surge_events_clamped > 0,
        "surge_events_clamped": surge_events_clamped,
        "overcharge_protection_triggered": overcharge_events > 0,
        "overcharge_events": overcharge_events,
        "bypass_to_sense_enabled": profile.bypass_to_sense,
    }

    return StorageOutput(
        input_to_pmu_j=input_to_pmu_j,
        stored_delta_j=stored_delta_j,
        useful_bypass_j=useful_bypass_j,
        offload_delivered_j=offload_delivered_j,
        storage_loss_j=storage_loss_j,
        supercap_retained_j=sc_retained_j,
        battery_retained_j=batt_retained_j,
        supercap_overflow_to_battery_j=overflow_to_battery_in_j,
        battery_overcharge_overflow_j=overcharge_clamped_j,
        leakage_loss_j=leakage_loss_j,
        telemetry=telemetry,
        pmu_events=pmu_events,
        notes=notes,
    )
