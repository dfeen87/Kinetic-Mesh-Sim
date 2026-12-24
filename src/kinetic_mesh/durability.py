"""Virtual Durability Laboratory simulating coupled wash, sweat, flex & impact aging (V3).

Scientific integrity guarantees:
- Separates wash cycles, sweat exposure time (hours), flex cycle counts, and impact counts
  strictly so usage patterns stress subsystems along physical axes rather than a single counter.
- Models correlated multi-mechanism degradation: hydrophobic encapsulation wear exposes
  TENG textile surfaces to heightened sweat fouling, while ionic sweat exposure corrodes
  exposed ankle magnetic couplers and conductive yarn junctions.
- Distinguishes individual component end-of-life (e.g., component health < 70%) from
  system-level loss of useful function (< 70% baseline output or pulse load qualification loss).
- Simulates modular replacement/repair policies, tracking maintenance cost proxies,
  replacement counts, and recovered lifetime useful energy vs. unrepaired run-to-failure.
- Explicitly flags all synthetic aging curves as uncalibrated engineering models rather than
  empirically measured warranted product lifetimes.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence

from kinetic_mesh.failure_modes import FaultConfig
from kinetic_mesh.layers.offload import simulate_ground_offload
from kinetic_mesh.layers.piezoelectric import simulate_piezoelectric_layer
from kinetic_mesh.layers.routing import EQUIVALENT_BUS_LOAD_IMPEDANCE_OHM, simulate_routing_layer
from kinetic_mesh.layers.storage import simulate_storage_layer
from kinetic_mesh.layers.triboelectric import simulate_triboelectric_layer
from kinetic_mesh.models import (
    DEFAULT_WEARABLE_LOAD_TARGETS,
    EPS,
    EnergyConservationError,
    MotionProfile,
    OffloadMode,
    verify_conservation,
)

ComponentId = Literal[
    "teng_encapsulation",
    "teng_surface",
    "conductive_bus",
    "ankle_coupler",
    "piezo_footwear",
]
RepairPolicy = Literal["none", "replace_modular_eol"]

# Modeled modular replacement BOM cost proxies (USD, assumed engineering estimates)
MODULAR_REPLACEMENT_COST_USD: Mapping[ComponentId, float] = {
    "ankle_coupler": 12.0,
    "teng_encapsulation": 16.0,
    "teng_surface": 22.0,
    "conductive_bus": 24.0,
    "piezo_footwear": 18.0,
}

# First-order synthetic aging rates (assumed prior to ASTM wash/sweat/flex testing)
ENCAP_WASH_DECAY_PER_CYCLE = 0.0085
ENCAP_SWEAT_DECAY_PER_HOUR = 0.0008
ENCAP_HEALTH_FLOOR = 0.15

TENG_SURF_WASH_DECAY_PER_CYCLE = 0.0020
TENG_SURF_SWEAT_CORROSION_PER_HOUR = 0.0018
TENG_SURF_HEALTH_FLOOR = 0.25

ANKLE_CORROSION_OHM_PER_SWEAT_HR = 0.62
ANKLE_CORROSION_OHM_PER_WASH = 0.35

BUS_SWEAT_DRIFT_PER_HOUR = 0.0012
PIEZO_IMPACT_DECAY_PER_100K = 0.022
PIEZO_FLEX_DECAY_PER_100K = 0.008
PIEZO_HEALTH_FLOOR = 0.40


@dataclass(frozen=True)
class UsageStressSchedule:
    """Separated physical stress exposures per simulated service cycle/period."""

    wash_cycles_per_period: int = 1
    sweat_hours_per_period: float = 1.5
    flex_cycles_per_period: int = 4000
    impact_cycles_per_period: int = 4500

    def __post_init__(self) -> None:
        if self.wash_cycles_per_period < 0:
            raise ValueError("wash_cycles_per_period must be >= 0")
        for attr in ("sweat_hours_per_period", "flex_cycles_per_period", "impact_cycles_per_period"):
            val = float(getattr(self, attr))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{attr} must be finite and >= 0")


@dataclass(frozen=True)
class CycleSnapshot:
    """Per-cycle health, cumulative exposures, energy output, and repair ledger entry."""

    cycle_index: int
    cum_wash_cycles: int
    cum_sweat_hours: float
    cum_flex_cycles: int
    cum_impact_cycles: int
    health_teng_encapsulation: float
    health_teng_surface: float
    health_conductive_bus: float
    health_ankle_coupler: float
    health_piezo_footwear: float
    effective_encapsulation: float
    effective_bus_resistance_ohm: Optional[float]
    ankle_corrosion_ohm: float
    teng_raw_j: float
    piezo_raw_j: float
    useful_energy_j: float
    wearable_rail_energy_j: float
    board_rail_energy_j: float
    normalized_system_useful: float
    replacements_this_cycle: List[str]
    cycle_maintenance_cost_usd: float
    cumulative_maintenance_cost_usd: float


@dataclass(frozen=True)
class DurabilityRunResult:
    """Complete aging trajectory and EOL/functional failure audit for one repair policy."""

    policy: RepairPolicy
    cycles_simulated: int
    component_eol_threshold: float
    system_functional_threshold: float
    baseline_useful_energy_j: float
    final_useful_energy_j: float
    final_normalized_useful: float
    cumulative_useful_energy_j: float
    first_eol_component: Optional[ComponentId]
    first_eol_cycle: Optional[int]
    component_eol_cycles: Dict[str, Optional[int]]
    system_functional_failure_cycle: Optional[int]
    replacements_performed: int
    replacement_counts_by_component: Dict[str, int]
    total_maintenance_cost_usd: float
    snapshots: List[CycleSnapshot]


@dataclass(frozen=True)
class DurabilityComparisonReport:
    """Matched unrepaired vs modular-replacement durability comparison."""

    config_hash: str
    profile_name: str
    cycles: int
    stress_schedule: UsageStressSchedule
    unrepaired: DurabilityRunResult
    modular_repair: DurabilityRunResult
    lifetime_useful_energy_gain_j: float
    lifetime_useful_energy_gain_pct: float
    energy_gain_per_maintenance_usd: Optional[float]
    bottleneck_component: Optional[ComponentId]
    recommendation: str
    calibration_disclaimer: str

    def to_dict(self, include_snapshots: bool = True) -> Dict[str, Any]:
        """Serialize strictly finite JSON-safe durability report."""
        def _clean_run(r: DurabilityRunResult) -> Dict[str, Any]:
            d = asdict(r)
            if not include_snapshots:
                d.pop("snapshots", None)
            return d

        return {
            "config_hash": self.config_hash,
            "profile_name": self.profile_name,
            "cycles": self.cycles,
            "stress_schedule": asdict(self.stress_schedule),
            "unrepaired": _clean_run(self.unrepaired),
            "modular_repair": _clean_run(self.modular_repair),
            "lifetime_useful_energy_gain_j": self.lifetime_useful_energy_gain_j,
            "lifetime_useful_energy_gain_pct": self.lifetime_useful_energy_gain_pct,
            "energy_gain_per_maintenance_usd": self.energy_gain_per_maintenance_usd,
            "bottleneck_component": self.bottleneck_component,
            "recommendation": self.recommendation,
            "calibration_disclaimer": self.calibration_disclaimer,
        }


def _simulate_single_policy(
    *,
    profile: MotionProfile,
    faults: FaultConfig,
    offload_mode: OffloadMode,
    cycles: int,
    schedule: UsageStressSchedule,
    component_eol_threshold: float,
    system_functional_threshold: float,
    policy: RepairPolicy,
) -> DurabilityRunResult:
    # Maintain independent component-level age states so replacing one modular part resets only that part
    comp_ages: Dict[ComponentId, Dict[str, float]] = {
        "teng_encapsulation": {"wash": 0.0, "sweat_hr": 0.0},
        "teng_surface": {"wash": 0.0, "sweat_hr": 0.0, "encap_penalty": 0.0},
        "conductive_bus": {"wash": 0.0, "sweat_hr": 0.0, "flex": 0.0},
        "ankle_coupler": {"wash": 0.0, "sweat_hr": 0.0},
        "piezo_footwear": {"flex": 0.0, "impact": 0.0},
    }

    cum_wash = 0
    cum_sweat = 0.0
    cum_flex = 0
    cum_impact = 0

    first_eol_comp: Optional[ComponentId] = None
    first_eol_cyc: Optional[int] = None
    eol_map: Dict[str, Optional[int]] = {c: None for c in comp_ages}
    sys_fail_cyc: Optional[int] = None

    replacements_performed = 0
    replacement_counts: Dict[str, int] = {c: 0 for c in comp_ages}
    cum_maint_cost = 0.0
    snapshots: List[CycleSnapshot] = []
    baseline_useful_j: Optional[float] = None
    baseline_bus_eff: Optional[float] = None
    cum_useful_j = 0.0

    # Strip baseline cumulative age counters cleanly to start at true relative baseline
    base_profile = replace(profile, wash_cycles=0, flex_cycles=0)

    for cyc in range(cycles + 1):
        # 1. Compute component health curves from component-specific accumulated exposures + correlations
        h_encap = max(
            ENCAP_HEALTH_FLOOR,
            math.exp(
                -ENCAP_WASH_DECAY_PER_CYCLE * comp_ages["teng_encapsulation"]["wash"]
                - ENCAP_SWEAT_DECAY_PER_HOUR * comp_ages["teng_encapsulation"]["sweat_hr"]
            ),
        )
        eff_encap = min(1.0, max(0.05, base_profile.encapsulation_protection * h_encap))

        # Correlated fouling: worn encapsulation accelerates sweat ingress onto TENG dielectric
        fouling_mult = 1.0 + 1.8 * max(0.0, 1.0 - h_encap)
        h_teng_surf = max(
            TENG_SURF_HEALTH_FLOOR,
            math.exp(
                -TENG_SURF_WASH_DECAY_PER_CYCLE * comp_ages["teng_surface"]["wash"]
                - TENG_SURF_SWEAT_CORROSION_PER_HOUR * comp_ages["teng_surface"]["sweat_hr"] * fouling_mult
                - comp_ages["teng_surface"]["encap_penalty"]
            ),
        )

        # Ankle coupler galvanic/ionic contact resistance
        ankle_ohm = faults.ankle_coupler_corrosion_ohm + (
            ANKLE_CORROSION_OHM_PER_SWEAT_HR * comp_ages["ankle_coupler"]["sweat_hr"]
            + ANKLE_CORROSION_OHM_PER_WASH * comp_ages["ankle_coupler"]["wash"]
        )
        h_coupler = EQUIVALENT_BUS_LOAD_IMPEDANCE_OHM / (EQUIVALENT_BUS_LOAD_IMPEDANCE_OHM + ankle_ohm)

        # Piezo PVDF depolarization & electrode strain fatigue
        p_imp_norm = comp_ages["piezo_footwear"]["impact"] / 100_000.0
        p_flex_norm = comp_ages["piezo_footwear"]["flex"] / 100_000.0
        h_piezo = max(
            PIEZO_HEALTH_FLOOR,
            math.exp(-PIEZO_IMPACT_DECAY_PER_100K * p_imp_norm - PIEZO_FLEX_DECAY_PER_100K * p_flex_norm),
        )

        # Conductive bus aged resistance (fed directly into simulate_routing_layer)
        aged_prof = replace(
            base_profile,
            encapsulation_protection=eff_encap,
            wash_cycles=int(round(comp_ages["conductive_bus"]["wash"])),
            flex_cycles=int(
                round(
                    comp_ages["conductive_bus"]["flex"]
                    + comp_ages["conductive_bus"]["sweat_hr"] * 250.0  # correlated sweat-flex corrosion drift
                )
            ),
        )
        aged_faults = replace(faults, ankle_coupler_corrosion_ohm=ankle_ohm)

        # 2. Execute full 5-layer simulation with aged parameters & verify conservation
        teng_out = simulate_triboelectric_layer(aged_prof, cell_faults=aged_faults.disabled_teng_cells)
        piezo_out = simulate_piezoelectric_layer(aged_prof, piezo_faults=aged_faults.piezo_faults)

        scaled_teng_raw = teng_out.raw_electrical_j * h_teng_surf
        scaled_suit_piezo = piezo_out.suit_piezo_j * h_piezo
        scaled_shoe_piezo = piezo_out.shoe_piezo_j * h_piezo
        total_mech_j = teng_out.mechanical_input_j + piezo_out.mechanical_input_j
        if scaled_teng_raw + scaled_suit_piezo + scaled_shoe_piezo > total_mech_j + EPS:
            raise EnergyConservationError("Durability scaling violated transducer conservation")

        routing_out = simulate_routing_layer(
            aged_prof,
            teng_raw_j=scaled_teng_raw,
            suit_piezo_raw_j=scaled_suit_piezo,
            shoe_piezo_raw_j=scaled_shoe_piezo,
            pulse_overshoot_fraction=piezo_out.pulse_overshoot_fraction,
            faults=aged_faults,
        )
        # Isolate pure bus-path ohmic retention excluding coupler resistance for h_bus metric
        pure_bus_faults = replace(aged_faults, ankle_coupler_corrosion_ohm=0.0)
        pure_bus_route = simulate_routing_layer(
            aged_prof,
            teng_raw_j=scaled_teng_raw,
            suit_piezo_raw_j=scaled_suit_piezo,
            shoe_piezo_raw_j=scaled_shoe_piezo,
            pulse_overshoot_fraction=piezo_out.pulse_overshoot_fraction,
            faults=pure_bus_faults,
        )
        if baseline_bus_eff is None:
            baseline_bus_eff = max(1e-9, pure_bus_route.suit_bus_efficiency)
        h_bus = (
            min(1.0, pure_bus_route.suit_bus_efficiency / baseline_bus_eff)
            if not pure_bus_route.bus_open_circuit
            else 0.0
        )

        zone_contrib: Dict[str, float] = {}
        for z, val in teng_out.zone_outputs_j.items():
            zone_contrib[f"teng:{z}"] = val * h_teng_surf
        for z, val in piezo_out.zone_outputs_j.items():
            zone_contrib[f"piezo:{z}"] = val * h_piezo

        storage_out = simulate_storage_layer(
            aged_prof,
            routed_energy_j=routing_out.routed_to_shoe_j,
            peak_pulse_power_mw=piezo_out.peak_pulse_power_mw * h_piezo,
            zone_contributions_j=zone_contrib,
        )
        offload_out = simulate_ground_offload(
            offload_delivered_j=storage_out.offload_delivered_j,
            mode=offload_mode,
            faults=aged_faults,
        )

        useful_j = storage_out.useful_bypass_j + offload_out.regulated_output_j
        if baseline_useful_j is None:
            baseline_useful_j = useful_j
        norm_useful = (useful_j / baseline_useful_j) if baseline_useful_j > 0.0 else 0.0
        cum_useful_j += useful_j if cyc > 0 else 0.0

        healths: Dict[ComponentId, float] = {
            "teng_encapsulation": h_encap,
            "teng_surface": h_teng_surf,
            "conductive_bus": h_bus,
            "ankle_coupler": h_coupler,
            "piezo_footwear": h_piezo,
        }

        # Check component EOL & system-level failure BEFORE modular replacement executes at cycle end
        replacements_here: List[str] = []
        cycle_cost = 0.0
        for comp_id, h_val in healths.items():
            if h_val < component_eol_threshold - 1e-12:
                if eol_map[comp_id] is None:
                    eol_map[comp_id] = cyc
                if first_eol_comp is None:
                    first_eol_comp = comp_id
                    first_eol_cyc = cyc
                if policy == "replace_modular_eol":
                    replacements_here.append(comp_id)
                    replacements_performed += 1
                    replacement_counts[comp_id] += 1
                    cost = MODULAR_REPLACEMENT_COST_USD[comp_id]
                    cycle_cost += cost
                    cum_maint_cost += cost
                    for k in comp_ages[comp_id]:
                        comp_ages[comp_id][k] = 0.0

        if sys_fail_cyc is None and norm_useful < system_functional_threshold - 1e-12:
            sys_fail_cyc = cyc

        snapshots.append(
            CycleSnapshot(
                cycle_index=cyc,
                cum_wash_cycles=cum_wash,
                cum_sweat_hours=cum_sweat,
                cum_flex_cycles=cum_flex,
                cum_impact_cycles=cum_impact,
                health_teng_encapsulation=round(h_encap, 6),
                health_teng_surface=round(h_teng_surf, 6),
                health_conductive_bus=round(h_bus, 6),
                health_ankle_coupler=round(h_coupler, 6),
                health_piezo_footwear=round(h_piezo, 6),
                effective_encapsulation=round(eff_encap, 6),
                effective_bus_resistance_ohm=routing_out.effective_bus_resistance_ohm,
                ankle_corrosion_ohm=round(ankle_ohm, 4),
                teng_raw_j=scaled_teng_raw,
                piezo_raw_j=scaled_suit_piezo + scaled_shoe_piezo,
                useful_energy_j=useful_j,
                wearable_rail_energy_j=storage_out.useful_bypass_j,
                board_rail_energy_j=offload_out.regulated_output_j,
                normalized_system_useful=norm_useful,
                replacements_this_cycle=replacements_here,
                cycle_maintenance_cost_usd=cycle_cost,
                cumulative_maintenance_cost_usd=cum_maint_cost,
            )
        )

        # Advance independent exposures into next period
        if cyc < cycles:
            cum_wash += schedule.wash_cycles_per_period
            cum_sweat += schedule.sweat_hours_per_period
            cum_flex += schedule.flex_cycles_per_period
            cum_impact += schedule.impact_cycles_per_period

            comp_ages["teng_encapsulation"]["wash"] += schedule.wash_cycles_per_period
            comp_ages["teng_encapsulation"]["sweat_hr"] += schedule.sweat_hours_per_period
            comp_ages["teng_surface"]["wash"] += schedule.wash_cycles_per_period
            comp_ages["teng_surface"]["sweat_hr"] += schedule.sweat_hours_per_period
            comp_ages["conductive_bus"]["wash"] += schedule.wash_cycles_per_period
            comp_ages["conductive_bus"]["sweat_hr"] += schedule.sweat_hours_per_period
            comp_ages["conductive_bus"]["flex"] += schedule.flex_cycles_per_period
            comp_ages["ankle_coupler"]["wash"] += schedule.wash_cycles_per_period
            comp_ages["ankle_coupler"]["sweat_hr"] += schedule.sweat_hours_per_period
            comp_ages["piezo_footwear"]["flex"] += schedule.flex_cycles_per_period
            comp_ages["piezo_footwear"]["impact"] += schedule.impact_cycles_per_period

    assert baseline_useful_j is not None
    return DurabilityRunResult(
        policy=policy,
        cycles_simulated=cycles,
        component_eol_threshold=component_eol_threshold,
        system_functional_threshold=system_functional_threshold,
        baseline_useful_energy_j=baseline_useful_j,
        final_useful_energy_j=snapshots[-1].useful_energy_j,
        final_normalized_useful=snapshots[-1].normalized_system_useful,
        cumulative_useful_energy_j=cum_useful_j,
        first_eol_component=first_eol_comp,
        first_eol_cycle=first_eol_cyc,
        component_eol_cycles=eol_map,
        system_functional_failure_cycle=sys_fail_cyc,
        replacements_performed=replacements_performed,
        replacement_counts_by_component=replacement_counts,
        total_maintenance_cost_usd=cum_maint_cost,
        snapshots=snapshots,
    )


def run_durability_lab(
    *,
    profile: MotionProfile,
    faults: Optional[FaultConfig] = None,
    offload_mode: OffloadMode = "direct",
    cycles: int = 80,
    schedule: Optional[UsageStressSchedule] = None,
    component_eol_threshold: float = 0.70,
    system_functional_threshold: float = 0.70,
) -> DurabilityComparisonReport:
    """Run paired unrepaired vs modular-replacement degradation simulations over `cycles`."""
    if cycles < 1 or cycles > 2000:
        raise ValueError(f"cycles must lie in [1, 2000], got {cycles}")
    if not (0.0 < component_eol_threshold < 1.0) or not (0.0 < system_functional_threshold < 1.0):
        raise ValueError("EOL thresholds must lie in (0.0, 1.0)")

    act_faults = faults or FaultConfig()
    stress = schedule or UsageStressSchedule()

    cfg_hash = hashlib.sha256(
        json.dumps(
            {
                "profile": asdict(profile),
                "faults": asdict(act_faults),
                "offload_mode": offload_mode,
                "cycles": cycles,
                "stress": asdict(stress),
                "comp_eol": component_eol_threshold,
                "sys_eol": system_functional_threshold,
            },
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()[:16]

    unrepaired = _simulate_single_policy(
        profile=profile,
        faults=act_faults,
        offload_mode=offload_mode,
        cycles=cycles,
        schedule=stress,
        component_eol_threshold=component_eol_threshold,
        system_functional_threshold=system_functional_threshold,
        policy="none",
    )
    repaired = _simulate_single_policy(
        profile=profile,
        faults=act_faults,
        offload_mode=offload_mode,
        cycles=cycles,
        schedule=stress,
        component_eol_threshold=component_eol_threshold,
        system_functional_threshold=system_functional_threshold,
        policy="replace_modular_eol",
    )

    gain_j = repaired.cumulative_useful_energy_j - unrepaired.cumulative_useful_energy_j
    gain_pct = (
        (gain_j / unrepaired.cumulative_useful_energy_j) * 100.0
        if unrepaired.cumulative_useful_energy_j > 0.0
        else 0.0
    )
    gain_per_usd: Optional[float] = (
        gain_j / repaired.total_maintenance_cost_usd
        if repaired.total_maintenance_cost_usd > 0.0
        else None
    )

    bottleneck = unrepaired.first_eol_component
    if bottleneck is not None:
        rec = (
            f"Design '{bottleneck}' as a quick-release modular field-replaceable unit "
            f"(first component < {component_eol_threshold*100:.0f}% health at cycle {unrepaired.first_eol_cycle}; "
            f"unrepaired system failure at cycle {unrepaired.system_functional_failure_cycle})."
        )
    else:
        rec = (
            f"No subsystem dropped below {component_eol_threshold*100:.0f}% health over {cycles} synthetic cycles."
        )

    return DurabilityComparisonReport(
        config_hash=cfg_hash,
        profile_name=profile.name,
        cycles=cycles,
        stress_schedule=stress,
        unrepaired=unrepaired,
        modular_repair=repaired,
        lifetime_useful_energy_gain_j=gain_j,
        lifetime_useful_energy_gain_pct=gain_pct,
        energy_gain_per_maintenance_usd=gain_per_usd,
        bottleneck_component=bottleneck,
        recommendation=rec,
        calibration_disclaimer=(
            "Synthetic aging cycles reflect assumed exponential/linear degradation constants prior to "
            "ISO 6330 wash, artificial sweat, flex-fatigue, and insole impact testing; DO NOT interpret "
            "cycles as warranted consumer product lifetime."
        ),
    )
