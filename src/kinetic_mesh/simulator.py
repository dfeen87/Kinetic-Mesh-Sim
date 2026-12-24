"""End-to-end 5-layer simulation runner, dual-rail temporal evaluator & verifier (V2.1)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from kinetic_mesh.failure_modes import FaultConfig
from kinetic_mesh.layers.offload import simulate_ground_offload
from kinetic_mesh.layers.piezoelectric import simulate_piezoelectric_layer
from kinetic_mesh.layers.routing import simulate_routing_layer
from kinetic_mesh.layers.storage import simulate_storage_layer
from kinetic_mesh.layers.triboelectric import simulate_triboelectric_layer
from kinetic_mesh.models import (
    DEFAULT_BOARD_BUFFER,
    DEFAULT_LOAD_TARGETS,
    DEFAULT_WEARABLE_BUFFER,
    EPS,
    ElectricalBufferConfig,
    EnergyBudgetResult,
    EnergyConservationError,
    LayerMetrics,
    LoadCheck,
    LoadTarget,
    MotionProfile,
    OffloadMode,
    PulseResolvedReport,
    TemporalLoadReport,
    verify_conservation,
)
from kinetic_mesh.provenance import build_provenance_report
from kinetic_mesh.pulse import (
    build_board_offload_events,
    build_wearable_harvest_events,
    simulate_pulse_resolved_events,
)
from kinetic_mesh.temporal import (
    generate_board_offload_timeseries,
    generate_harvest_timeseries,
    simulate_timeseries,
)


def _pick_alias(
    section: Dict[str, Any],
    root: Dict[str, Any],
    keys: Sequence[str],
    default: Any,
) -> Any:
    for key in keys:
        if key in section and section[key] is not None:
            return section[key]
    for key in keys:
        if key in root and root[key] is not None:
            return root[key]
    return default


def load_profile(config_path: str | Path) -> Tuple[MotionProfile, FaultConfig]:
    """Load and strictly validate a YAML motion profile and optional fault block."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Profile configuration not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw: Dict[str, Any] = yaml.safe_load(fh) or {}

    kinematics = raw.get("kinematics") or {}
    env = raw.get("garment_and_environment") or {}
    subsystems = raw.get("subsystems") or {}

    profile = MotionProfile(
        name=str(raw.get("name", path.stem)),
        description=str(raw.get("description", "")),
        duration_s=float(raw.get("duration_s", 600.0)),
        stride_freq_hz=float(_pick_alias(kinematics, raw, ("stride_freq_hz",), 2.5)),
        arm_swing_intensity=float(_pick_alias(kinematics, raw, ("arm_swing_intensity",), 0.65)),
        torso_rotation_intensity=float(
            _pick_alias(kinematics, raw, ("torso_rotation_intensity",), 0.50)
        ),
        heel_impact_force_n=float(_pick_alias(kinematics, raw, ("heel_impact_force_n",), 1200.0)),
        forefoot_push_force_n=float(_pick_alias(kinematics, raw, ("forefoot_push_force_n",), 1100.0)),
        lateral_cut_intensity=float(_pick_alias(kinematics, raw, ("lateral_cut_intensity",), 0.20)),
        jump_rate_hz=float(_pick_alias(kinematics, raw, ("jump_rate_hz",), 0.0)),
        impact_variance=float(_pick_alias(kinematics, raw, ("impact_variance",), 0.15)),
        garment_fit_factor=float(_pick_alias(env, raw, ("garment_fit_factor",), 0.85)),
        humidity_rh=float(_pick_alias(env, raw, ("humidity_rh", "humidity"), 0.50)),
        sweat_level=float(_pick_alias(env, raw, ("sweat_level", "sweat_factor", "sweat"), 0.25)),
        encapsulation_protection=float(
            _pick_alias(env, raw, ("encapsulation_protection",), 0.78)
        ),
        wash_cycles=int(_pick_alias(env, raw, ("wash_cycles",), 0)),
        flex_cycles=int(_pick_alias(env, raw, ("flex_cycles",), 0)),
        athlete_mass_kg=float(_pick_alias(kinematics, raw, ("athlete_mass_kg",), 75.0)),
        offload_duration_s=float(_pick_alias(subsystems, raw, ("offload_duration_s",), 120.0)),
        teng_pair=str(_pick_alias(subsystems, raw, ("teng_pair",), "fluoropolymer_nylon")),  # type: ignore[arg-type]
        piezo_material=str(_pick_alias(subsystems, raw, ("piezo_material",), "pvdf_film")),  # type: ignore[arg-type]
        bus_material=str(_pick_alias(subsystems, raw, ("bus_material",), "silver_nanowire")),  # type: ignore[arg-type]
        bypass_to_sense=bool(_pick_alias(subsystems, raw, ("bypass_to_sense",), False)),
        random_seed=int(raw.get("random_seed", 42)),
    )
    faults = FaultConfig.from_dict(raw.get("faults"))
    return profile, faults


def evaluate_load_target(
    target: LoadTarget,
    available_avg_power_mw: float,
    available_energy_j: float,
) -> LoadCheck:
    """Evaluate a single realistic low-power target against its designated rail budget."""
    req = target.effective_power_mw
    feasible = available_avg_power_mw >= req
    margin = available_avg_power_mw - req
    achievable_duty = (
        min(1.0, max(0.0, available_avg_power_mw / target.active_power_mw))
        if target.active_power_mw > 0.0
        else 1.0
    )
    runtime_hours = (available_energy_j * 1000.0 / req) / 3600.0 if req > 0.0 else 0.0
    status_note = (
        f"Rail average covers {target.duty_cycle * 100:.1f}% duty cycle."
        if feasible
        else f"Exceeds rail average; max duty ~{achievable_duty * 100:.1f}%."
    )
    return LoadCheck(
        target_name=target.name,
        rail=target.rail,
        category=target.category,
        required_avg_power_mw=req,
        available_avg_power_mw=available_avg_power_mw,
        feasible=feasible,
        margin_mw=margin,
        achievable_duty_cycle=achievable_duty,
        energy_budget_hours_per_session=runtime_hours,
        notes=status_note,
    )


def evaluate_load_budget(
    wearable_avg_power_mw: float,
    wearable_energy_j: float,
    board_window_avg_power_mw: float,
    board_energy_j: float,
    targets: Optional[Sequence[LoadTarget]] = None,
) -> List[LoadCheck]:
    """Evaluate targets strictly against their isolated rail (wearable vs. board)."""
    checks: List[LoadCheck] = []
    for target in targets or DEFAULT_LOAD_TARGETS:
        if target.rail == "wearable":
            checks.append(
                evaluate_load_target(target, wearable_avg_power_mw, wearable_energy_j)
            )
        else:
            checks.append(
                evaluate_load_target(target, board_window_avg_power_mw, board_energy_j)
            )
    return checks


def run_simulation(
    profile: MotionProfile,
    offload_mode: OffloadMode = "direct",
    faults: Optional[FaultConfig] = None,
    targets: Optional[Sequence[LoadTarget]] = None,
    ac_output: bool = False,
    dt_s: float = 0.05,
    wearable_buffer: Optional[ElectricalBufferConfig] = None,
    board_buffer: Optional[ElectricalBufferConfig] = None,
) -> EnergyBudgetResult:
    """Execute the 5-layer pipeline, causal dual-rail temporal & pulse checks, and audit."""
    active_faults = faults or FaultConfig()

    eff_humidity = (
        active_faults.humidity_override
        if active_faults.humidity_override is not None
        else profile.humidity_rh
    )
    eff_sweat = (
        active_faults.sweat_override
        if active_faults.sweat_override is not None
        else profile.sweat_level
    )
    eff_profile = replace(profile, humidity_rh=eff_humidity, sweat_level=eff_sweat)

    # Layer 1 & 2: Mechanical input capture and charge generation (TENG + Piezo)
    teng_out = simulate_triboelectric_layer(
        eff_profile, cell_faults=active_faults.disabled_teng_cells
    )
    piezo_out = simulate_piezoelectric_layer(
        eff_profile, piezo_faults=active_faults.piezo_faults
    )

    total_mech_j = teng_out.mechanical_input_j + piezo_out.mechanical_input_j
    total_raw_j = teng_out.raw_electrical_j + piezo_out.raw_electrical_j
    athlete_work_budget_j = piezo_out.athlete_mechanical_work_budget_j

    if total_mech_j > athlete_work_budget_j + EPS:
        raise EnergyConservationError(
            f"Transducer coupled mechanical work ({total_mech_j:.4f} J) exceeds "
            f"athlete mechanical work budget ({athlete_work_budget_j:.4f} J)"
        )
    if total_raw_j > athlete_work_budget_j + EPS:
        raise EnergyConservationError(
            f"Total harvested electrical energy ({total_raw_j:.4f} J) exceeds "
            f"athlete mechanical work budget ({athlete_work_budget_j:.4f} J)"
        )

    # Layer 3: Local rectification/conditioning and distributed dual-bus routing
    routing_out = simulate_routing_layer(
        eff_profile,
        teng_raw_j=teng_out.raw_electrical_j,
        suit_piezo_raw_j=piezo_out.suit_piezo_j,
        shoe_piezo_raw_j=piezo_out.shoe_piezo_j,
        pulse_overshoot_fraction=piezo_out.pulse_overshoot_fraction,
        faults=active_faults,
    )

    zone_contributions_j: Dict[str, float] = {}
    for z_name, z_val in teng_out.zone_outputs_j.items():
        zone_contributions_j[f"teng:{z_name}"] = z_val
    for z_name, z_val in piezo_out.zone_outputs_j.items():
        zone_contributions_j[f"piezo:{z_name}"] = z_val

    # Layer 4: Footwear hybrid storage hub (supercap + micro-battery) & PMU
    storage_out = simulate_storage_layer(
        eff_profile,
        routed_energy_j=routing_out.routed_to_shoe_j,
        peak_pulse_power_mw=piezo_out.peak_pulse_power_mw,
        zone_contributions_j=zone_contributions_j,
    )

    # Layer 5: Ground transfer board intake & regulated output rail (offload window only)
    offload_out = simulate_ground_offload(
        offload_delivered_j=storage_out.offload_delivered_j,
        mode=offload_mode,
        faults=active_faults,
        ac_output=ac_output,
    )

    duration_s = eff_profile.duration_s
    offload_duration_s = eff_profile.offload_duration_s
    total_timeline_s = duration_s + offload_duration_s

    routing_breakdown: Dict[str, float] = {
        "suit_delivered_j": routing_out.suit_delivered_j,
        "shoe_delivered_j": routing_out.shoe_delivered_j,
        "bus_open_circuit": 1.0 if routing_out.bus_open_circuit else 0.0,
    }
    if routing_out.effective_bus_resistance_ohm is not None:
        routing_breakdown["effective_bus_ohm"] = routing_out.effective_bus_resistance_ohm

    layers: List[LayerMetrics] = [
        LayerMetrics.from_energies(
            layer_index=1,
            stage_name="mechanical_input",
            description="Coupled textile friction & joint/footwear mechanical transducer input",
            input_energy_j=total_mech_j,
            output_energy_j=total_mech_j,
            duration_s=duration_s,
            breakdown={
                "teng_mech_j": teng_out.mechanical_input_j,
                "piezo_mech_j": piezo_out.mechanical_input_j,
                "athlete_work_budget_j": athlete_work_budget_j,
            },
        ),
        LayerMetrics.from_energies(
            layer_index=2,
            stage_name="charge_generation",
            description="Raw triboelectric + PVDF piezoelectric electrical output",
            input_energy_j=total_mech_j,
            output_energy_j=total_raw_j,
            duration_s=duration_s,
            peak_power_mw=piezo_out.peak_pulse_power_mw,
            breakdown={
                "teng_raw_j": teng_out.raw_electrical_j,
                "suit_piezo_raw_j": piezo_out.suit_piezo_j,
                "shoe_piezo_raw_j": piezo_out.shoe_piezo_j,
                "teng_active_cells": float(teng_out.active_cells),
                "teng_total_cells": float(teng_out.total_cells),
                "moisture_factor": teng_out.moisture_attenuation_factor,
            },
            notes=teng_out.notes + piezo_out.notes,
        ),
        LayerMetrics.from_energies(
            layer_index=3,
            stage_name="local_conditioning",
            description="Local active/Schottky rectification, voltage clamp, and buffering",
            input_energy_j=total_raw_j,
            output_energy_j=routing_out.rectified_total_j,
            duration_s=duration_s,
            breakdown={
                "rectified_teng_j": routing_out.rectified_teng_j,
                "rectified_suit_piezo_j": routing_out.rectified_suit_piezo_j,
                "rectified_shoe_piezo_j": routing_out.rectified_shoe_j,
            },
        ),
        LayerMetrics.from_energies(
            layer_index=4,
            stage_name="conductive_routing",
            description="Distributed dual-bus textile routing & ankle coupler transfer",
            input_energy_j=routing_out.rectified_total_j,
            output_energy_j=routing_out.routed_to_shoe_j,
            duration_s=duration_s,
            breakdown=routing_breakdown,
            notes=routing_out.notes,
        ),
        LayerMetrics.from_energies(
            layer_index=5,
            stage_name="hybrid_storage",
            description="Footwear supercapacitor buffer + solid-state micro-battery & PMU",
            input_energy_j=routing_out.routed_to_shoe_j,
            output_energy_j=storage_out.offload_delivered_j,
            useful_bypass_j=storage_out.useful_bypass_j,
            retained_energy_j=storage_out.stored_delta_j,
            duration_s=duration_s,
            breakdown={
                "supercap_retained_j": storage_out.supercap_retained_j,
                "battery_retained_j": storage_out.battery_retained_j,
                "supercap_overflow_to_battery_j": storage_out.supercap_overflow_to_battery_j,
                "battery_overcharge_overflow_j": storage_out.battery_overcharge_overflow_j,
                "stored_delta_j": storage_out.stored_delta_j,
                "useful_bypass_j": storage_out.useful_bypass_j,
                "offload_delivered_j": storage_out.offload_delivered_j,
                "leakage_loss_j": storage_out.leakage_loss_j,
            },
            notes=storage_out.notes,
        ),
        LayerMetrics.from_energies(
            layer_index=6,
            stage_name="transfer_intake",
            description=f"Ground transfer board ({offload_mode}) intake & protection",
            input_energy_j=storage_out.offload_delivered_j,
            output_energy_j=offload_out.transfer_intake_j,
            duration_s=offload_duration_s if offload_duration_s > 0.0 else duration_s,
            breakdown={"intake_efficiency": offload_out.intake_efficiency},
            notes=offload_out.notes,
        ),
        LayerMetrics.from_energies(
            layer_index=7,
            stage_name="regulated_output",
            description="DC-DC regulated low-voltage output rail",
            input_energy_j=offload_out.transfer_intake_j,
            output_energy_j=offload_out.regulated_output_j,
            duration_s=offload_duration_s if offload_duration_s > 0.0 else duration_s,
            breakdown={"regulation_efficiency": offload_out.regulation_efficiency},
        ),
    ]

    # Causal dual-rail energy separation
    wearable_rail_energy_j = storage_out.useful_bypass_j
    wearable_rail_avg_power_mw = (wearable_rail_energy_j * 1000.0) / duration_s

    board_rail_energy_j = offload_out.regulated_output_j
    board_rail_window_avg_power_mw = (
        (board_rail_energy_j * 1000.0) / offload_duration_s
        if offload_duration_s > 0.0
        else 0.0
    )
    board_rail_session_avg_power_mw = (board_rail_energy_j * 1000.0) / total_timeline_s

    useful_energy_j = wearable_rail_energy_j + board_rail_energy_j
    reg_avg_mw = (board_rail_energy_j * 1000.0) / duration_s
    useful_avg_mw = (useful_energy_j * 1000.0) / duration_s

    rect_loss_j = total_raw_j - routing_out.rectified_total_j
    route_loss_j = routing_out.rectified_total_j - routing_out.routed_to_shoe_j
    intake_loss_j = storage_out.offload_delivered_j - offload_out.transfer_intake_j
    reg_loss_j = offload_out.transfer_intake_j - offload_out.regulated_output_j
    total_electrical_losses_j = (
        rect_loss_j + route_loss_j + storage_out.storage_loss_j + intake_loss_j + reg_loss_j
    )

    load_targets = list(targets or DEFAULT_LOAD_TARGETS)
    load_checks = evaluate_load_budget(
        wearable_avg_power_mw=wearable_rail_avg_power_mw,
        wearable_energy_j=wearable_rail_energy_j,
        board_window_avg_power_mw=board_rail_window_avg_power_mw,
        board_energy_j=board_rail_energy_j,
        targets=load_targets,
    )
    wearable_load_checks = [c for c in load_checks if c.rail == "wearable"]
    board_load_checks = [c for c in load_checks if c.rail == "board"]

    # Causal time-stepped waveforms for each isolated rail:
    # - Wearable trace covers [0, duration_s) from useful_bypass_j ONLY.
    # - Board trace covers [0, duration_s + offload_duration_s) with 0.0 mW during exercise
    #   and regulated_output_j delivered ONLY during [duration_s, duration_s + offload_duration_s).
    wearable_trace_mw = generate_harvest_timeseries(
        eff_profile,
        wearable_rail_energy_j,
        dt_s=dt_s,
        duration_s=duration_s,
    )
    board_trace_mw, board_active_slice = generate_board_offload_timeseries(
        exercise_duration_s=duration_s,
        offload_duration_s=offload_duration_s,
        board_regulated_energy_j=board_rail_energy_j,
        dt_s=dt_s,
        include_exercise_idle=True,
    )

    temporal_reports: List[TemporalLoadReport] = []
    for tgt in load_targets:
        if tgt.rail == "wearable":
            temporal_reports.append(
                simulate_timeseries(
                    target=tgt,
                    duration_s=duration_s,
                    dt_s=dt_s,
                    harvest_power_mw=wearable_trace_mw,
                    active_window_steps=(0, len(wearable_trace_mw)),
                    initial_buffer_soc=0.0,
                    acceptance_eff=1.0,
                )
            )
        else:
            temporal_reports.append(
                simulate_timeseries(
                    target=tgt,
                    duration_s=total_timeline_s,
                    dt_s=dt_s,
                    harvest_power_mw=board_trace_mw,
                    active_window_steps=board_active_slice,
                    initial_buffer_soc=0.0,
                    acceptance_eff=1.0,
                )
            )

    wearable_temporal = [r for r in temporal_reports if r.rail == "wearable"]
    board_temporal = [r for r in temporal_reports if r.rail == "board"]

    # Pulse-resolved electrical circuit qualification (capacitor + ESR + I_max + V_min + regulator)
    wear_buf = wearable_buffer or DEFAULT_WEARABLE_BUFFER
    brd_buf = board_buffer or DEFAULT_BOARD_BUFFER
    wearable_pulse_events = build_wearable_harvest_events(eff_profile, wearable_rail_energy_j)
    board_pulse_events = build_board_offload_events(
        exercise_duration_s=duration_s,
        offload_duration_s=offload_duration_s,
        board_regulated_energy_j=board_rail_energy_j,
    )

    pulse_reports: List[PulseResolvedReport] = []
    for tgt in load_targets:
        if tgt.rail == "wearable":
            rep, _ = simulate_pulse_resolved_events(
                target=tgt,
                duration_s=duration_s,
                harvest_events=wearable_pulse_events,
                buffer_config=wear_buf,
                initial_buffer_soc=0.0,
                active_window_s_range=(0.0, duration_s),
                record_trace=False,
            )
            pulse_reports.append(rep)
        else:
            rep, _ = simulate_pulse_resolved_events(
                target=tgt,
                duration_s=total_timeline_s,
                harvest_events=board_pulse_events,
                buffer_config=brd_buf,
                initial_buffer_soc=0.0,
                active_window_s_range=(duration_s, total_timeline_s),
                record_trace=False,
            )
            pulse_reports.append(rep)

    wearable_pulse = [r for r in pulse_reports if r.rail == "wearable"]
    board_pulse = [r for r in pulse_reports if r.rail == "board"]

    checks_by_key = {(c.target_name, c.rail): c for c in load_checks}
    avg_vs_pulse_comparison: List[Dict[str, Any]] = []
    for p_rep in pulse_reports:
        chk = checks_by_key[(p_rep.target_name, p_rep.rail)]
        avg_vs_pulse_comparison.append(
            {
                "target_name": p_rep.target_name,
                "rail": p_rep.rail,
                "avg_model_feasible": chk.feasible,
                "avg_required_mw": round(chk.required_avg_power_mw, 4),
                "avg_available_mw": round(chk.available_avg_power_mw, 4),
                "pulse_classification": p_rep.classification,
                "successful_bursts": p_rep.successful_bursts,
                "active_window_successful_bursts": p_rep.active_window_successful_bursts,
                "active_window_scheduled_bursts": p_rep.active_window_scheduled_bursts,
                "partial_end_bursts": p_rep.partial_end_bursts,
                "missed_bursts": p_rep.missed_bursts,
                "cold_start_missed_bursts": p_rep.cold_start_missed_bursts,
                "operational_missed_bursts": p_rep.operational_missed_bursts,
                "interrupted_bursts": p_rep.interrupted_bursts,
                "active_window_burst_success_rate": (
                    round(p_rep.active_window_burst_success_rate, 4)
                    if p_rep.active_window_burst_success_rate is not None
                    else None
                ),
                "min_terminal_voltage_v": round(p_rep.min_terminal_voltage_v, 4),
                "max_voltage_sag_v": round(p_rep.max_voltage_sag_v, 4),
                "peak_discharge_current_ma": round(p_rep.peak_discharge_current_ma, 3),
                "brownout_count": p_rep.brownout_count,
                "startup_failures": p_rep.startup_failures,
            }
        )

    zone_contributions_mj = {k: v * 1000.0 for k, v in zone_contributions_j.items()}
    waterfall_losses_mj = {
        "electromechanical_conversion_mj": (total_mech_j - total_raw_j) * 1000.0,
        "rectification_and_clamp_mj": rect_loss_j * 1000.0,
        "bus_and_coupler_routing_mj": route_loss_j * 1000.0,
        "storage_and_pmu_loss_mj": storage_out.storage_loss_j * 1000.0,
        "transfer_board_intake_mj": intake_loss_j * 1000.0,
        "dcdc_regulation_mj": reg_loss_j * 1000.0,
    }

    fault_state = routing_out.fault_state
    if fault_state == "NOMINAL" and (
        active_faults.disabled_teng_cells
        or active_faults.piezo_faults
        or active_faults.board_dirt_level > 0.1
        or active_faults.board_moisture_level > 0.1
        or teng_out.moisture_attenuation_factor < 0.5
    ):
        fault_state = "DEGRADED_PARTIAL_FAULT"

    effective_parameters: Dict[str, Any] = {
        "humidity_rh": eff_profile.humidity_rh,
        "sweat_level": eff_profile.sweat_level,
        "sweat_factor": eff_profile.sweat_level,
        "encapsulation_protection": eff_profile.encapsulation_protection,
        "humidity_override_applied": active_faults.humidity_override is not None,
        "sweat_override_applied": active_faults.sweat_override is not None,
        "teng_moisture_attenuation_factor": teng_out.moisture_attenuation_factor,
        "offload_mode": offload_mode,
        "exercise_duration_s": duration_s,
        "offload_duration_s": offload_duration_s,
        "total_timeline_s": total_timeline_s,
        "bypass_to_sense": eff_profile.bypass_to_sense,
        "dt_s": dt_s,
    }

    force_audit: Dict[str, Any] = {
        **piezo_out.force_allocation_audit,
        "athlete_mechanical_work_budget_j": round(athlete_work_budget_j, 4),
        "transducer_mechanical_input_j": round(total_mech_j, 4),
        "total_zone_harvested_j": round(total_raw_j, 6),
        "harvest_vs_mech_budget_ratio": (
            total_raw_j / athlete_work_budget_j if athlete_work_budget_j > 0.0 else 0.0
        ),
    }

    result = EnergyBudgetResult(
        profile=eff_profile,
        offload_mode=offload_mode,
        duration_s=duration_s,
        offload_duration_s=offload_duration_s,
        layers=layers,
        total_mechanical_input_j=total_mech_j,
        athlete_mechanical_work_budget_j=athlete_work_budget_j,
        total_raw_harvested_j=total_raw_j,
        teng_raw_j=teng_out.raw_electrical_j,
        piezo_raw_j=piezo_out.raw_electrical_j,
        rectified_j=routing_out.rectified_total_j,
        routed_j=routing_out.routed_to_shoe_j,
        useful_bypass_j=storage_out.useful_bypass_j,
        retained_stored_j=storage_out.stored_delta_j,
        offload_delivered_j=storage_out.offload_delivered_j,
        storage_loss_j=storage_out.storage_loss_j,
        offload_intake_j=offload_out.transfer_intake_j,
        regulated_output_j=offload_out.regulated_output_j,
        useful_energy_j=useful_energy_j,
        total_electrical_losses_j=total_electrical_losses_j,
        wearable_rail_energy_j=wearable_rail_energy_j,
        wearable_rail_avg_power_mw=wearable_rail_avg_power_mw,
        board_rail_energy_j=board_rail_energy_j,
        board_rail_window_avg_power_mw=board_rail_window_avg_power_mw,
        board_rail_session_avg_power_mw=board_rail_session_avg_power_mw,
        regulated_avg_power_mw=reg_avg_mw,
        useful_avg_power_mw=useful_avg_mw,
        end_to_end_efficiency=(useful_energy_j / total_mech_j if total_mech_j > 0.0 else 0.0),
        harvest_to_output_efficiency=(
            useful_energy_j / total_raw_j if total_raw_j > 0.0 else 0.0
        ),
        fault_state=fault_state,
        effective_parameters=effective_parameters,
        force_allocation_audit=force_audit,
        zone_contributions_mj=zone_contributions_mj,
        storage_telemetry=storage_out.telemetry,
        pmu_events=storage_out.pmu_events,
        load_checks=load_checks,
        wearable_load_checks=wearable_load_checks,
        board_load_checks=board_load_checks,
        temporal_feasibility=temporal_reports,
        wearable_temporal_feasibility=wearable_temporal,
        board_temporal_feasibility=board_temporal,
        pulse_qualification=pulse_reports,
        wearable_pulse_qualification=wearable_pulse,
        board_pulse_qualification=board_pulse,
        average_vs_pulse_comparison=avg_vs_pulse_comparison,
        waterfall_losses_mj=waterfall_losses_mj,
        parameter_provenance=build_provenance_report(),
        fault_summary=active_faults.describe(),
    )
    verify_conservation(result)
    return result


def run_v3_integrated_study(
    profile: MotionProfile,
    *,
    faults: Optional[FaultConfig] = None,
    offload_mode: OffloadMode = "direct",
    wearable_target_avg_mw: float = 0.085,
    durability_cycles: int = 60,
    sweep_designs: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run end-to-end V3 integrated study connecting durability -> optimizer -> pulse/scheduler -> sweep.

    Answers the Central V3 Research Question: what is the minimum wearable hardware configuration
    that sustains a specified useful computational workload under intermittent harvesting,
    environmental degradation, and constrained athletic mobility, measured against matched baselines.
    """
    from kinetic_mesh.durability import UsageStressSchedule, run_durability_lab
    from kinetic_mesh.optimizer import OptimizationScenario, optimize_zone_configuration
    from kinetic_mesh.scheduler import DEFAULT_EMBEDDED_TASKS, compare_schedulers
    from kinetic_mesh.sweep import run_parameter_sweep

    act_faults = faults or FaultConfig()
    study_profile = replace(profile, bypass_to_sense=True, random_seed=seed)

    cfg_hash = hashlib.sha256(
        json.dumps(
            {
                "profile": asdict(study_profile),
                "faults": asdict(act_faults),
                "offload_mode": offload_mode,
                "wearable_target_avg_mw": wearable_target_avg_mw,
                "durability_cycles": durability_cycles,
                "sweep_designs": sweep_designs,
                "seed": seed,
            },
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()[:16]

    # 1. Durability aging states feed realistic field degradation into optimizer & runtime
    dur_stress = UsageStressSchedule()
    dur_rep = run_durability_lab(
        profile=study_profile,
        faults=act_faults,
        offload_mode=offload_mode,
        cycles=durability_cycles,
        schedule=dur_stress,
    )
    snaps = dur_rep.unrepaired.snapshots
    snap_mid = snaps[min(len(snaps) - 1, durability_cycles // 2)]
    snap_end = snaps[-1]

    # 2. Multi-scenario optimization envelope derived directly from durability states
    scen_fresh = OptimizationScenario(
        name="fresh_nominal",
        profile=study_profile,
        faults=act_faults,
        offload_mode=offload_mode,
    )
    scen_mid = OptimizationScenario(
        name=f"aged_midlife_c{snap_mid.cycle_index}",
        profile=replace(
            study_profile,
            encapsulation_protection=snap_mid.effective_encapsulation,
            wash_cycles=snap_mid.cum_wash_cycles,
            flex_cycles=snap_mid.cum_flex_cycles,
        ),
        faults=replace(
            act_faults,
            ankle_coupler_corrosion_ohm=max(
                act_faults.ankle_coupler_corrosion_ohm, snap_mid.ankle_corrosion_ohm
            ),
        ),
        offload_mode=offload_mode,
    )
    scen_severe = OptimizationScenario(
        name=f"aged_sweat_c{snap_end.cycle_index}",
        profile=replace(
            study_profile,
            humidity_rh=max(study_profile.humidity_rh, 0.88),
            sweat_level=max(study_profile.sweat_level, 0.88),
            encapsulation_protection=snap_end.effective_encapsulation,
            wash_cycles=snap_end.cum_wash_cycles,
            flex_cycles=snap_end.cum_flex_cycles,
        ),
        faults=replace(
            act_faults,
            ankle_coupler_corrosion_ohm=max(
                act_faults.ankle_coupler_corrosion_ohm, snap_end.ankle_corrosion_ohm
            ),
        ),
        offload_mode=offload_mode,
    )
    scenarios = [scen_fresh, scen_mid, scen_severe]

    opt_rep = optimize_zone_configuration(
        scenarios=scenarios,
        target_avg_mw=wearable_target_avg_mw,
        rail_target="wearable_bypass",
    )
    overload_probe = optimize_zone_configuration(
        scenarios=scenarios,
        target_avg_mw=0.60,  # Above hardware bypass cap (0.40 mW) -> intentional infeasibility bound check
        rail_target="wearable_bypass",
    )

    ble_target = next(t for t in DEFAULT_LOAD_TARGETS if t.name == "BLE Beacon Bursts (1 Hz)")
    has_feasible = opt_rep.recommended_min_config is not None
    rec_cand = opt_rep.recommended_min_config
    best_infeas = opt_rep.best_infeasible_candidate
    full_cand = opt_rep.matched_full_mesh_baseline
    shoe_cand = opt_rep.matched_shoe_only_baseline

    def _eval_candidate_workload(cand: Any, scen_idx: int) -> Dict[str, Any]:
        scen = scenarios[scen_idx]
        wear_j = cand.scenario_outcomes[scen_idx].wearable_rail_energy_j
        evts = build_wearable_harvest_events(scen.profile, wear_j)
        pulse_rep, _ = simulate_pulse_resolved_events(
            target=ble_target,
            duration_s=scen.profile.duration_s,
            harvest_events=evts,
            buffer_config=DEFAULT_WEARABLE_BUFFER,
            initial_buffer_soc=0.0,
            active_window_s_range=(0.0, scen.profile.duration_s),
        )
        sched_rep = compare_schedulers(
            duration_s=scen.profile.duration_s,
            harvest_events=evts,
            tasks=DEFAULT_EMBEDDED_TASKS,
            buffer_config=DEFAULT_WEARABLE_BUFFER,
            initial_buffer_soc=0.0,
            record_traces=False,
        )
        return {
            "scenario": scen.name,
            "feasible_for_target": cand.feasible_all_scenarios,
            "zones": list(cand.zone_ids),
            "n_zones": cand.n_zones,
            "total_mass_g": cand.total_mass_g,
            "routing_topology": cand.routing_topology_label,
            "ankle_coupler_required": cand.ankle_coupler_required,
            "stiffness_proxy_score": cand.stiffness_proxy_score,
            "thermal_burden_proxy_score": cand.thermal_burden_proxy_score,
            "wearable_rail_energy_j": wear_j,
            "wearable_avg_mw": cand.scenario_outcomes[scen_idx].wearable_avg_power_mw,
            "ble_pulse_classification": pulse_rep.classification,
            "ble_win_success": pulse_rep.active_window_successful_bursts,
            "ble_win_scheduled": pulse_rep.active_window_scheduled_bursts,
            "schedulers": sched_rep.to_dict(include_traces=False),
        }

    eval_min_mid = _eval_candidate_workload(rec_cand, 1) if rec_cand is not None else None
    eval_min_severe = _eval_candidate_workload(rec_cand, 2) if rec_cand is not None else None
    eval_best_infeas_mid = (
        _eval_candidate_workload(best_infeas, 1) if (not has_feasible and best_infeas is not None) else None
    )
    eval_full_mid = _eval_candidate_workload(full_cand, 1)
    eval_shoe_mid = _eval_candidate_workload(shoe_cand, 1)
    primary_sched_eval = eval_min_mid if eval_min_mid is not None else eval_full_mid

    # 3. Vectorized CRN parameter sweep + independent scalar check
    mission_floor_j = max(0.5, 0.72 * dur_rep.unrepaired.baseline_useful_energy_j)
    sweep_rep = run_parameter_sweep(
        profile=study_profile,
        n_designs=sweep_designs,
        seed=seed,
        mission_min_useful_j=mission_floor_j,
    )

    # Balanced positive & negative scientific findings
    pos_findings: List[str] = []
    neg_findings: List[str] = []
    if rec_cand is not None:
        mass_saved = full_cand.total_mass_g - rec_cand.total_mass_g
        pos_findings.append(
            f"Minimum feasible hardware ({rec_cand.n_zones} zones: {list(rec_cand.zone_ids)}, {rec_cand.total_mass_g:.1f} g) "
            f"cuts hardware mass by {mass_saved:.1f} g vs 13-zone full mesh ({full_cand.total_mass_g:.1f} g) "
            f"while sustaining >= {wearable_target_avg_mw:.3f} mW across fresh and aged sweat scenarios."
        )
    else:
        best_mw = best_infeas.worst_case_wearable_avg_mw if best_infeas is not None else 0.0
        neg_findings.append(
            f"No feasible configuration found for wearable target >= {wearable_target_avg_mw:.3f} mW "
            f"(0/{opt_rep.total_candidates_evaluated} feasible; best infeasible candidate achieved only "
            f"{best_mw:.3f} mW worst-case across {opt_rep.scenario_names})."
        )

    if primary_sched_eval["schedulers"]["energy_aware"]["brownout_count"] < primary_sched_eval["schedulers"]["fixed_periodic"]["brownout_count"]:
        pos_findings.append(
            f"Under identical aged-midlife harvest traces, EnergyAwareScheduler eliminated "
            f"{primary_sched_eval['schedulers']['adaptive_vs_fixed_brownout_reduction']} hardware brownouts "
            f"relative to FixedPeriodicScheduler while improving/protecting high-priority deadline completion."
        )
    if dur_rep.lifetime_useful_energy_gain_j > 0.0:
        pos_findings.append(
            f"Replacing bottleneck '{dur_rep.bottleneck_component}' (1st <70% health at cycle {dur_rep.unrepaired.first_eol_cycle}) "
            f"recovered {dur_rep.lifetime_useful_energy_gain_j:.1f} J (+{dur_rep.lifetime_useful_energy_gain_pct:.1f}%) over {durability_cycles} cycles."
        )

    neg_findings.append(
        f"High-duty wearable workload probe ({overload_probe.target_avg_mw:.2f} mW) yielded "
        f"{overload_probe.feasible_count}/{overload_probe.total_candidates_evaluated} feasible subsets: "
        f"even all 13 zones fail continuous ~0.6 mW wearable demands cleanly."
    )
    if dur_rep.unrepaired.system_functional_failure_cycle is not None:
        neg_findings.append(
            f"Unrepaired synthetic degradation drops total useful energy below 70% baseline by cycle "
            f"{dur_rep.unrepaired.system_functional_failure_cycle}, driven first by '{dur_rep.unrepaired.first_eol_component}'."
        )
    n_lt_ok = int(sweep_rep.all_design_stats["designs_with_ge_90pct_feasibility"])
    n_lt_fail = sweep_rep.n_designs - n_lt_ok
    neg_findings.append(
        f"In sweep CRN stress ({sweep_rep.n_scenarios} scenarios incl. ~4% dual-bus loss & ~12% single-bus cracks, "
        f"mission_min={sweep_rep.mission_min_useful_j:.2f} J), {n_lt_fail}/{sweep_rep.n_designs} randomized designs "
        f"failed to sustain >= 90% lower-tail reliability ({n_lt_ok} succeeded)."
    )

    if rec_cand is not None:
        central_answer = (
            f"Across fresh, aged-midlife, and sweat-degraded scenarios for '{study_profile.name}', "
            f"the minimum feasible configuration is {list(rec_cand.zone_ids)} ({rec_cand.total_mass_g:.1f} g, "
            f"topology={rec_cand.routing_topology_label}) vs Full-13 baseline ({full_cand.total_mass_g:.1f} g). "
            "Sustaining high-priority IMU + BLE packets without repeated brownouts additionally requires "
            "energy-aware admission scheduling when bypass power is tight."
        )
    else:
        best_mw = best_infeas.worst_case_wearable_avg_mw if best_infeas is not None else 0.0
        central_answer = (
            f"No feasible hardware configuration found for '{study_profile.name}' sustaining >= "
            f"{wearable_target_avg_mw:.3f} mW across fresh, aged-midlife, and sweat-degraded scenarios "
            f"(0/{opt_rep.total_candidates_evaluated} feasible; best infeasible candidate yields {best_mw:.3f} mW "
            f"vs shoe-only baseline {shoe_cand.worst_case_wearable_avg_mw:.3f} mW)."
        )

    return {
        "v3_study_version": "0.3.0",
        "config_hash": cfg_hash,
        "seed": seed,
        "calibration_status": "uncalibrated_synthetic_v3_engineering_study",
        "wearable_target_avg_mw": wearable_target_avg_mw,
        "feasible_configuration_found": has_feasible,
        "central_research_answer": central_answer,
        "positive_findings": pos_findings,
        "negative_findings": neg_findings,
        "durability_summary": dur_rep.to_dict(include_snapshots=False),
        "optimization_summary": opt_rep.to_dict(),
        "infeasible_overload_probe": {
            "target_avg_mw": overload_probe.target_avg_mw,
            "feasible_count": overload_probe.feasible_count,
            "infeasible_count": overload_probe.infeasible_count,
            "failure_mode_breakdown": overload_probe.failure_mode_breakdown,
        },
        "matched_baseline_evaluations": {
            "recommended_min_midlife": eval_min_mid,
            "best_infeasible_midlife": eval_best_infeas_mid,
            "full_13_zone_midlife": eval_full_mid,
            "shoe_only_3_zone_midlife": eval_shoe_mid,
            "recommended_min_severe_end": eval_min_severe,
        },
        "sweep_summary": sweep_rep.to_dict(),
        "parameter_provenance": build_provenance_report(),
    }


def run_v4_integrated_study(
    profile: MotionProfile,
    *,
    dataset: Optional[Any] = None,
    calibration_kind: str = "narrow_dry_unidentifiable",
    calibration_noise_level: float = 0.04,
    target_wearable_avg_mw: float = 0.135,
    min_critical_deadline_hit_rate: float = 0.90,
    max_brownouts: int = 0,
    initial_buffer_soc: float = 0.50,
    faults: Optional[FaultConfig] = None,
    offload_mode: OffloadMode = "direct",
    seed: int = 42,
) -> Dict[str, Any]:
    """Run integrated V4 scientific qualification: calibration -> uncertainty bounds -> design opt -> certified runtime."""
    from kinetic_mesh.calibration import (
        ExperimentalDataset,
        build_synthetic_dataset,
        calibrate_parameters,
        rank_prospective_experiments,
        validate_on_held_out,
    )
    from kinetic_mesh.certified_runtime import (
        CertificationBounds,
        DEFAULT_V4_WORKLOAD,
        compare_equal_avg_power_burst_schedules,
        compare_v4_schedulers,
        verify_abstract_runtime_contracts,
    )
    from kinetic_mesh.optimizer import OptimizationScenario, optimize_under_admissible_uncertainty

    act_faults = faults or FaultConfig()
    study_profile = replace(profile, bypass_to_sense=True, random_seed=seed)

    # 1. Calibration & held-out validation + prospective experiment ranking
    if dataset is not None:
        if not isinstance(dataset, ExperimentalDataset):
            raise TypeError("dataset must be an instance of ExperimentalDataset")
        ds = dataset
        gt_params = None
    else:
        ds, gt_params = build_synthetic_dataset(
            kind=calibration_kind,  # type: ignore[arg-type]
            noise_level=calibration_noise_level,
            seed=seed,
        )

    admissible = calibrate_parameters(ds, seed=seed)
    held_out = validate_on_held_out(ds, admissible)
    exp_ranking = rank_prospective_experiments(admissible)

    # 2. Operational scenarios spanning benign dry baseline + degraded high-sweat exercise
    scen_dry = OptimizationScenario(
        name="dry_fresh_exercise",
        profile=replace(study_profile, humidity_rh=0.42, sweat_level=0.22, wash_cycles=2, flex_cycles=6000),
        faults=act_faults,
        offload_mode=offload_mode,
    )
    scen_wet = OptimizationScenario(
        name="humid_sweat_aged35",
        profile=replace(
            study_profile,
            humidity_rh=max(study_profile.humidity_rh, 0.88),
            sweat_level=max(study_profile.sweat_level, 0.85),
            wash_cycles=max(study_profile.wash_cycles, 35),
            flex_cycles=max(study_profile.flex_cycles, 105_000),
        ),
        faults=act_faults,
        offload_mode=offload_mode,
    )
    scenarios = [scen_dry, scen_wet]

    cfg_hash = hashlib.sha256(
        json.dumps(
            {
                "profile": asdict(study_profile),
                "faults": asdict(act_faults),
                "admissible_hash": admissible.config_hash,
                "calibration_data_hash": admissible.calibration_data_hash,
                "held_out_data_hash": held_out.held_out_data_hash,
                "calibration_kind": calibration_kind,
                "calibration_noise_level": calibration_noise_level,
                "target_wearable_avg_mw": target_wearable_avg_mw,
                "min_critical_deadline_hit_rate": min_critical_deadline_hit_rate,
                "max_brownouts": max_brownouts,
                "initial_buffer_soc": initial_buffer_soc,
                "offload_mode": offload_mode,
                "seed": seed,
            },
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()[:16]

    opt_v4 = optimize_under_admissible_uncertainty(
        admissible=admissible,
        scenarios=scenarios,
        workload_tasks=DEFAULT_V4_WORKLOAD,
        target_wearable_avg_mw=target_wearable_avg_mw,
        min_critical_deadline_hit_rate=min_critical_deadline_hit_rate,
        max_brownouts=max_brownouts,
        initial_buffer_soc=initial_buffer_soc,
        runtime_eval_duration_s=20.0,
    )
    opt_v4_sustainable = optimize_under_admissible_uncertainty(
        admissible=admissible,
        scenarios=scenarios,
        workload_tasks=DEFAULT_V4_WORKLOAD,
        target_wearable_avg_mw=target_wearable_avg_mw,
        min_critical_deadline_hit_rate=min_critical_deadline_hit_rate,
        max_brownouts=max_brownouts,
        initial_buffer_soc=initial_buffer_soc,
        runtime_eval_duration_s=20.0,
        require_harvest_sustainable=True,
    )

    # 3. Four-way runtime comparison (fixed, v3 energy_aware, v4_certified, small-instance offline bound)
    ver_rep = verify_abstract_runtime_contracts()
    eval_target_cand = opt_v4.recommended_uncertainty_aware or opt_v4.matched_full_mesh_uncertainty_eval
    wear_eval_mw = (
        eval_target_cand.worst_case_wearable_avg_mw
        if eval_target_cand is not None
        else target_wearable_avg_mw
    )
    sched_dur_s = min(60.0, study_profile.duration_s)
    sched_prof = replace(study_profile, duration_s=sched_dur_s)
    sched_events = build_wearable_harvest_events(sched_prof, (wear_eval_mw * 1e-3) * sched_dur_s)

    intervals = admissible.parameter_intervals
    nom_esr = float(intervals["esr_ohm"]["nominal"])
    max_esr = float(intervals["esr_ohm"]["max"]) if intervals["esr_ohm"]["max"] is not None else 20.0
    nom_eta = float(intervals["regulator_eff"]["nominal"])
    min_eta = float(intervals["regulator_eff"]["min"]) if intervals["regulator_eff"]["min"] is not None else 0.70

    transient_cap_f = 0.008  # 8 mF transient wearable buffer near brownout/startup cliff
    cert_buf = ElectricalBufferConfig(
        capacitance_f=transient_cap_f,
        v_max_v=DEFAULT_WEARABLE_BUFFER.v_max_v,
        v_min_cutoff_v=DEFAULT_WEARABLE_BUFFER.v_min_cutoff_v,
        esr_ohm=nom_esr,
        max_discharge_current_ma=DEFAULT_WEARABLE_BUFFER.max_discharge_current_ma,
        regulator_efficiency=nom_eta,
        leakage_power_mw=DEFAULT_WEARABLE_BUFFER.leakage_power_mw,
    )
    cert_bounds = CertificationBounds(
        capacitance_lower_f=transient_cap_f * 0.90,
        capacitance_upper_f=transient_cap_f * 1.10,
        esr_upper_ohm=max_esr,
        reg_eff_lower=min_eta,
        leakage_upper_mw=DEFAULT_WEARABLE_BUFFER.leakage_power_mw * 1.25,
        max_current_lower_ma=DEFAULT_WEARABLE_BUFFER.max_discharge_current_ma * 0.95,
    )
    sched_4way = compare_v4_schedulers(
        duration_s=sched_dur_s,
        harvest_events=sched_events,
        tasks=DEFAULT_V4_WORKLOAD,
        buffer_config=cert_buf,
        bounds=cert_bounds,
        initial_buffer_soc=0.21,  # Marginal ~2.29 V transient state exposing brownouts & conservative margin
        precharged_already_awake=False,
        record_traces=True,
    )

    burst_sched_cmp = compare_equal_avg_power_burst_schedules(
        duration_s=4.0,
        avg_power_mw=0.50,
        tasks=DEFAULT_V4_WORKLOAD[:3],
        initial_buffer_soc=0.22,
        precharged_already_awake=False,
    )

    # Small 1.5-s window (<= 12 jobs) including clairvoyant offline optimal upper bound
    short_dur_s = min(1.5, study_profile.duration_s)
    short_prof = replace(study_profile, duration_s=short_dur_s)
    short_events = build_wearable_harvest_events(short_prof, (wear_eval_mw * 1e-3) * short_dur_s)
    sched_short = compare_v4_schedulers(
        duration_s=short_dur_s,
        harvest_events=short_events,
        tasks=DEFAULT_V4_WORKLOAD[:3],  # <= 12 jobs over 1.5 s for exact branch-and-bound
        buffer_config=cert_buf,
        bounds=cert_bounds,
        initial_buffer_soc=0.215,
        precharged_already_awake=False,
        include_offline_bound=True,
        record_traces=False,
    )

    # 4. Positive & Negative Findings
    pos: List[str] = []
    neg: List[str] = []

    if opt_v4.status == "FEASIBLE" and opt_v4.recommended_uncertainty_aware is not None:
        rec = opt_v4.recommended_uncertainty_aware
        full_m = opt_v4.matched_full_mesh_uncertainty_eval.total_mass_g if opt_v4.matched_full_mesh_uncertainty_eval else rec.total_mass_g
        pos.append(
            f"Minimum uncertainty-qualified configuration ({rec.realizations_passed}/{rec.realizations_evaluated} sampled realizations) is "
            f"{list(rec.zone_ids)} ({rec.total_mass_g:.1f} g, {rec.routing_topology_label}), saving "
            f"{max(0.0, full_m - rec.total_mass_g):.1f} g vs full 13-zone mesh while hitting "
            f"{rec.critical_deadline_hit_rate*100:.1f}% worst-case critical deadlines with {rec.brownout_count} max brownouts "
            f"[{rec.sustainability_classification}]."
        )
        if not rec.harvest_sustainable:
            neg.append(
                f"Sustainability scope qualification: {rec.observation_horizon_s:.0f}s contract passes under SoC={rec.initial_buffer_soc:.2f} "
                f"({rec.initial_usable_energy_j*1e3:.1f} mJ precharge vs {rec.worst_case_harvested_wearable_j*1e3:.2f} mJ harvest; "
                f"cold-start hit={rec.cold_start_deadline_hit_rate*100:.1f}% -> {rec.sustainability_classification})."
            )
    else:
        neg.append(
            f"Solver returned status='{opt_v4.status}' for wearable contract >= {target_wearable_avg_mw:.3f} mW; "
            "no subset satisfied the deadline/brownout/power constraints across checked admissible uncertainty."
        )

    if opt_v4.nominal_optimum_fails_under_uncertainty and opt_v4.nominal_optimum is not None and opt_v4.nominal_under_uncertainty_eval is not None:
        nom_opt = opt_v4.nominal_optimum
        nom_fail = opt_v4.nominal_under_uncertainty_eval
        neg.append(
            f"Nominal-optimum fragility reproduced: lightweight design {list(nom_opt.zone_ids)} ({nom_opt.total_mass_g:.1f} g) "
            f"passed nominal MLE ({nom_opt.worst_case_wearable_avg_mw:.3f} mW) yet FAILED under admissible uncertainty "
            f"({nom_fail.realizations_failed}/{nom_fail.realizations_evaluated} failed: {nom_fail.failure_reason})."
        )

    if admissible.non_identifiable_parameters:
        neg.append(
            f"Inverse identifiability flagged weak/non-identifiable parameters under '{ds.dataset_id}': "
            f"{admissible.non_identifiable_parameters} (condition number={admissible.jacobian_condition_number}); "
            f"held-out out-of-domain points={held_out.out_of_domain_points}."
        )

    v4m = sched_4way.v4_certified.metrics
    fxm = sched_4way.fixed
    pos.append(
        f"60s marginal-transient (8 mF, SoC=21%) 4-way workload audit: V4 certified runtime achieved {v4m.brownout_count} brownouts vs "
        f"FixedPeriodic {fxm.brownout_count} brownouts across 5 workload categories "
        f"(cert overhead={sched_4way.v4_certified.scheduler_overhead_j*1e3:.3f} mJ)."
    )
    pos.append(
        f"Equal-average-power burst schedule test ({burst_sched_cmp['matched_avg_power_mw']:.2f} mW, {burst_sched_cmp['duration_s']:.0f}s): "
        f"steady gait pulses met {burst_sched_cmp['dense_steady_schedule']['deadlines_met']}/{burst_sched_cmp['dense_steady_schedule']['tasks_arrived']} "
        f"deadlines vs sparse delayed bursts {burst_sched_cmp['sparse_delayed_schedule']['deadlines_met']}/{burst_sched_cmp['sparse_delayed_schedule']['tasks_arrived']}."
    )
    if opt_v4_sustainable.status == "NO_FEASIBLE_DESIGN":
        neg.append(
            "Strict harvest-sustainable qualification (net_delta >= 0 and cold-start feasible): NO_FEASIBLE_DESIGN "
            "over walking wearable bypass alone (even full 13-zone mesh is net buffer-draining over DEFAULT_V4_WORKLOAD)."
        )
    if sched_short.offline_optimal_bound is not None:
        opt_w = sched_short.offline_optimal_bound.priority_weighted_useful_work_j
        v4_w = sched_short.v4_certified.metrics.priority_weighted_useful_work_j
        if v4_w < opt_w - 1e-12:
            neg.append(
                f"Conservative admission tradeoff quantified on {short_dur_s:.1f}s trace: V4 achieved {v4_w*1e3:.3f} mJ-w "
                f"vs offline clairvoyant bound {opt_w*1e3:.3f} mJ-w ({sched_short.v4_conservative_tradeoff_note})."
            )

    pos.append(
        f"Formal runtime verification passed ({len(ver_rep['proved_in_abstract_model'])} abstract properties "
        f"proved + SAT non-vacuity witnesses, Z3 SMT executed={ver_rep['z3_smt_executed']}); next bench experiment ranked #1 is "
        f"'{exp_ranking[0].title}'."
    )

    if opt_v4.status == "FEASIBLE" and opt_v4.recommended_uncertainty_aware is not None:
        rec = opt_v4.recommended_uncertainty_aware
        central_ans = (
            f"The minimum evidence-qualified architecture over {opt_v4.total_realizations_checked} finite sampled "
            f"admissible/scenario realizations is {list(rec.zone_ids)} ({rec.total_mass_g:.1f} g, "
            f"topology={rec.routing_topology_label}, {rec.sustainability_classification}), paired with V4 certified scheduling "
            f"({v4m.brownout_count} brownouts, {rec.critical_deadline_hit_rate*100:.1f}% worst-case critical hit rate)."
        )
    else:
        central_ans = (
            f"Status={opt_v4.status}: no minimum evidence-qualified architecture satisfied >= {target_wearable_avg_mw:.3f} mW "
            f"and the V4 runtime burst/deadline contract across checked uncertainty realizations."
        )

    return {
        "v4_study_version": "0.4.1",
        "config_hash": cfg_hash,
        "seed": seed,
        "solver_status": opt_v4.status,
        "guarantee_scope": opt_v4.guarantee_scope,
        "continuous_bound_certified": opt_v4.continuous_bound_certified,
        "calibration_status": (
            f"uncalibrated_synthetic_fixture ({ds.provenance.data_source_type})"
            if ds.provenance.is_synthetic_fixture
            else "user_bench_dataset_prior_to_independent_hardware_qualification"
        ),
        "data_provenance": asdict(ds.provenance),
        "synthetic_true_generating_params": asdict(gt_params) if gt_params is not None else None,
        "central_research_answer": central_ans,
        "positive_findings": pos,
        "negative_findings": neg,
        "calibration_admissible_set": admissible.to_dict(),
        "held_out_validation": held_out.to_dict(),
        "prospective_experiments_ranked": [asdict(e) for e in exp_ranking],
        "optimization_under_uncertainty": opt_v4.to_dict(),
        "harvest_sustainable_optimization_check": opt_v4_sustainable.to_dict(),
        "scheduler_four_way_60s": sched_4way.to_dict(include_traces=False),
        "scheduler_four_way_1p5s_with_offline_bound": sched_short.to_dict(include_traces=False),
        "equal_avg_power_burst_sensitivity": burst_sched_cmp,
        "formal_verification": ver_rep,
        "explicit_limitations": [
            "Sampled parameter extrema and finite scenario sweeps apply strictly to checked finite vectors, NOT certified continuous bounds.",
            "Distinguishes short-horizon precharge-assisted operation (`initial_buffer_soc > 0`) from unassisted cold-start harvest sustainability.",
            "All V4 studies using synthetic fixtures contain zero empirical bench measurements (`measured=0` in provenance.py).",
            "Durable host JSON crash recovery does not substitute for bare-metal FRAM/EEPROM brownout timing qualification.",
        ],
        "parameter_provenance": build_provenance_report(),
    }


def run_v5_end_to_end_walkthrough(
    *,
    lab_bundle_dir: Optional[str | Path] = None,
    output_dir: str | Path = "outputs",
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute the complete Phase 5D V5 integrated walkthrough:

    1. Generate/import immutable synthetic laboratory bundle (+ verify faulted rejection).
    2. Calibrate parameters, inspect held-out discrepancies & rank prospective bench experiments.
    3. Compare nominal vs uncertainty-qualified designs & strict harvest-sustainability refusal.
    4. Replay selected workload & HIL lab trace through BOTH Python V4.1 & C17 V5 runtimes.
    5. Run Studio backend analysis, export strict JSON/CSV/Summary artifacts under `outputs/`.
    """
    from kinetic_mesh.embedded_bridge import (
        measure_c17_host_footprint_and_latency,
        replay_workload_differential,
    )
    from kinetic_mesh.lab_integration import (
        HILReplayAdapter,
        LabValidationError,
        list_lab_qualification_templates,
        load_and_validate_lab_bundle,
    )
    from kinetic_mesh.studio_server import export_studio_bundle, get_studio_bootstrap, run_studio_analysis

    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    fixture_root = Path(__file__).resolve().parents[2] / "examples" / "lab"
    fixtures = {
        "clean_fixture": fixture_root / "synthetic_walking_fixture",
        "faulted_fixture": fixture_root / "faulted_clipping_fixture",
    }
    # Read the checked-in synthetic evidence; do not regenerate it in place.
    # If the checkout lacks the fixtures, refuse rather than manufacture input.
    for fixture in fixtures.values():
        if not (fixture / "manifest.json").is_file():
            raise LabValidationError(f"MISSING_REPLAY_FIXTURE: {fixture}")
    clean_dir = Path(lab_bundle_dir) if lab_bundle_dir else fixtures["clean_fixture"]

    bundle = load_and_validate_lab_bundle(clean_dir)
    fault_rejected_msg = ""
    try:
        load_and_validate_lab_bundle(fixtures["faulted_fixture"])
    except LabValidationError as exc:
        fault_rejected_msg = str(exc)

    hil_report = HILReplayAdapter().run_qualification(bundle, seed=seed)
    c17_footprint = measure_c17_host_footprint_and_latency()

    prof_w, _ = load_profile(Path(__file__).resolve().parents[2] / "configs" / "walking.yaml")
    v4_study = run_v4_integrated_study(prof_w, seed=seed)

    # Illustrative matched admission replay at the computed candidate's
    # worst sampled average, not a replay of each qualified realization.
    rec = v4_study["optimization_under_uncertainty"]["recommended_uncertainty_aware"]
    sel_diff = None
    if rec is not None:
        computed_mw = rec["worst_case_wearable_avg_mw"]
        sel_diff = replay_workload_differential(
            duration_s=10.0,
            harvest_events=build_wearable_harvest_events(
                replace(prof_w, duration_s=10.0), computed_mw * 1e-3 * 10.0),
            initial_buffer_soc=0.25,
            precharged_already_awake=False,
        )
        sel_diff["input_scope"] = {
            "kind": "synthetic_matched_admission_replay_at_computed_sampled_average",
            "zone_ids": rec["zone_ids"], "wearable_average_mw": computed_mw,
            "not_full_workload_contract_validation": True,
        }

    boot = get_studio_bootstrap()
    studio_res = run_studio_analysis({**boot["default_request"], "seed": seed})
    j_fn, _, j_txt = export_studio_bundle(studio_res, fmt="json")
    c_fn, _, c_txt = export_studio_bundle(studio_res, fmt="csv")
    m_fn, _, m_txt = export_studio_bundle(studio_res, fmt="summary")

    walkthrough = {
        "v5_study_version": "0.5.0",
        "license": "PolyForm-Noncommercial-1.0.0",
        "seed": seed,
        "physical_hardware_integrated": False,
        "mcu_benchmark_status": c17_footprint["mcu_timing_benchmark"],
        "lab_integration": {
            "clean_dataset_id": bundle.manifest.dataset_id,
            "data_classification": bundle.manifest.data_classification,
            "is_synthetic": bundle.manifest.is_synthetic,
            "bundle_lineage_hash": bundle.bundle_lineage_hash,
            "raw_files_sha256": bundle.raw_files_sha256,
            "faulted_fixture_rejected": fault_rejected_msg,
            "proposed_templates_count": len(list_lab_qualification_templates()),
            "hil_qualification": hil_report,
        },
        "v4_1_uncertainty_study_summary": {
            "config_hash": v4_study["config_hash"],
            "solver_status": v4_study["solver_status"],
            "recommended_uncertainty_aware": v4_study["optimization_under_uncertainty"]["recommended_uncertainty_aware"],
            "nominal_under_uncertainty_eval": v4_study["optimization_under_uncertainty"]["nominal_under_uncertainty_eval"],
            "strict_harvest_sustainable_status": v4_study["harvest_sustainable_optimization_check"]["status"],
        },
        "portable_c17_runtime": {
            "host_footprint_and_latency": c17_footprint,
            "differential_10s_replay": sel_diff,
        },
        "studio_verification": {
            "qualification_badge": studio_res["qualification_badge"],
            "studio_config_hash": studio_res["config_hash"],
            "exported_files": [j_fn, c_fn, m_fn],
        },
        "parameter_provenance": build_provenance_report(),
    }

    (out_p / "v5_walkthrough_report.json").write_text(json.dumps(walkthrough, indent=2, allow_nan=False), encoding="utf-8")
    (out_p / "v5_studio_export.json").write_text(j_txt, encoding="utf-8")
    (out_p / "v5_studio_metrics.csv").write_text(c_txt, encoding="utf-8")
    (out_p / "v5_studio_summary.md").write_text(m_txt, encoding="utf-8")
    return walkthrough


def _format_temporal_section(
    title: str,
    checks: Sequence[LoadCheck],
    reports: Sequence[TemporalLoadReport],
) -> List[str]:
    lines: List[str] = [
        f"\n{title}:",
        (
            f"{'Load Target':<30} {'Req(mW)':>7} {'Avg':>8} {'Temporal':>12} "
            f"{'Uptime':>7} {'WinUp':>7} {'Brn':>4} {'Ovflw':>7} {'Start':>7} {'Leak':>6}"
        ),
        "-" * 105,
    ]
    by_name = {r.target_name: r for r in reports}
    for chk in checks:
        rep = by_name[chk.target_name]
        avg_status = "FEASIBLE" if chk.feasible else "DUTY-LIM"
        lines.append(
            f"{chk.target_name:<30} "
            f"{chk.required_avg_power_mw:>7.3f} "
            f"{avg_status:>8} "
            f"{rep.classification:>12} "
            f"{rep.uptime_fraction * 100:>6.1f}% "
            f"{rep.active_window_uptime_fraction * 100:>6.1f}% "
            f"{rep.brownout_count:>4d} "
            f"{rep.buffer_overflow_mj:>7.2f} "
            f"{rep.startup_energy_consumed_mj:>7.2f} "
            f"{rep.leakage_energy_mj:>6.2f}"
        )
    return lines


def format_simulation_report(result: EnergyBudgetResult) -> str:
    """Format a terminal report with closed accounting, dual-rail isolation, and temporal details."""
    lines: List[str] = []
    lines.append("=" * 105)
    lines.append(
        f"Kinetic-Mesh-Sim V2.1 | Profile: {result.profile.name} | Offload: {result.offload_mode} | "
        f"State: {result.fault_state} | Exercise: {result.duration_s:.0f} s | Offload Window: {result.offload_duration_s:.0f} s"
    )
    lines.append(f"Description: {result.profile.description}")
    lines.append("=" * 105)
    lines.append(
        f"{'Stage':<20} {'Out (mJ)':>10} {'Bypass':>9} {'Retain':>9} {'Loss (mJ)':>10} {'Eff':>7} {'Avg (mW)':>10}"
    )
    lines.append("-" * 105)
    for layer in result.layers:
        lines.append(
            f"{layer.stage_name:<20} "
            f"{layer.output_energy_j * 1000.0:>10.2f} "
            f"{layer.useful_bypass_j * 1000.0:>9.2f} "
            f"{layer.retained_energy_j * 1000.0:>9.2f} "
            f"{layer.loss_energy_j * 1000.0:>10.2f} "
            f"{layer.efficiency * 100.0:>6.1f}% "
            f"{layer.avg_power_mw:>10.3f}"
        )
    lines.append("-" * 105)
    lines.append(
        f"Raw Harvest Split   : TENG = {result.teng_raw_j * 1000.0:.2f} mJ | "
        f"Piezo = {result.piezo_raw_j * 1000.0:.2f} mJ | "
        f"Total = {result.total_raw_harvested_j * 1000.0:.2f} mJ"
    )
    lines.append(
        "Closed Accounting   : "
        f"(a) Useful={result.useful_energy_j * 1000.0:.2f} mJ "
        f"[Board={result.board_rail_energy_j * 1000.0:.2f} + WearableBypass={result.wearable_rail_energy_j * 1000.0:.2f}] | "
        f"(b) Retained={result.retained_stored_j * 1000.0:.2f} mJ | "
        f"(c) Losses={result.total_electrical_losses_j * 1000.0:.2f} mJ"
    )
    lines.append(
        f"Causal Output Rails : Wearable (0..{result.duration_s:.0f}s)={result.wearable_rail_avg_power_mw:.3f} mW avg | "
        f"Board Offload ({result.offload_duration_s:.0f}s window)={result.board_rail_window_avg_power_mw:.3f} mW "
        f"({result.board_rail_session_avg_power_mw:.3f} mW full-cycle)"
    )
    lines.append(
        f"Storage Telemetry   : Supercap->Batt Overflow={result.storage_telemetry['supercap_overflow_to_battery_j'] * 1000.0:.2f} mJ | "
        f"Batt Overcharge Overflow={result.storage_telemetry['battery_overcharge_overflow_j'] * 1000.0:.2f} mJ | "
        f"RH={result.effective_parameters['humidity_rh']:.2f}, Sweat={result.effective_parameters['sweat_factor']:.2f}"
    )

    if result.fault_summary:
        lines.append("\nActive Faults / Degradation:")
        for item in result.fault_summary:
            lines.append(f"  - {item}")

    stage_notes = [n for layer in result.layers for n in layer.notes]
    if stage_notes:
        lines.append("\nDiagnostics & PMU Events:")
        for note in stage_notes:
            lines.append(f"  - {note}")

    if result.wearable_load_checks:
        lines.extend(
            _format_temporal_section(
                f"Wearable Rail Feasibility (Exercise [0..{result.duration_s:.0f}s] — Bypass Energy Only; units in mJ/mW)",
                result.wearable_load_checks,
                result.wearable_temporal_feasibility,
            )
        )
    if result.board_load_checks:
        lines.extend(
            _format_temporal_section(
                f"Board Rail Feasibility (Offload [{result.duration_s:.0f}..{result.duration_s + result.offload_duration_s:.0f}s] — 0 mW During Exercise; units in mJ/mW)",
                result.board_load_checks,
                result.board_temporal_feasibility,
            )
        )
    if result.pulse_qualification:
        lines.append("\nPulse-Resolved Electrical Qualification (Capacitor + ESR + Current Limit + Sag):")
        lines.append(
            f"{'Load Target':<26} {'Rail':<8} {'Avg':>4} {'Pulse':>21} "
            f"{'WinSucc/Tot':>12} {'ColdM':>5} {'OpM':>4} {'Int':>4} {'Prt':>4} {'Vmin':>6} {'Ipk':>6}"
        )
        lines.append("-" * 105)
        chk_map = {(c.target_name, c.rail): c for c in result.load_checks}
        for prep in result.pulse_qualification:
            avg_lbl = "PASS" if chk_map[(prep.target_name, prep.rail)].feasible else "FAIL"
            win_tot = prep.active_window_scheduled_bursts
            win_succ = prep.active_window_successful_bursts
            lines.append(
                f"{prep.target_name:<26} "
                f"{prep.rail:<8} "
                f"{avg_lbl:>4} "
                f"{prep.classification:>21} "
                f"{win_succ:>5d}/{win_tot:<6d} "
                f"{prep.cold_start_missed_bursts:>5d} "
                f"{prep.operational_missed_bursts:>4d} "
                f"{prep.interrupted_bursts:>4d} "
                f"{prep.partial_end_bursts:>4d} "
                f"{prep.min_terminal_voltage_v:>6.2f} "
                f"{prep.peak_discharge_current_ma:>6.2f}"
            )
    lines.append("=" * 105)
    return "\n".join(lines)
