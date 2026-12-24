"""Interactive Local Engineering Design Studio Backend (Phase 5C).

Serves a lightweight single-page local web workbench (`studio_ui.html`) on `127.0.0.1`
with zero cloud services, credentials, or external JS frameworks. ALL physics,
conservation checks, C17/Python differential replay, optimization, durability,
calibration, and export generation execute strictly inside the shared engine.
"""

from __future__ import annotations

import csv
import functools
import hashlib
import http.server
import io
import json
import math
import secrets
from collections import OrderedDict
import threading
import urllib.parse
import webbrowser
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from kinetic_mesh.calibration import build_synthetic_dataset, calibrate_parameters, validate_on_held_out
from kinetic_mesh.certified_runtime import (
    CertificationBounds,
    DEFAULT_V4_WORKLOAD,
    run_certified_runtime,
)
from kinetic_mesh.durability import UsageStressSchedule, run_durability_lab
from kinetic_mesh.embedded_bridge import (
    measure_c17_host_footprint_and_latency,
    replay_workload_differential,
)
from kinetic_mesh.failure_modes import FaultConfig, inject_ankle_coupler_disconnect, inject_cracked_bus
from kinetic_mesh.lab_integration import (
    HILReplayAdapter,
    LabValidationError,
    generate_example_lab_fixtures,
    list_lab_qualification_templates,
    load_and_validate_lab_bundle,
)
from kinetic_mesh.models import (
    DEFAULT_LOAD_TARGETS,
    DEFAULT_WEARABLE_BUFFER,
    ElectricalBufferConfig,
    MotionProfile,
)
from kinetic_mesh.optimizer import (
    ALL_ZONE_IDS,
    ANATOMICAL_ZONES,
    OptimizationScenario,
    _evaluate_candidate_with_precomputed,
    _precompute_scenario,
    optimize_under_admissible_uncertainty,
    optimize_zone_configuration,
)
from kinetic_mesh.provenance import build_provenance_report
from kinetic_mesh.pulse import build_wearable_harvest_events, simulate_pulse_resolved_events
from kinetic_mesh.simulator import load_profile, run_simulation

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"
EXAMPLES_LAB_DIR = REPO_ROOT / "examples" / "lab"
UI_HTML_PATH = Path(__file__).resolve().parent / "studio_ui.html"

ALLOWED_CONFIGS = ("walking", "sprinting", "basketball_cut", "sweat_degraded")



# Keep the HTTP workbench local and bound memory used by request and result storage.
MAX_JSON_BODY_BYTES = 256 * 1024
# Legacy clients replay the complete server-returned optimization trace.
MAX_LEGACY_EXPORT_BODY_BYTES = 4 * 1024 * 1024
MAX_STORED_RESULTS = 8

_NUMBER_BOUNDS = {
    "duration_s": (2, 3600), "stride_freq_hz": (0, 20),
    "humidity_rh": (0, 1), "sweat_level": (0, 1), "garment_fit_factor": (0, 1),
    "capacitance_f": (0.0001, 10), "v_max_v": (0.001, 100),
    "v_min_cutoff_v": (0, 100), "esr_ohm": (0, 10000),
    "max_discharge_current_ma": (1, 10000), "regulator_efficiency": (0.1, 1),
    "initial_soc": (0, 1), "target_wearable_mw": (0, 100000),
}
_INTEGER_BOUNDS = {"wash_cycles": (0, 1000000), "flex_cycles": (0, 1000000000),
                   "seed": (0, 2**32 - 1), "durability_cycles": (10, 200)}
_BOOLEAN_FIELDS = {"bypass_to_sense", "crack_left_bus", "crack_right_bus",
                   "disconnect_ankle", "require_harvest_sustainable"}
_ENUM_FIELDS = {
    "config_name": ALLOWED_CONFIGS, "offload_mode": ("direct", "inductive"),
    "teng_pair": ("fluoropolymer_nylon", "ptfe_silk", "pdms_cotton"),
    "piezo_material": ("pvdf_film", "pvdf_trfe_nanofiber"),
    "bus_material": ("silver_nanowire", "graphene_yarn", "cnt_yarn"),
    "calibration_kind": ("narrow_dry_unidentifiable", "rich_multi_stress"),
}
_SELECTION_FIELDS = {"selected_zones": ALL_ZONE_IDS,
                     "selected_task_ids": tuple(t.task_id for t in DEFAULT_V4_WORKLOAD)}


def _validate_analysis_params(params: Dict[str, Any]) -> None:
    if not isinstance(params, dict):
        raise ValueError("Analysis parameters must be a JSON object")
    for key, value in params.items():
        if key in _NUMBER_BOUNDS:
            lo, hi = _NUMBER_BOUNDS[key]
            if type(value) not in (int, float) or not lo <= value <= hi or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number in [{lo}, {hi}]")
        elif key in _INTEGER_BOUNDS:
            lo, hi = _INTEGER_BOUNDS[key]
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"{key} must be an integer in [{lo}, {hi}]")
        elif key in _BOOLEAN_FIELDS:
            if type(value) is not bool:
                raise ValueError(f"{key} must be a boolean")
        elif key in _ENUM_FIELDS:
            if not isinstance(value, str) or value not in _ENUM_FIELDS[key]:
                raise ValueError(f"Invalid {key}")
        elif key in _SELECTION_FIELDS:
            if not isinstance(value, list) or not value or any(
                not isinstance(item, str) or item not in _SELECTION_FIELDS[key] for item in value
            ) or len(set(value)) != len(value):
                raise ValueError(f"{key} must be a nonempty array of unique supported identifiers")
        else:
            raise ValueError(f"Unknown analysis field: {key}")
    if params.get("v_min_cutoff_v", 1.8) >= params.get("v_max_v", 5.0):
        raise ValueError("v_min_cutoff_v must be less than v_max_v")


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-JSON numeric constant: {value}")


def _unique_json_object(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    obj: Dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("Duplicate JSON object key")
        obj[key] = value
    return obj


def _finite_json_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("JSON number is outside finite range")
    return result


def get_studio_bootstrap() -> Dict[str, Any]:
    """Return all schema metadata, zone descriptors, defaults, and C17 host footprint cleanly."""
    if not (EXAMPLES_LAB_DIR / "synthetic_walking_fixture" / "manifest.json").exists():
        generate_example_lab_fixtures(EXAMPLES_LAB_DIR)

    return {
        "studio_version": "0.5.0",
        "license": "PolyForm-Noncommercial-1.0.0",
        "host_mode": "LOCAL_ONLY_127_0_0_1_NO_CLOUD",
        "configs": list(ALLOWED_CONFIGS),
        "materials": {
            "teng_pair": ["fluoropolymer_nylon", "ptfe_silk", "pdms_cotton"],
            "piezo_material": ["pvdf_film", "pvdf_trfe_nanofiber"],
            "bus_material": ["silver_nanowire", "graphene_yarn", "cnt_yarn"],
            "offload_mode": ["direct", "inductive"],
        },
        "zones": [asdict(ANATOMICAL_ZONES[zid]) for zid in ALL_ZONE_IDS],
        "tasks": [asdict(t) for t in DEFAULT_V4_WORKLOAD],
        "default_request": {
            "config_name": "walking",
            "duration_s": 60.0,
            "stride_freq_hz": 1.8,
            "humidity_rh": 0.45,
            "sweat_level": 0.15,
            "garment_fit_factor": 0.85,
            "wash_cycles": 5,
            "flex_cycles": 15000,
            "bypass_to_sense": True,
            "offload_mode": "direct",
            "teng_pair": "fluoropolymer_nylon",
            "piezo_material": "pvdf_film",
            "bus_material": "silver_nanowire",
            "selected_zones": ["piezo:heel", "piezo:lateral_forefoot", "piezo:metatarsal_head"],
            "crack_left_bus": False,
            "crack_right_bus": False,
            "disconnect_ankle": False,
            "capacitance_f": 0.008,
            "v_max_v": 5.0,
            "v_min_cutoff_v": 1.8,
            "esr_ohm": 2.5,
            "max_discharge_current_ma": 40.0,
            "regulator_efficiency": 0.86,
            "initial_soc": 0.25,
            "selected_task_ids": ["imu_sample", "ble_beacon", "flash_log"],
            "target_wearable_mw": 0.135,
            "require_harvest_sustainable": False,
            "durability_cycles": 60,
            "calibration_kind": "narrow_dry_unidentifiable",
            "seed": 42,
        },
        "c17_footprint": measure_c17_host_footprint_and_latency(),
        "lab_fixtures": [
            {"id": "synthetic_walking_fixture", "label": "Synthetic Walking Fixture (Clean Seed 505)"},
            {"id": "faulted_clipping_fixture", "label": "Faulted Clipping & Drift Fixture (Reject Demo)"},
        ],
        "lab_protocol_templates": list_lab_qualification_templates(),
        "parameter_provenance": build_provenance_report()["counts"],
    }


def run_studio_analysis(params: Dict[str, Any]) -> Dict[str, Any]:
    """Execute complete shared-engine analysis from Studio controls (strict finite JSON)."""
    _validate_analysis_params(params)
    cfg_name = str(params.get("config_name", "walking"))
    if cfg_name not in ALLOWED_CONFIGS:
        raise ValueError(f"Unsupported config_name '{cfg_name}'")

    base_profile, base_faults = load_profile(CONFIGS_DIR / f"{cfg_name}.yaml")

    duration_s = float(params.get("duration_s", 60.0))
    if not (2.0 <= duration_s <= 3600.0):
        raise ValueError("duration_s must lie in [2, 3600]")

    stride_hz = float(params.get("stride_freq_hz", base_profile.stride_freq_hz))
    hum = float(params.get("humidity_rh", base_profile.humidity_rh))
    sweat = float(params.get("sweat_level", base_profile.sweat_level))
    fit = float(params.get("garment_fit_factor", base_profile.garment_fit_factor))
    washes = int(params.get("wash_cycles", base_profile.wash_cycles))
    flexes = int(params.get("flex_cycles", base_profile.flex_cycles))
    seed = int(params.get("seed", 42))

    if not (0.0 <= hum <= 1.0) or not (0.0 <= sweat <= 1.0) or not (0.0 <= fit <= 1.0):
        raise ValueError("humidity_rh, sweat_level, and garment_fit_factor must lie in [0, 1]")

    teng_pair = str(params.get("teng_pair", base_profile.teng_pair))
    piezo_mat = str(params.get("piezo_material", base_profile.piezo_material))
    bus_mat = str(params.get("bus_material", base_profile.bus_material))
    offload_mode = str(params.get("offload_mode", "direct"))
    bypass = bool(params.get("bypass_to_sense", True))

    profile = replace(
        base_profile,
        duration_s=duration_s,
        stride_freq_hz=stride_hz,
        humidity_rh=hum,
        sweat_level=sweat,
        garment_fit_factor=fit,
        wash_cycles=max(0, washes),
        flex_cycles=max(0, flexes),
        teng_pair=teng_pair,  # type: ignore[arg-type]
        piezo_material=piezo_mat,  # type: ignore[arg-type]
        bus_material=bus_mat,  # type: ignore[arg-type]
        bypass_to_sense=bypass,
        random_seed=seed,
    )

    faults = base_faults
    if bool(params.get("crack_left_bus", False)):
        faults = inject_cracked_bus(faults, bus_name="left_leg_bus", severity=1.0)
    if bool(params.get("crack_right_bus", False)):
        faults = inject_cracked_bus(faults, bus_name="right_leg_bus", severity=1.0)
    if bool(params.get("disconnect_ankle", False)):
        faults = inject_ankle_coupler_disconnect(faults, disconnected=True)

    # Full-garment baseline physical pipeline & coupled zone selection
    full_sim = run_simulation(profile, offload_mode=offload_mode, faults=faults, dt_s=0.1)  # type: ignore[arg-type]

    selected_zones = tuple(params.get("selected_zones", list(ALL_ZONE_IDS)))
    for z in selected_zones:
        if z not in ANATOMICAL_ZONES:
            raise ValueError(f"Unknown zone '{z}'")
    scen_cur = OptimizationScenario(name="studio_active", profile=profile, faults=faults, offload_mode=offload_mode)  # type: ignore[arg-type]
    pre_cur = [_precompute_scenario(scen_cur)]
    cand_cur = _evaluate_candidate_with_precomputed(
        selected_zones=selected_zones,
        precomputed=pre_cur,
        target_energy_j=None,
        target_avg_mw=0.0,
        rail_target="wearable_bypass",
        include_full_hybrid_storage=True,
    )
    wear_j_sel = cand_cur.worst_case_wearable_energy_j

    # Electrical buffer & task workload
    buf = ElectricalBufferConfig(
        capacitance_f=max(1e-4, float(params.get("capacitance_f", 0.008))),
        v_max_v=float(params.get("v_max_v", 5.0)),
        v_min_cutoff_v=float(params.get("v_min_cutoff_v", 1.8)),
        esr_ohm=max(0.0, float(params.get("esr_ohm", 2.5))),
        max_discharge_current_ma=max(1.0, float(params.get("max_discharge_current_ma", 40.0))),
        regulator_efficiency=min(1.0, max(0.1, float(params.get("regulator_efficiency", 0.86)))),
        leakage_power_mw=DEFAULT_WEARABLE_BUFFER.leakage_power_mw,
    )
    init_soc = min(1.0, max(0.0, float(params.get("initial_soc", 0.25))))

    # Pulse-resolved BLE burst waveform trace
    ble_target = next(t for t in DEFAULT_LOAD_TARGETS if "BLE" in t.name)
    pulse_dur = min(12.0, duration_s)
    pulse_prof = replace(profile, duration_s=pulse_dur)
    wear_events_pulse = build_wearable_harvest_events(pulse_prof, wear_j_sel * (pulse_dur / duration_s))
    pulse_rep, pulse_trace = simulate_pulse_resolved_events(
        target=replace(ble_target, rail="wearable"),
        duration_s=pulse_dur,
        harvest_events=wear_events_pulse,
        buffer_config=buf,
        initial_buffer_soc=init_soc,
        precharged_already_awake=init_soc > 0.0,
        record_trace=True,
    )

    # Task admission timeline + Python vs C17 differential comparison
    sel_task_ids = list(params.get("selected_task_ids", ["imu_sample", "ble_beacon", "flash_log"]))
    tasks = [t for t in DEFAULT_V4_WORKLOAD if t.task_id in sel_task_ids]
    bounds = CertificationBounds.from_buffer(buf)
    cert_rep = run_certified_runtime(
        tasks=tasks,
        duration_s=pulse_dur,
        harvest_events=wear_events_pulse,
        buf=buf,
        bounds=bounds,
        initial_buffer_soc=init_soc,
        precharged_already_awake=init_soc > 0.0,
        record_trace=True,
        max_logged_certs=36,
    )
    diff_rep = replay_workload_differential(
        tasks=tasks,
        duration_s=pulse_dur,
        harvest_events=wear_events_pulse,
        buf=buf,
        bounds=bounds,
        initial_buffer_soc=init_soc,
        precharged_already_awake=init_soc > 0.0,
    )

    # Durability curve over configured cycles
    dur_cycles = max(10, min(200, int(params.get("durability_cycles", 60))))
    dur_rep = run_durability_lab(
        profile=profile,
        cycles=dur_cycles,
        faults=faults,
        offload_mode=offload_mode,  # type: ignore[arg-type]
    )

    # Calibration-uncertainty Pareto comparison (nominal vs uncertainty-qualified)
    cal_kind = str(params.get("calibration_kind", "narrow_dry_unidentifiable"))
    ds, _ = build_synthetic_dataset(kind=cal_kind, noise_level=0.04, seed=seed)  # type: ignore[arg-type]
    admissible = calibrate_parameters(ds, seed=seed)
    target_mw = max(0.0, float(params.get("target_wearable_mw", 0.135)))
    req_sust = bool(params.get("require_harvest_sustainable", False))

    scen_dry = OptimizationScenario(
        name="dry_fresh_exercise",
        profile=replace(profile, humidity_rh=0.42, sweat_level=0.22, wash_cycles=2, flex_cycles=6000),
        faults=faults,
        offload_mode=offload_mode,  # type: ignore[arg-type]
    )
    scen_wet = OptimizationScenario(
        name="humid_sweat_aged35",
        profile=replace(
            profile,
            humidity_rh=max(profile.humidity_rh, 0.88),
            sweat_level=max(profile.sweat_level, 0.85),
            wash_cycles=max(profile.wash_cycles, 35),
            flex_cycles=max(profile.flex_cycles, 105_000),
        ),
        faults=faults,
        offload_mode=offload_mode,  # type: ignore[arg-type]
    )
    opt_u = optimize_under_admissible_uncertainty(
        admissible=admissible,
        scenarios=[scen_dry, scen_wet],
        workload_tasks=tasks,
        target_wearable_avg_mw=target_mw,
        initial_buffer_soc=0.50,
        runtime_eval_duration_s=10.0,
        require_harvest_sustainable=req_sust,
    )

    # Also build quick nominal Pareto curve for interactive Pareto scatter
    opt_nom = optimize_zone_configuration(
        scenarios=[scen_dry, scen_wet],
        target_avg_mw=target_mw,
        rail_target="wearable_bypass",
    )

    cfg_hash = hashlib.sha256(
        json.dumps(params, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()[:16]

    # Explicit top-level qualification badge (never mark unqualified design approved)
    if opt_u.status != "FEASIBLE" or opt_u.recommended_uncertainty_aware is None:
        badge = opt_u.status
    elif opt_u.recommended_uncertainty_aware.harvest_sustainable:
        badge = "BOUNDED_FINITE_HARVEST_SUSTAINABLE"
    else:
        badge = opt_u.recommended_uncertainty_aware.sustainability_classification

    return {
        "studio_version": "0.5.0",
        "config_hash": cfg_hash,
        "qualification_badge": badge,
        "qualification_scope": {
            "badge_applies_to": "optimizer_recommendation_only_not_selected_subset",
            "selected_runtime": {"duration_s": pulse_dur, "initial_soc": init_soc,
                                 "buffer": asdict(buf), "task_ids": [t.task_id for t in tasks]},
            "recommended_runtime": {
                "duration_s": min(10.0, duration_s), "initial_soc": 0.50,
                "cold_start_probe_soc": 0.0, "candidate_zones": list(ALL_ZONE_IDS),
                "buffer": "Optimizer-selected capacitance, calibrated ESR/efficiency, "
                          "standard wearable voltage/current/leakage; not selected buffer controls",
            },
            "waterfall_and_durability": "full_mesh_baseline_not_selected_subset",
        },
        "uncalibrated_notice": "Model uses assumed/literature parameters & synthetic fixtures (`measured=0`). NOT physical hardware certification.",
        "selected_subset": {
            "zone_ids": list(cand_cur.zone_ids),
            "n_zones": cand_cur.n_zones,
            "total_mass_g": round(cand_cur.total_mass_g, 2),
            "routing_topology": cand_cur.routing_topology_label,
            "wearable_energy_j": round(wear_j_sel, 6),
            "wearable_avg_mw": round((wear_j_sel * 1e3) / duration_s, 4),
            "useful_energy_j": round(cand_cur.worst_case_useful_energy_j, 6),
            "stiffness_proxy": cand_cur.stiffness_proxy_score,
            "thermal_proxy": cand_cur.thermal_burden_proxy_score,
            "fault_state": cand_cur.scenario_outcomes[0].fault_state,
        },
        "waterfall_full_mesh": [
            {
                "stage": l.stage_name,
                "output_mj": round(l.output_energy_j * 1000.0, 3),
                "bypass_mj": round(l.useful_bypass_j * 1000.0, 3),
                "retained_mj": round(l.retained_energy_j * 1000.0, 3),
                "loss_mj": round(l.loss_energy_j * 1000.0, 3),
            }
            for l in full_sim.layers
        ],
        "pulse_qualification": {
            "classification": pulse_rep.classification,
            "successful_bursts": pulse_rep.active_window_successful_bursts,
            "scheduled_bursts": pulse_rep.active_window_scheduled_bursts,
            "min_v_term_v": round(pulse_rep.min_terminal_voltage_v, 4),
            "peak_current_ma": round(pulse_rep.peak_discharge_current_ma, 3),
            "trace_times_s": [round(x, 4) for x in pulse_trace.times_s[::2]],
            "trace_v_oc_v": [round(x, 4) for x in pulse_trace.v_oc_v[::2]],
            "trace_v_term_v": [round(x, 4) for x in pulse_trace.v_term_v[::2]],
            "trace_soc": [round(x, 4) for x in pulse_trace.soc[::2]],
        },
        "runtime_comparison": {
            "certificate_counts": dict(cert_rep.certificate_counts),
            "useful_by_category_mj": {k: round(v * 1000.0, 4) for k, v in cert_rep.useful_by_category_j.items()},
            "sample_certificates": cert_rep.sample_certificates[:16],
            "differential": diff_rep,
        },
        "durability": {
            "cycles": dur_rep.cycles,
            "first_eol_component": dur_rep.unrepaired.first_eol_component,
            "first_eol_cycle": dur_rep.unrepaired.first_eol_cycle,
            "system_eol_cycle": dur_rep.unrepaired.system_functional_failure_cycle,
            "unrepaired_energy_j": round(dur_rep.unrepaired.cumulative_useful_energy_j, 3),
            "modular_repair_energy_j": round(dur_rep.modular_repair.cumulative_useful_energy_j, 3),
            "cycle_axis": [pt.cycle_index for pt in dur_rep.unrepaired.snapshots],
            "encap_health": [round(pt.health_teng_encapsulation * 100, 2) for pt in dur_rep.unrepaired.snapshots],
            "bus_health": [round(pt.health_conductive_bus * 100, 2) for pt in dur_rep.unrepaired.snapshots],
            "coupler_health": [round(pt.health_ankle_coupler * 100, 2) for pt in dur_rep.unrepaired.snapshots],
            "piezo_health": [round(pt.health_piezo_footwear * 100, 2) for pt in dur_rep.unrepaired.snapshots],
        },
        "optimization_under_uncertainty": opt_u.to_dict(),
        "pareto_points": [
            {
                "zone_ids": list(c.zone_ids),
                "n_zones": c.n_zones,
                "mass_g": round(c.total_mass_g, 2),
                "stiffness_proxy": c.stiffness_proxy_score,
                "wearable_mw": round(c.worst_case_wearable_avg_mw, 4),
            }
            for c in opt_nom.pareto_frontier[:20]
        ],
        "admissible_calibration": admissible.to_dict(),
    }


def import_and_replay_lab_fixture(req: Dict[str, Any]) -> Dict[str, Any]:
    """Import an immutable lab bundle (fixture name or filesystem path) and run HIL replay."""
    if not (EXAMPLES_LAB_DIR / "synthetic_walking_fixture" / "manifest.json").exists():
        generate_example_lab_fixtures(EXAMPLES_LAB_DIR)

    if not isinstance(req, dict) or set(req) not in ({"fixture_id"}, {"bundle_path"}) or any(
        not isinstance(value, str) or not value.strip() for value in req.values()
    ):
        raise LabValidationError("Provide exactly one nonempty string fixture_id or bundle_path")
    if "fixture_id" in req and req["fixture_id"]:
        fid = str(req["fixture_id"])
        if fid not in ("synthetic_walking_fixture", "faulted_clipping_fixture"):
            raise LabValidationError(f"UNKNOWN_FIXTURE_ID: {fid!r}")
        bdir = EXAMPLES_LAB_DIR / fid
    elif "bundle_path" in req and req["bundle_path"]:
        bdir = Path(str(req["bundle_path"]))
    else:
        raise LabValidationError("Provide 'fixture_id' or 'bundle_path'")

    bundle = load_and_validate_lab_bundle(bdir)
    hil = HILReplayAdapter()
    return hil.run_qualification(bundle)


def export_studio_bundle(analysis: Dict[str, Any], fmt: str = "summary") -> Tuple[str, str, str]:
    """Return `(filename, mime_type, content)` in strict JSON, CSV, or Markdown summary."""
    cfg_h = analysis.get("config_hash", "unknown")
    if fmt == "json":
        return (
            f"kinetic_mesh_v5_study_{cfg_h}.json",
            "application/json",
            json.dumps(analysis, indent=2, allow_nan=False),
        )
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["section", "metric", "value"])
        w.writerow(["meta", "config_hash", cfg_h])
        w.writerow(["meta", "qualification_badge_optimizer_only", analysis.get("qualification_badge")])
        w.writerow(["meta", "qualification_scope", json.dumps(analysis.get("qualification_scope", {}), allow_nan=False)])
        sel = analysis.get("selected_subset", {})
        for k, v in sel.items():
            w.writerow(["selected_subset", k, json.dumps(v) if isinstance(v, list) else v])
        opt = analysis.get("optimization_under_uncertainty", {})
        w.writerow(["optimization", "status", opt.get("status")])
        w.writerow(["optimization", "realizations_checked", opt.get("total_realizations_checked")])
        rec = opt.get("recommended_uncertainty_aware")
        if rec:
            w.writerow(["recommended_uncertainty_aware", "zones", "|".join(rec.get("zone_ids", []))])
            w.writerow(["recommended_uncertainty_aware", "mass_g", rec.get("total_mass_g")])
            w.writerow(["recommended_uncertainty_aware", "realizations_passed", f"{rec.get('realizations_passed')}/{rec.get('realizations_evaluated')}"])
            w.writerow(["recommended_uncertainty_aware", "sustainability_classification", rec.get("sustainability_classification")])
        diff = analysis.get("runtime_comparison", {}).get("differential", {})
        if diff:
            py = diff.get("python_reference", {})
            c17 = diff.get("c17_portable_runtime", {})
            w.writerow(["differential_py", "completed", py.get("completed")])
            w.writerow(["differential_c17", "completed", c17.get("completed")])
            w.writerow(["differential_c17", "mean_admission_ns", c17.get("mean_admission_ns")])
        return (f"kinetic_mesh_v5_metrics_{cfg_h}.csv", "text/csv", buf.getvalue())

    opt = analysis.get("optimization_under_uncertainty", {})
    rec = opt.get("recommended_uncertainty_aware")
    nom = opt.get("nominal_optimum")
    diff = analysis.get("runtime_comparison", {}).get("differential", {})
    lines = [
        f"# Kinetic-Mesh-Sim V5 Engineering Summary (`{cfg_h}`)",
        "",
        f"- **Optimizer Recommendation Qualification Status (not selected subset):** `{analysis.get('qualification_badge')}`",
        f"- **Notice:** {analysis.get('uncalibrated_notice')}",
        f"- **Analysis scope:** `{json.dumps(analysis.get('qualification_scope', {}), allow_nan=False)}`",
        f"- **Selected Zones:** `{analysis['selected_subset']['zone_ids']}` (`{analysis['selected_subset']['total_mass_g']} g`, wearable `{analysis['selected_subset']['wearable_avg_mw']} mW`)",
        f"- **Optimization Status:** `{opt.get('status')}` (Checked finite realizations: `{opt.get('total_realizations_checked')}`)",
        f"- **Nominal Optimum:** `{nom['zone_ids'] if nom else None}` (Fails under uncertainty: `{opt.get('nominal_optimum_fails_under_uncertainty')}`)",
        f"- **Uncertainty-Qualified Design:** `{rec['zone_ids'] if rec else None}` (`{rec['sustainability_classification'] if rec else 'N/A'}`)",
        f"- **Differential Replay (Python vs C17):** `delta_completed={diff.get('differential_comparison', {}).get('completed_delta_c17_minus_python')}`, `C17 mean admission={diff.get('c17_portable_runtime', {}).get('mean_admission_ns')} ns`, `MCU=UNAVAILABLE`",
    ]
    return (f"kinetic_mesh_v5_summary_{cfg_h}.md", "text/markdown", "\n".join(lines))


class StudioHTTPServer(http.server.ThreadingHTTPServer):
    def __init__(self, address: Tuple[str, int]) -> None:
        super().__init__(address, StudioHTTPHandler)
        self.results: OrderedDict[str, str] = OrderedDict()
        self.results_lock = threading.Lock()

    def store_result(self, analysis: Dict[str, Any]) -> Dict[str, Any]:
        result = {**analysis, "result_id": secrets.token_urlsafe(24)}
        encoded = json.dumps(result, sort_keys=True, allow_nan=False)
        with self.results_lock:
            self.results[result["result_id"]] = encoded
            while len(self.results) > MAX_STORED_RESULTS:
                self.results.popitem(last=False)
        return result

    def resolve_result(self, body: Dict[str, Any]) -> Dict[str, Any]:
        # Legacy clients may submit the exact returned result (including its ID).
        # The exported evidence always comes from server storage, never the request.
        if "analysis" in body and set(body) <= {"format", "analysis"}:
            submitted = body["analysis"]
            if not isinstance(submitted, dict):
                raise ValueError("analysis must be a server-generated result")
            rid = submitted.get("result_id")
        elif set(body) <= {"format", "result_id"}:
            submitted = None
            rid = body.get("result_id")
        else:
            raise ValueError("Export requires a server-generated result_id")
        if not isinstance(rid, str):
            raise ValueError("Export requires a server-generated result_id")
        with self.results_lock:
            encoded = self.results.get(rid)
        if encoded is None:
            raise ValueError("Unknown or expired result_id; rerun analysis")
        if submitted is not None and json.dumps(submitted, sort_keys=True, allow_nan=False) != encoded:
            raise ValueError("Edited analysis cannot be exported as qualified evidence")
        return json.loads(encoded)


class StudioHTTPHandler(http.server.BaseHTTPRequestHandler):
    """Thread-safe local HTTP handler routing Studio UI and pure JSON backend endpoints."""

    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep terminal output crisp

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _valid_local_request(self) -> bool:
        host = f"127.0.0.1:{self.server.server_address[1]}"
        # A missing Origin is allowed for local CLI clients; browser cross-origin is not.
        ok = (self.client_address[0] == "127.0.0.1" and
              self.headers.get_all("Host", []) == [host] and
              self.headers.get_all("Origin", []) in ([], [f"http://{host}"]) and
              self.headers.get("Sec-Fetch-Site", "same-origin") in ("same-origin", "none"))
        if not ok:
            self._send_json(403, {"error": "Studio accepts only same-origin loopback requests"})
        return ok

    def _read_json_body(self, max_bytes: int = MAX_JSON_BODY_BYTES) -> Dict[str, Any]:
        if self.headers.get("Transfer-Encoding") is not None:
            raise ValueError("Transfer-Encoding unsupported")
        if self.headers.get_content_type() != "application/json":
            raise ValueError("Content-Type application/json required")
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
            raise ValueError("One valid Content-Length required")
        ln = int(lengths[0])
        if not 0 < ln <= max_bytes:
            raise ValueError("JSON body length outside supported bound")
        self.connection.settimeout(10)
        raw = self.rfile.read(ln)
        if len(raw) != ln:
            raise ValueError("Incomplete JSON body")
        obj = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant,
                         parse_float=_finite_json_float, object_pairs_hook=_unique_json_object)
        if not isinstance(obj, dict):
            raise ValueError("Request must be a JSON object")
        return obj

    def do_GET(self) -> None:
        if not self._valid_local_request():
            return
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html = UI_HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if parsed.path == "/api/bootstrap":
            self._send_json(200, get_studio_bootstrap())
            return
        self._send_json(404, {"error": f"Unknown endpoint {parsed.path}"})

    def do_POST(self) -> None:
        if not self._valid_local_request():
            return
        parsed = urllib.parse.urlparse(self.path)
        try:
            body = self._read_json_body(MAX_LEGACY_EXPORT_BODY_BYTES if parsed.path == "/api/export" else MAX_JSON_BODY_BYTES)
            if parsed.path == "/api/analyze":
                res = run_studio_analysis(body)
                self._send_json(200, self.server.store_result(res))
                return
            if parsed.path == "/api/lab/import":
                res = import_and_replay_lab_fixture(body)
                self._send_json(200, res)
                return
            if parsed.path == "/api/export":
                fmt = body.get("format", "summary")
                if fmt not in ("summary", "csv", "json"):
                    raise ValueError("Unsupported export format")
                analysis = self.server.resolve_result(body)
                fname, mime, content = export_studio_bundle(analysis, fmt=fmt)
                self._send_json(200, {"filename": fname, "mime_type": mime, "content": content})
                return
            self._send_json(404, {"error": f"Unknown POST endpoint {parsed.path}"})
        except (ValueError, KeyError, TypeError, OverflowError, RecursionError, TimeoutError, LabValidationError) as exc:
            self._send_json(400, {"error": str(exc), "error_type": type(exc).__name__})
        except Exception as exc:
            self._send_json(500, {"error": str(exc), "error_type": type(exc).__name__})


def start_studio_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> http.server.ThreadingHTTPServer:
    """Start the local Design Studio server and optionally open the browser."""
    if host != "127.0.0.1":
        raise ValueError("Studio must bind to 127.0.0.1")
    server = StudioHTTPServer((host, port))
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"Kinetic-Mesh-Sim V5 Design Studio running locally at {url}")
    print("Zero cloud telemetry | Shared Python+C17 engine | Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.4, functools.partial(webbrowser.open, url)).start()
    return server


def studio_cli_main() -> int:
    """Standalone CLI entrypoint (`kinetic-mesh-studio`)."""
    import argparse

    p = argparse.ArgumentParser(description="Launch Kinetic-Mesh-Sim V5 Local Design Studio")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    srv = start_studio_server(host=args.host, port=args.port, open_browser=not args.no_browser)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()
    return 0
