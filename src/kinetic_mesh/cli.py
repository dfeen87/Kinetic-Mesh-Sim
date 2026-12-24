"""Command-line interface for the Kinetic-Mesh-Sim V4.1 digital twin."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Optional, Sequence

from kinetic_mesh.calibration import (
    build_synthetic_dataset,
    calibrate_parameters,
    rank_prospective_experiments,
    validate_on_held_out,
)
from kinetic_mesh.certified_runtime import (
    CertificationBounds,
    DEFAULT_V4_WORKLOAD,
    compare_v4_schedulers,
    verify_abstract_runtime_contracts,
)
from kinetic_mesh.durability import UsageStressSchedule, run_durability_lab
from kinetic_mesh.failure_modes import (
    inject_ankle_coupler_disconnect,
    inject_board_contamination,
    inject_cracked_bus,
    merge_fault_lists,
)
from kinetic_mesh.models import DEFAULT_LOAD_TARGETS, DEFAULT_WEARABLE_BUFFER, ElectricalBufferConfig
from kinetic_mesh.optimizer import (
    OptimizationScenario,
    build_default_uncertainty_scenarios,
    optimize_under_admissible_uncertainty,
    optimize_zone_configuration,
)
from kinetic_mesh.pulse import (
    build_board_offload_events,
    build_wearable_harvest_events,
    default_buffer_for_rail,
    export_pulse_results_csv,
    export_pulse_trace_csv,
    simulate_pulse_resolved_events,
)
from kinetic_mesh.scheduler import DEFAULT_EMBEDDED_TASKS, compare_schedulers_for_profile
from kinetic_mesh.simulator import (
    format_simulation_report,
    load_profile,
    run_simulation,
    run_v3_integrated_study,
    run_v4_integrated_study,
)
from kinetic_mesh.sweep import export_sweep_outputs, run_parameter_sweep
from kinetic_mesh.visualize import (
    plot_durability_curves,
    plot_energy_waterfall,
    plot_pareto_frontier,
    plot_pulse_timeline,
    plot_scheduler_comparison,
    plot_v4_certified_study,
    plot_v4_identifiability_and_validation,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for `python -m kinetic_mesh.cli`."""
    parser = argparse.ArgumentParser(
        prog="kinetic-mesh",
        description="5-layer wearable human-motion energy harvesting digital twin & pulse-resolved sandbox.",
    )
    parser.add_argument(
        "--config",
        default="configs/sprinting.yaml",
        help="Path to athlete motion YAML profile (default: configs/sprinting.yaml).",
    )
    parser.add_argument(
        "--offload",
        choices=("direct", "inductive"),
        default="direct",
        help="Ground transfer board offload mode (default: direct).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional simulation duration override in seconds.",
    )
    parser.add_argument(
        "--offload-duration",
        type=float,
        default=None,
        help="Optional finite ground transfer-board offload window in seconds.",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=0.05,
        help="Discrete time-step dt_s in seconds for legacy grid comparison (default: 0.05).",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate the 5-layer energy waterfall chart PNG.",
    )
    parser.add_argument(
        "--plot-path",
        default="outputs/energy_waterfall.png",
        help="Output path for the waterfall chart (default: outputs/energy_waterfall.png).",
    )
    parser.add_argument(
        "--pulse-plot",
        action="store_true",
        help="Generate pulse-resolved timeline chart PNG (harvest, demand, V_oc/V_term, SoC, missed).",
    )
    parser.add_argument(
        "--pulse-plot-path",
        default="outputs/pulse_qualification.png",
        help="Output path for pulse timeline chart (default: outputs/pulse_qualification.png).",
    )
    parser.add_argument(
        "--pulse-target",
        default="BLE Beacon Bursts (1 Hz)",
        help="Load target name for --pulse-plot / --export-trace-csv.",
    )
    parser.add_argument(
        "--export-csv",
        default=None,
        help="Optional path to export pulse-resolved qualification summary CSV.",
    )
    parser.add_argument(
        "--export-trace-csv",
        default=None,
        help="Optional path to export event-resolved waveform telemetry CSV.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit strict RFC 8259 JSON simulation metrics (rejecting NaN/Infinity).",
    )
    parser.add_argument(
        "--disable-teng-cell",
        action="append",
        default=[],
        metavar="ZONE:INDEX[:MODE]",
        help="Inject a modular TENG cell fault, e.g. 'upper_arms:0:short' (repeatable).",
    )
    parser.add_argument(
        "--crack-bus",
        action="append",
        default=[],
        metavar="BUS_NAME",
        help="Inject a severed conductive bus ('left_leg_bus' or 'right_leg_bus').",
    )
    parser.add_argument(
        "--disconnect-ankle",
        action="store_true",
        help="Inject a disconnected ankle/shoe-collar magnetic coupler fault.",
    )
    parser.add_argument(
        "--humidity",
        type=float,
        default=None,
        help="Override ambient relative humidity [0.0..1.0].",
    )
    parser.add_argument(
        "--sweat",
        type=float,
        default=None,
        help="Override athlete sweat moisture saturation [0.0..1.0].",
    )
    parser.add_argument(
        "--board-dirt",
        type=float,
        default=None,
        help="Override transfer-board dirt contamination [0.0..1.0].",
    )
    parser.add_argument(
        "--board-moisture",
        type=float,
        default=None,
        help="Override transfer-board surface moisture [0.0..1.0].",
    )
    parser.add_argument(
        "--alignment-error",
        type=float,
        default=None,
        help="Override transfer-board coil/pad alignment error [0.0..1.0].",
    )
    parser.add_argument(
        "--bypass-to-sense",
        action="store_true",
        help="Enable PMU bypass-to-sense rail for direct on-shoe sensing.",
    )
    parser.add_argument(
        "--ac-output",
        action="store_true",
        help="Enable optional micro-inverter stage for AC output rail.",
    )
    # V3 Subcommand / Mode Flags
    parser.add_argument(
        "--compare-schedulers",
        action="store_true",
        help="Run V3 FixedPeriodic vs EnergyAware embedded scheduler benchmark.",
    )
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="Run V3 athlete-first coupled anatomical zone Pareto optimizer.",
    )
    parser.add_argument(
        "--target-mw",
        type=float,
        default=0.085,
        help="Target worst-case average mW constraint for --optimize / --v3-study (default: 0.085).",
    )
    parser.add_argument(
        "--durability-cycles",
        type=int,
        default=None,
        help="Run V3 Virtual Durability Laboratory for N service cycles (e.g. 80 or 100).",
    )
    parser.add_argument(
        "--sweep",
        type=int,
        default=None,
        help="Run V3 seeded vectorized design sweep over N parameter combinations (e.g. 2000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for --sweep and --v3-study (default: 42).",
    )
    parser.add_argument(
        "--v3-study",
        action="store_true",
        help="Run complete V3 end-to-end integrated study answering the central research question.",
    )
    parser.add_argument(
        "--v3-plots",
        action="store_true",
        help="Save V3 matplotlib figures (scheduler_comparison, pareto_frontier, durability_curves) under --v3-output-dir.",
    )
    parser.add_argument(
        "--v3-output-dir",
        default="outputs",
        help="Directory for V3 plots and CSV/JSON exports (default: outputs).",
    )
    # V4 Certified Runtime & Calibration-Aware Inverse Design Flags
    parser.add_argument(
        "--v4-verify",
        action="store_true",
        help="Run V4 Z3 SMT and exhaustive abstract runtime contract verifier.",
    )
    parser.add_argument(
        "--v4-calibrate",
        action="store_true",
        help="Run V4 calibration-aware inverse parameter estimation & held-out validation.",
    )
    parser.add_argument(
        "--v4-cal-kind",
        choices=("narrow_dry_unidentifiable", "rich_multi_stress"),
        default="narrow_dry_unidentifiable",
        help="Synthetic fixture regime for --v4-calibrate / --v4-study (default: narrow_dry_unidentifiable).",
    )
    parser.add_argument(
        "--v4-study",
        action="store_true",
        help="Run complete V4 integrated calibration -> optimization -> certified runtime qualification study.",
    )
    parser.add_argument(
        "--v4-target-mw",
        type=float,
        default=0.135,
        help="Wearable power contract (mW) for --v4-study (default: 0.135).",
    )
    parser.add_argument(
        "--v4-plots",
        action="store_true",
        help="Save V4 matplotlib figures under --v3-output-dir.",
    )
    # V5 Embedded Runtime, Laboratory Integration & Interactive Design Studio Flags
    parser.add_argument(
        "--studio",
        action="store_true",
        help="Launch the local V5 browser-based Design Studio on 127.0.0.1.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="TCP port for --studio (default: 8765; 0 picks ephemeral free port).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open a web browser tab when starting --studio.",
    )
    parser.add_argument(
        "--v5-walkthrough",
        action="store_true",
        help="Run complete Phase 5D V5 walkthrough (lab fixture + calibration + C17/Python differential + Studio exports).",
    )
    parser.add_argument(
        "--lab-bundle",
        default=None,
        help="Optional filesystem directory containing a v5.lab_bundle.1.0 manifest & raw CSVs for --v5-walkthrough.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the CLI simulator entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    profile, faults = load_profile(args.config)
    if args.duration is not None:
        profile = replace(profile, duration_s=args.duration)
    if args.offload_duration is not None:
        profile = replace(profile, offload_duration_s=args.offload_duration)
    if args.bypass_to_sense:
        profile = replace(profile, bypass_to_sense=True)

    if args.disable_teng_cell:
        faults = merge_fault_lists(faults, args.disable_teng_cell)
    for bus_name in args.crack_bus:
        faults = inject_cracked_bus(faults, bus_name=bus_name, severity=1.0)
    if args.disconnect_ankle:
        faults = inject_ankle_coupler_disconnect(faults, disconnected=True)
    if args.humidity is not None:
        faults = replace(faults, humidity_override=args.humidity)
    if args.sweat is not None:
        faults = replace(faults, sweat_override=args.sweat)
    if any(x is not None for x in (args.board_dirt, args.board_moisture, args.alignment_error)):
        faults = inject_board_contamination(
            faults,
            dirt_level=faults.board_dirt_level if args.board_dirt is None else args.board_dirt,
            moisture_level=(
                faults.board_moisture_level if args.board_moisture is None else args.board_moisture
            ),
            alignment_error=(
                faults.alignment_error if args.alignment_error is None else args.alignment_error
            ),
        )

    # Handle V5 Studio / Walkthrough modes cleanly
    if args.studio:
        from kinetic_mesh.studio_server import start_studio_server

        srv = start_studio_server(port=args.port, open_browser=not args.no_browser)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            srv.shutdown()
        return 0

    if args.v5_walkthrough:
        from kinetic_mesh.simulator import run_v5_end_to_end_walkthrough

        wk = run_v5_end_to_end_walkthrough(
            lab_bundle_dir=args.lab_bundle,
            output_dir=args.v3_output_dir,
            seed=args.seed,
        )
        if args.json:
            print(json.dumps(wk, indent=2, allow_nan=False))
        else:
            c17_fp = wk["portable_c17_runtime"]["host_footprint_and_latency"]
            diff = wk["portable_c17_runtime"]["differential_10s_replay"]["differential_comparison"]
            print(
                f"[V5 Walkthrough] Bundle={wk['lab_integration']['clean_dataset_id']} | "
                f"FaultRejected='{wk['lab_integration']['faulted_fixture_rejected']}'"
            )
            print(
                f"[V5 C17 Runtime] Host={c17_fp['host_ns_per_admission']} ns/adm | "
                f"RAM Kernel={c17_fp['ram_sizeof_kernel_state_bytes']} B | Shlib={c17_fp['shlib_file_bytes']} B | "
                f"Delta Completed={diff['completed_delta_c17_minus_python']} | MCU={wk['mcu_benchmark_status']}"
            )
            print(
                f"[V5 Studio & Uncertainty] Badge={wk['studio_verification']['qualification_badge']} | "
                f"StrictHarvestSustainable={wk['v4_1_uncertainty_study_summary']['strict_harvest_sustainable_status']}"
            )
        return 0

    # Handle explicit V4 / V3 mode flags cleanly (preserving existing V2 default flow)
    v4_modes = any([args.v4_verify, args.v4_calibrate, args.v4_study])
    v3_modes = any(
        [
            args.compare_schedulers,
            args.optimize,
            args.durability_cycles is not None,
            args.sweep is not None,
            args.v3_study,
        ]
    )
    if v4_modes and not v3_modes:
        from dataclasses import replace as _dc_replace_v4
        import csv as _csv

        out_dir = Path(args.v3_output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        v4_out: dict = {}
        eff_p4 = _dc_replace_v4(profile, random_seed=args.seed, bypass_to_sense=True)

        if args.v4_verify:
            ver = verify_abstract_runtime_contracts()
            v4_out["formal_verification"] = ver
            if not args.json:
                print(
                    f"[V4 Verifier] Z3 Executed={ver['z3_smt_executed']} | "
                    f"Proved={len(ver['proved_in_abstract_model'])} | AllPassed={ver['all_abstract_proofs_passed']}"
                )

        if args.v4_calibrate or args.v4_study:
            study4 = run_v4_integrated_study(
                eff_p4,
                calibration_kind=args.v4_cal_kind,
                target_wearable_avg_mw=args.v4_target_mw,
                faults=faults,
                offload_mode=args.offload,
                seed=args.seed,
            )
            if args.v4_study:
                v4_out["v4_study"] = study4
                s4_path = out_dir / "v4_integrated_study.json"
                s4_path.write_text(json.dumps(study4, indent=2, allow_nan=False), encoding="utf-8")
                # Also export compact CSV comparing 4-way schedulers
                csv4_path = out_dir / "v4_scheduler_comparison.csv"
                s4_cmp = study4["scheduler_four_way_60s"]
                with csv4_path.open("w", newline="", encoding="utf-8") as fh:
                    writer = _csv.DictWriter(
                        fh,
                        fieldnames=[
                            "policy",
                            "tasks_arrived",
                            "tasks_completed",
                            "deadlines_met",
                            "tasks_shed",
                            "tasks_interrupted",
                            "brownout_count",
                            "useful_energy_mj",
                            "priority_weighted_useful_work_mj",
                            "wasted_interrupted_mj",
                        ],
                    )
                    writer.writeheader()
                    for pol_key, m_dict in (
                        ("fixed_periodic", s4_cmp["fixed_periodic"]),
                        ("v3_energy_aware", s4_cmp["v3_energy_aware"]),
                        ("v4_certified", s4_cmp["v4_certified"]["metrics"]),
                    ):
                        writer.writerow(
                            {
                                "policy": pol_key,
                                "tasks_arrived": m_dict["tasks_arrived"],
                                "tasks_completed": m_dict["tasks_completed"],
                                "deadlines_met": m_dict["deadlines_met"],
                                "tasks_shed": m_dict["tasks_shed"],
                                "tasks_interrupted": m_dict["tasks_interrupted"],
                                "brownout_count": m_dict["brownout_count"],
                                "useful_energy_mj": round(m_dict["useful_energy_j"] * 1000.0, 4),
                                "priority_weighted_useful_work_mj": round(
                                    m_dict["priority_weighted_useful_work_j"] * 1000.0, 4
                                ),
                                "wasted_interrupted_mj": round(
                                    m_dict["wasted_interrupted_load_j"] * 1000.0, 4
                                ),
                            }
                        )
                if not args.json:
                    print(f"\n[V4 Central Answer] ({study4['solver_status']}) {study4['central_research_answer']}")
                    for pf in study4["positive_findings"]:
                        print(f"  + {pf}")
                    for nf in study4["negative_findings"]:
                        print(f"  - {nf}")
                    print(f"Saved V4 outputs: {s4_path}, {csv4_path}")
            elif args.v4_calibrate:
                v4_out["calibration"] = {
                    "admissible_set": study4["calibration_admissible_set"],
                    "held_out_validation": study4["held_out_validation"],
                    "prospective_experiments_ranked": study4["prospective_experiments_ranked"],
                }
                if not args.json:
                    adm = study4["calibration_admissible_set"]
                    print(
                        f"[V4 Calibration] Dataset={adm['dataset_id']} | NonIdentifiable={adm['non_identifiable_parameters']} | "
                        f"Rank={adm['effective_rank']}/{adm['total_parameters']} | Top Next Exp={study4['prospective_experiments_ranked'][0]['experiment_id']}"
                    )

            if args.v4_plots or args.plot:
                ds_p, _ = build_synthetic_dataset(kind=args.v4_cal_kind, noise_level=0.04, seed=args.seed)  # type: ignore[arg-type]
                adm_obj = calibrate_parameters(ds_p, seed=args.seed)
                val_obj = validate_on_held_out(ds_p, adm_obj)
                p_cal = plot_v4_identifiability_and_validation(
                    adm_obj, val_obj, output_path=out_dir / "v4_identifiability_and_validation.png"
                )
                sc_d = OptimizationScenario(
                    "dry_fresh_exercise",
                    _dc_replace_v4(eff_p4, humidity_rh=0.42, sweat_level=0.22, wash_cycles=2, flex_cycles=6000),
                    faults,
                    args.offload,
                )
                sc_w = OptimizationScenario(
                    "humid_sweat_aged35",
                    _dc_replace_v4(
                        eff_p4,
                        humidity_rh=max(eff_p4.humidity_rh, 0.88),
                        sweat_level=max(eff_p4.sweat_level, 0.85),
                        wash_cycles=max(eff_p4.wash_cycles, 35),
                        flex_cycles=max(eff_p4.flex_cycles, 105_000),
                    ),
                    faults,
                    args.offload,
                )
                opt_u = optimize_under_admissible_uncertainty(
                    admissible=adm_obj,
                    scenarios=[sc_d, sc_w],
                    workload_tasks=DEFAULT_V4_WORKLOAD,
                    target_wearable_avg_mw=args.v4_target_mw,
                    runtime_eval_duration_s=20.0,
                )
                eval_c = opt_u.recommended_uncertainty_aware or opt_u.matched_full_mesh_uncertainty_eval
                wmw = eval_c.worst_case_wearable_avg_mw if eval_c is not None else args.v4_target_mw
                p_60 = _dc_replace_v4(eff_p4, duration_s=min(60.0, eff_p4.duration_s))
                ivs = adm_obj.parameter_intervals
                t_cap = 0.008
                c_buf = ElectricalBufferConfig(
                    capacitance_f=t_cap,
                    v_max_v=DEFAULT_WEARABLE_BUFFER.v_max_v,
                    v_min_cutoff_v=DEFAULT_WEARABLE_BUFFER.v_min_cutoff_v,
                    esr_ohm=float(ivs["esr_ohm"]["nominal"]),
                    max_discharge_current_ma=DEFAULT_WEARABLE_BUFFER.max_discharge_current_ma,
                    regulator_efficiency=float(ivs["regulator_eff"]["nominal"]),
                    leakage_power_mw=DEFAULT_WEARABLE_BUFFER.leakage_power_mw,
                )
                c_bnds = CertificationBounds(
                    capacitance_lower_f=t_cap * 0.90,
                    capacitance_upper_f=t_cap * 1.10,
                    esr_upper_ohm=float(ivs["esr_ohm"]["max"]) if ivs["esr_ohm"]["max"] is not None else 20.0,
                    reg_eff_lower=float(ivs["regulator_eff"]["min"]) if ivs["regulator_eff"]["min"] is not None else 0.70,
                    leakage_upper_mw=DEFAULT_WEARABLE_BUFFER.leakage_power_mw * 1.25,
                    max_current_lower_ma=DEFAULT_WEARABLE_BUFFER.max_discharge_current_ma * 0.95,
                )
                sc_cmp = compare_v4_schedulers(
                    duration_s=p_60.duration_s,
                    harvest_events=build_wearable_harvest_events(p_60, (wmw * 1e-3) * p_60.duration_s),
                    tasks=DEFAULT_V4_WORKLOAD,
                    buffer_config=c_buf,
                    bounds=c_bnds,
                    initial_buffer_soc=0.21,
                    precharged_already_awake=False,
                    record_traces=False,
                )
                p_std = plot_v4_certified_study(
                    sc_cmp, opt_u, output_path=out_dir / "v4_certified_study.png"
                )
                if not args.json:
                    print(f"Saved V4 plots: {p_cal}, {p_std}")

        if args.json:
            print(json.dumps(v4_out, indent=2, allow_nan=False))
        return 0

    if v3_modes:
        from dataclasses import replace as _dc_replace

        v3_out: dict = {}
        out_dir = Path(args.v3_output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        eff_profile = _dc_replace(profile, random_seed=args.seed)
        wear_profile = _dc_replace(eff_profile, bypass_to_sense=True)

        if args.compare_schedulers:
            base_res = run_simulation(wear_profile, offload_mode=args.offload, faults=faults, dt_s=args.dt)
            s_rep = compare_schedulers_for_profile(
                wear_profile,
                wearable_energy_j=base_res.wearable_rail_energy_j,
                tasks=DEFAULT_EMBEDDED_TASKS,
            )
            v3_out["scheduler_comparison"] = s_rep.to_dict(include_traces=False)
            if args.v3_plots or args.plot:
                p = plot_scheduler_comparison(s_rep, output_path=out_dir / "scheduler_comparison.png")
                if not args.json:
                    print(f"Saved V3 scheduler comparison plot to: {p}")
            if not args.json:
                fx, ad = s_rep.fixed, s_rep.energy_aware
                print(
                    f"[V3 Scheduler] Profile={wear_profile.name} | Arrivals={fx.tasks_arrived}\n"
                    f"  FixedPeriodic : completed={fx.tasks_completed}, dl_met={fx.deadlines_met}, "
                    f"brownouts={fx.brownout_count}, weighted_work={fx.priority_weighted_useful_work_j * 1000:.3f} mJ-w\n"
                    f"  EnergyAware   : completed={ad.tasks_completed}, dl_met={ad.deadlines_met}, "
                    f"shed={ad.tasks_shed}, deferred={ad.tasks_deferred}, brownouts={ad.brownout_count}, "
                    f"weighted_work={ad.priority_weighted_useful_work_j * 1000:.3f} mJ-w\n"
                    f"  Note: {s_rep.adaptive_loses_note}"
                )

        if args.optimize:
            scenarios = build_default_uncertainty_scenarios(
                wear_profile, base_faults=faults, offload_mode=args.offload
            )
            opt_rep = optimize_zone_configuration(
                scenarios=scenarios,
                target_avg_mw=args.target_mw,
                rail_target="wearable_bypass",
            )
            v3_out["optimization"] = opt_rep.to_dict()
            if args.v3_plots or args.plot:
                p = plot_pareto_frontier(opt_rep, output_path=out_dir / "pareto_frontier.png")
                if not args.json:
                    print(f"Saved V3 Pareto frontier plot to: {p}")
            if not args.json:
                rec = opt_rep.recommended_min_config
                print(
                    f"[V3 Optimizer] Evaluated={opt_rep.total_candidates_evaluated}, "
                    f"Feasible={opt_rep.feasible_count}, Pareto={len(opt_rep.pareto_frontier)}\n"
                    f"  Min Config   : {list(rec.zone_ids) if rec else 'INFEASIBLE'} "
                    f"(mass={rec.total_mass_g:.1f} g, topo={rec.routing_topology_label})"
                    if rec
                    else f"[V3 Optimizer] INFEASIBLE across {opt_rep.scenario_names}"
                )

        if args.durability_cycles is not None:
            dur_rep = run_durability_lab(
                profile=wear_profile,
                faults=faults,
                offload_mode=args.offload,
                cycles=args.durability_cycles,
                schedule=UsageStressSchedule(),
            )
            v3_out["durability"] = dur_rep.to_dict(include_snapshots=False)
            if args.v3_plots or args.plot:
                p = plot_durability_curves(dur_rep, output_path=out_dir / "durability_curves.png")
                if not args.json:
                    print(f"Saved V3 durability curves plot to: {p}")
            if not args.json:
                print(
                    f"[V3 Durability] Cycles={dur_rep.cycles} | 1st EOL: {dur_rep.unrepaired.first_eol_component} "
                    f"@ c{dur_rep.unrepaired.first_eol_cycle} | System <70% @ c{dur_rep.unrepaired.system_functional_failure_cycle}\n"
                    f"  Cumulative Useful Energy: Unrepaired={dur_rep.unrepaired.cumulative_useful_energy_j:.2f} J vs "
                    f"Modular Repair={dur_rep.modular_repair.cumulative_useful_energy_j:.2f} J "
                    f"(cost=${dur_rep.modular_repair.total_maintenance_cost_usd:.2f})"
                )

        if args.sweep is not None:
            sw_rep = run_parameter_sweep(
                profile=wear_profile,
                n_designs=args.sweep,
                seed=args.seed,
            )
            c_path, j_path = export_sweep_outputs(
                sw_rep,
                csv_path=out_dir / "sweep_summary.csv",
                json_path=out_dir / "sweep_summary.json",
            )
            v3_out["sweep"] = sw_rep.to_dict()
            if not args.json:
                best = sw_rep.top_designs[0]
                print(
                    f"[V3 Sweep] Backend={sw_rep.backend_executed} (GPU={sw_rep.gpu_executed}) | "
                    f"Evals={sw_rep.total_evaluations} in {sw_rep.wall_clock_s:.4f} s ({sw_rep.throughput_evals_per_s:.0f} evals/s)\n"
                    f"  Scalar Validation: max_abs={sw_rep.scalar_validation.max_abs_discrepancy_j:.3e} J (passed={sw_rep.scalar_validation.passed})\n"
                    f"  Top Design #1: p10_ETW={best.p10_e_to_weight_mj_per_g:.2f} mJ/g, "
                    f"lower_tail_feas={best.lower_tail_feasibility_rate*100:.1f}%, weight={best.placement_weight_g:.1f} g\n"
                    f"  Saved sweep CSV/JSON: {c_path}, {j_path}"
                )

        if args.v3_study:
            cyc = args.durability_cycles if args.durability_cycles is not None else 60
            nd = args.sweep if args.sweep is not None else 1000
            study = run_v3_integrated_study(
                wear_profile,
                faults=faults,
                offload_mode=args.offload,
                wearable_target_avg_mw=args.target_mw,
                durability_cycles=cyc,
                sweep_designs=nd,
                seed=args.seed,
            )
            v3_out["v3_integrated_study"] = study
            study_path = out_dir / "v3_integrated_study.json"
            study_path.write_text(json.dumps(study, indent=2, allow_nan=False), encoding="utf-8")
            if not args.json:
                print(f"\n[V3 Central Answer] {study['central_research_answer']}")
                for pf in study["positive_findings"]:
                    print(f"  + {pf}")
                for nf in study["negative_findings"]:
                    print(f"  - {nf}")
                print(f"Saved V3 integrated study JSON to: {study_path}")

        if args.json:
            print(json.dumps(v3_out, indent=2, allow_nan=False))
        return 0

    result = run_simulation(
        profile=profile,
        offload_mode=args.offload,
        faults=faults,
        ac_output=args.ac_output,
        dt_s=args.dt,
    )

    if args.plot:
        saved = plot_energy_waterfall(result, output_path=args.plot_path)
        if not args.json:
            print(f"Saved energy waterfall plot to: {saved}")

    if args.export_csv:
        csv_path = export_pulse_results_csv(result.pulse_qualification, args.export_csv)
        if not args.json:
            print(f"Saved pulse qualification CSV to: {csv_path}")

    if args.pulse_plot or args.export_trace_csv:
        targets_by_name = {t.name: t for t in DEFAULT_LOAD_TARGETS}
        if args.pulse_target not in targets_by_name:
            raise ValueError(
                f"Unknown pulse target '{args.pulse_target}'. Available: {sorted(targets_by_name)}"
            )
        tgt = targets_by_name[args.pulse_target]
        if tgt.rail == "wearable":
            events = build_wearable_harvest_events(result.profile, result.wearable_rail_energy_j)
            tot_dur = result.duration_s
            win_range = (0.0, result.duration_s)
        else:
            events = build_board_offload_events(
                exercise_duration_s=result.duration_s,
                offload_duration_s=result.offload_duration_s,
                board_regulated_energy_j=result.board_rail_energy_j,
            )
            tot_dur = result.duration_s + result.offload_duration_s
            win_range = (result.duration_s, tot_dur)
        prep, trace = simulate_pulse_resolved_events(
            target=tgt,
            duration_s=tot_dur,
            harvest_events=events,
            buffer_config=default_buffer_for_rail(tgt.rail),
            initial_buffer_soc=0.0,
            active_window_s_range=win_range,
            record_trace=True,
        )
        assert trace is not None
        if args.pulse_plot:
            p_path = plot_pulse_timeline(
                prep,
                trace,
                tgt,
                output_path=args.pulse_plot_path,
                title_prefix=f"Profile: {result.profile.name}",
            )
            if not args.json:
                print(f"Saved pulse qualification plot to: {p_path}")
        if args.export_trace_csv:
            t_path = export_pulse_trace_csv(trace, args.export_trace_csv)
            if not args.json:
                print(f"Saved pulse trace CSV to: {t_path}")

    if args.json:
        print(json.dumps(result.to_dict(), indent=2, allow_nan=False))
    else:
        print(format_simulation_report(result))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
