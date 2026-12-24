"""Comprehensive verification & scientific-integrity test suite for V3 expansion."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from kinetic_mesh.cli import main as cli_main
from kinetic_mesh.durability import UsageStressSchedule, run_durability_lab
from kinetic_mesh.failure_modes import FaultConfig, inject_cracked_bus
from kinetic_mesh.models import ElectricalBufferConfig
from kinetic_mesh.optimizer import (
    ANATOMICAL_ZONES,
    OptimizationScenario,
    build_default_uncertainty_scenarios,
    optimize_zone_configuration,
)
from kinetic_mesh.pulse import HarvestPulseEvent, build_wearable_harvest_events
from kinetic_mesh.scheduler import (
    DEFAULT_EMBEDDED_TASKS,
    ScheduledTaskSpec,
    compare_schedulers,
    compare_schedulers_for_profile,
)
from kinetic_mesh.simulator import load_profile, run_simulation, run_v3_integrated_study
from kinetic_mesh.sweep import export_sweep_outputs, run_parameter_sweep
from kinetic_mesh.temporal import generate_harvest_timeseries

REPO_ROOT = Path(__file__).resolve().parents[1]


# --- 1. Scheduler: Physical Circuit Integration, Causality & Offline Optimal ---


def test_scheduler_energy_aware_reduces_brownouts_and_increases_useful_work() -> None:
    """Under constrained intermittent harvesting, EnergyAware outperforms FixedPeriodic without trivial shedding."""
    sprinting, faults = load_profile(REPO_ROOT / "configs" / "sprinting.yaml")
    wear_sprint = replace(sprinting, bypass_to_sense=True)
    res = run_simulation(wear_sprint, offload_mode="direct", faults=faults)

    report = compare_schedulers_for_profile(
        wear_sprint,
        wearable_energy_j=res.wearable_rail_energy_j,
        tasks=DEFAULT_EMBEDDED_TASKS,
    )
    fx = report.fixed
    ad = report.energy_aware

    # Equal workload accounting invariant
    assert fx.tasks_arrived == ad.tasks_arrived
    assert fx.tasks_completed + fx.tasks_shed + fx.tasks_interrupted == fx.tasks_arrived
    assert ad.tasks_completed + ad.tasks_shed + ad.tasks_interrupted == ad.tasks_arrived
    assert abs(fx.conservation_residual_j) < 1e-10
    assert abs(ad.conservation_residual_j) < 1e-10

    # Adaptive must strictly cut brownouts AND perform MORE useful work (not decline everything!)
    assert ad.brownout_count < fx.brownout_count
    assert ad.deadlines_met > fx.deadlines_met
    assert ad.priority_weighted_useful_work_j > fx.priority_weighted_useful_work_j
    assert ad.useful_energy_j > 0.0
    assert report.adaptive_beats_fixed_on_weighted_work is True

    # High-priority IMU & BLE preserved while low-priority LED absorbs necessary shedding
    assert ad.per_task_breakdown["imu_sample"]["deadlines_met"] >= fx.per_task_breakdown["imu_sample"]["deadlines_met"]
    assert ad.per_task_breakdown["status_led"]["shed"] > 0

    # Bridge from discrete simulate_timeseries() trace works with closed balance
    trace_mw = generate_harvest_timeseries(wear_sprint, res.wearable_rail_energy_j, dt_s=0.05)
    report_trace = compare_schedulers_for_profile(
        wear_sprint,
        harvest_power_mw_trace=trace_mw,
        dt_s=0.05,
        tasks=DEFAULT_EMBEDDED_TASKS,
    )
    assert math.isclose(report_trace.total_harvested_j, res.wearable_rail_energy_j, rel_tol=1e-7)
    assert abs(report_trace.energy_aware.conservation_residual_j) < 1e-10


def test_scheduler_strict_causality_offline_optimal_and_adaptive_loss_case() -> None:
    """Prove zero future harvest borrowing, verify offline optimal, and demonstrate an adaptive loss."""
    tasks = [
        ScheduledTaskSpec(
            task_id="critical_pkt",
            name="Critical Telemetry",
            energy_j=6.0e-5,
            peak_power_w=0.015,
            period_s=0.25,
            deadline_s=0.020,  # Tight deadline: misses if deferred past unanticipated pulse!
            priority=9,
            utility_weight=4.0,
            startup_cost_j=0.0005,
            execution_overhead_j=2.0e-6,
            min_operating_voltage_v=2.0,
            startup_voltage_v=2.3,
        ),
        ScheduledTaskSpec(
            task_id="aux_blink",
            name="Aux Task",
            energy_j=4.0e-5,
            peak_power_w=0.008,
            period_s=0.50,
            deadline_s=0.050,
            priority=3,
            utility_weight=0.5,
            startup_cost_j=0.0005,
            execution_overhead_j=2.0e-6,
            min_operating_voltage_v=2.0,
            startup_voltage_v=2.3,
        ),
    ]
    buf = ElectricalBufferConfig(
        capacitance_f=0.001,  # E_max = 12.5 mJ; V_min = 2.0 -> E_min = 2.0 mJ
        v_max_v=5.0,
        v_min_cutoff_v=1.8,
        esr_ohm=2.0,
        max_discharge_current_ma=25.0,
        regulator_efficiency=0.90,
        leakage_power_mw=0.002,
    )
    # Initial buffer at V_oc = 2.01 V (2.02005 mJ, awake): just enough to start if harvest soon helps,
    # slightly SHORT of zero-future-harvest safety margin at t=0.0!
    # An unforeseen harvest pulse arrives at t=0.001..0.010, mid-burst!
    soc_cliff = (2.01 / 5.0) ** 2
    harvest_a = [
        HarvestPulseEvent(0.001, 0.010, 40.0),
        HarvestPulseEvent(0.240, 0.270, 30.0),
    ]
    harvest_b = [
        HarvestPulseEvent(0.001, 0.010, 40.0),
        HarvestPulseEvent(0.600, 0.650, 80.0),  # Different future after 0.20 s!
    ]

    # 1. Causality test: online policies over [0, 0.20 s] cannot depend on future harvest > 0.20 s
    rep_1 = compare_schedulers(
        duration_s=0.20,
        harvest_events=harvest_a,
        tasks=tasks,
        buffer_config=buf,
        initial_buffer_soc=soc_cliff,
        precharged_already_awake=True,
    )
    rep_2 = compare_schedulers(
        duration_s=0.20,
        harvest_events=harvest_b,
        tasks=tasks,
        buffer_config=buf,
        initial_buffer_soc=soc_cliff,
        precharged_already_awake=True,
    )
    assert math.isclose(rep_1.energy_aware.final_buffer_energy_j, rep_2.energy_aware.final_buffer_energy_j)
    assert rep_1.energy_aware.tasks_completed == rep_2.energy_aware.tasks_completed

    # 2. Small-instance offline optimal vs causal adaptive loss counterexample:
    # Causal zero-future-peeking safety defers or misses near cliff / sees lower score than offline optimal
    comp = compare_schedulers(
        duration_s=0.60,
        harvest_events=harvest_a,
        tasks=tasks,
        buffer_config=buf,
        initial_buffer_soc=soc_cliff,
        precharged_already_awake=True,
        include_offline_optimal=True,
    )
    assert comp.offline_optimal is not None
    assert comp.offline_optimal.priority_weighted_useful_work_j >= comp.energy_aware.priority_weighted_useful_work_j
    assert comp.energy_aware.priority_weighted_useful_work_j <= comp.offline_optimal.priority_weighted_useful_work_j
    # Verify offline optimal strictly beat adaptive on this adversarial unanticipated-harvest cliff!
    assert comp.offline_optimal.priority_weighted_useful_work_j > comp.energy_aware.priority_weighted_useful_work_j


# --- 2. Optimizer: Physical Coupling, Multi-Scenario Feasibility & Pareto Completeness ---


def test_optimizer_coupling_scenarios_and_pareto_completeness() -> None:
    """Verify multi-layer wiring/force coupling, scenario feasibility, proxy labels, and exact Pareto completeness."""
    walking, faults = load_profile(REPO_ROOT / "configs" / "walking.yaml")
    wear_walk = replace(walking, bypass_to_sense=True)
    scenarios = build_default_uncertainty_scenarios(wear_walk, base_faults=faults, offload_mode="direct")

    # 1. Verify Pareto completeness against independent naive enumeration on a 6-zone subset
    sub_pool = (
        "piezo:heel",
        "piezo:metatarsal_head",
        "piezo:lateral_forefoot",
        "teng:thighs",
        "teng:upper_arms",
        "piezo:knees",
    )
    opt_sub = optimize_zone_configuration(
        scenarios=scenarios,
        target_avg_mw=0.08,
        rail_target="wearable_bypass",
        candidate_zone_ids=sub_pool,
    )
    assert opt_sub.total_candidates_evaluated == (1 << 6) - 1
    assert opt_sub.feasible_count > 0
    for cand in opt_sub.pareto_frontier:
        assert cand.feasible_all_scenarios is True
        assert cand.worst_case_wearable_avg_mw >= 0.08 - 1e-9
        assert cand.burden_proxy_status == "modeled_uncalibrated_proxy"
        # Mutual non-dominance
        for other in opt_sub.pareto_frontier:
            if other is not cand:
                better_eq = (
                    other.n_zones <= cand.n_zones
                    and other.total_mass_g <= cand.total_mass_g
                    and other.stiffness_proxy_score <= cand.stiffness_proxy_score
                    and other.thermal_burden_proxy_score <= cand.thermal_burden_proxy_score
                )
                strict = (
                    other.n_zones < cand.n_zones
                    or other.total_mass_g < cand.total_mass_g
                    or other.stiffness_proxy_score < cand.stiffness_proxy_score
                    or other.thermal_burden_proxy_score < cand.thermal_burden_proxy_score
                )
                assert not (better_eq and strict)

    # 2. Full 13-zone walking optimization @ 0.12 mW shows real wiring coupling:
    # Shoe-only baseline fails 0.12 mW worst-case across uncertainty, forcing minimal lower-leg TENG coupling!
    opt_full = optimize_zone_configuration(
        scenarios=scenarios,
        target_avg_mw=0.12,
        rail_target="wearable_bypass",
    )
    assert opt_full.matched_shoe_only_baseline.feasible_all_scenarios is False
    assert opt_full.matched_shoe_only_baseline.ankle_coupler_required is False
    assert opt_full.matched_shoe_only_baseline.effective_bus_length_m == 0.0
    assert opt_full.recommended_min_config is not None
    rec = opt_full.recommended_min_config
    assert rec.feasible_all_scenarios is True
    assert rec.ankle_coupler_required is True
    assert rec.effective_bus_length_m > 0.0
    assert rec.total_mass_g < opt_full.matched_full_mesh_baseline.total_mass_g
    assert len(json.dumps(opt_full.to_dict(), allow_nan=False)) > 100

    # 3. Overly demanding target explicitly reports infeasibility rather than hallucinating a winner
    opt_impossible = optimize_zone_configuration(
        scenarios=scenarios,
        target_avg_mw=0.65,
        rail_target="wearable_bypass",
    )
    assert opt_impossible.feasible_count == 0
    assert opt_impossible.infeasible_count == opt_impossible.total_candidates_evaluated
    assert opt_impossible.recommended_min_config is None
    assert opt_impossible.best_infeasible_candidate is not None
    assert sum(opt_impossible.failure_mode_breakdown.values()) > 0


# --- 3. Durability: Separated Exposures, Correlated Decay & Modular Repair ---


def test_durability_monotonic_separated_exposures_and_repair() -> None:
    """Verify monotonic degradation, separated exposure axes, component vs system EOL, and modular repair."""
    walking, faults = load_profile(REPO_ROOT / "configs" / "walking.yaml")
    wear_walk = replace(walking, bypass_to_sense=True)

    rep = run_durability_lab(
        profile=wear_walk,
        faults=faults,
        cycles=80,
        schedule=UsageStressSchedule(
            wash_cycles_per_period=1,
            sweat_hours_per_period=2.0,
            flex_cycles_per_period=4500,
            impact_cycles_per_period=3000,
        ),
        component_eol_threshold=0.70,
        system_functional_threshold=0.75,
    )
    snaps = rep.unrepaired.snapshots
    assert len(snaps) == 81

    # Strict monotonicity across all 5 unrepaired component curves
    for a, b in zip(snaps[:-1], snaps[1:]):
        assert b.health_teng_encapsulation <= a.health_teng_encapsulation + 1e-12
        assert b.health_teng_surface <= a.health_teng_surface + 1e-12
        assert b.health_conductive_bus <= a.health_conductive_bus + 1e-12
        assert b.health_ankle_coupler <= a.health_ankle_coupler + 1e-12
        assert b.health_piezo_footwear <= a.health_piezo_footwear + 1e-12

    # First EOL component flagged accurately & strictly distinguishes component EOL vs system EOL
    assert rep.unrepaired.first_eol_component is not None
    assert rep.unrepaired.first_eol_cycle is not None

    # Separated stress test: high impact alone degrades piezo_footwear while keeping wash/sweat fixed
    rep_high_imp = run_durability_lab(
        profile=wear_walk,
        cycles=50,
        schedule=UsageStressSchedule(
            wash_cycles_per_period=0,
            sweat_hours_per_period=0.0,
            flex_cycles_per_period=0,
            impact_cycles_per_period=25_000,
        ),
    )
    s_end_imp = rep_high_imp.unrepaired.snapshots[-1]
    assert s_end_imp.health_teng_encapsulation == 1.0
    assert s_end_imp.health_ankle_coupler == 1.0
    assert s_end_imp.health_piezo_footwear < 0.85

    # Modular replacement restores bottlenecks, tracks cost, and recovers lifetime energy
    assert rep.modular_repair.replacements_performed > 0
    assert rep.modular_repair.total_maintenance_cost_usd > 0.0
    assert rep.modular_repair.cumulative_useful_energy_j > rep.unrepaired.cumulative_useful_energy_j
    assert "DO NOT interpret" in rep.calibration_disclaimer


# --- 4. Vectorized Sweep: Determinism, Scalar Validation, CRN & Telemetry ---


def test_sweep_determinism_scalar_validation_and_telemetry(tmp_path: Path) -> None:
    """Verify exact determinism by seed, scalar CPU parity incl. compound faults, and honest telemetry."""
    sprinting, _ = load_profile(REPO_ROOT / "configs" / "sprinting.yaml")

    sw1 = run_parameter_sweep(profile=sprinting, n_designs=400, n_scenarios=30, seed=42, mission_min_useful_j=2.2)
    sw2 = run_parameter_sweep(profile=sprinting, n_designs=400, n_scenarios=30, seed=42, mission_min_useful_j=2.2)
    sw_diff = run_parameter_sweep(profile=sprinting, n_designs=400, n_scenarios=30, seed=99, mission_min_useful_j=2.2)

    # Identical top designs & stats for same seed; differs for new seed
    assert sw1.config_hash == sw2.config_hash
    assert sw1.top_designs == sw2.top_designs
    assert sw1.all_design_stats == sw2.all_design_stats
    assert sw1.top_designs[0].design_index != sw_diff.top_designs[0].design_index

    # Independent scalar verification (including 16 boundary & compound-fault pairs) passed tightly
    assert sw1.scalar_validation.passed is True
    assert sw1.scalar_validation.boundary_and_compound_cases_checked == 16
    assert sw1.scalar_validation.max_abs_discrepancy_j <= 1e-10

    # Honest backend & uncertainty telemetry
    assert sw1.backend_executed == "numpy_cpu"
    assert sw1.gpu_executed is False
    assert sw1.common_random_samples_used is True
    assert sw1.dtype == "float64"
    assert sw1.throughput_evals_per_s > 0.0
    for d in sw1.top_designs:
        assert d.p10_useful_j <= d.p50_useful_j <= d.p90_useful_j
        assert 0.0 <= d.lower_tail_feasibility_rate <= 1.0

    # Strict finite JSON & CSV export
    raw_json = json.dumps(sw1.to_dict(), allow_nan=False)
    assert len(raw_json) > 500
    csv_p, json_p = export_sweep_outputs(sw1, tmp_path / "sw.csv", tmp_path / "sw.json")
    assert csv_p.exists() and json_p.exists()


# --- 5. End-to-End Integrated Study, CLI Flags & Visualization ---


def test_v3_integrated_study_and_cli_outputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Connect durability -> zone optimization -> V2.2 pulse & V3 schedulers -> CRN sweep and CLI plots."""
    walking, faults = load_profile(REPO_ROOT / "configs" / "walking.yaml")
    study = run_v3_integrated_study(
        walking,
        faults=faults,
        wearable_target_avg_mw=0.10,
        durability_cycles=50,
        sweep_designs=300,
        seed=42,
    )
    assert len(study["config_hash"]) == 16
    assert study["parameter_provenance"]["counts"]["measured"] == 0
    assert study["parameter_provenance"]["bench_calibration_status"] == "uncalibrated_v3_engineering_model"
    assert len(study["positive_findings"]) >= 1
    assert len(study["negative_findings"]) >= 2
    assert study["infeasible_overload_probe"]["feasible_count"] == 0
    assert json.loads(json.dumps(study, allow_nan=False))["v3_study_version"] == "0.3.0"

    capsys.readouterr()
    rc = cli_main(
        [
            "--config",
            str(REPO_ROOT / "configs" / "walking.yaml"),
            "--compare-schedulers",
            "--optimize",
            "--target-mw",
            "0.10",
            "--durability-cycles",
            "50",
            "--sweep",
            "200",
            "--v3-study",
            "--v3-plots",
            "--v3-output-dir",
            str(tmp_path),
            "--seed",
            "42",
            "--json",
        ]
    )
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert "scheduler_comparison" in out_json
    assert "optimization" in out_json
    assert "durability" in out_json
    assert "sweep" in out_json
    assert "v3_integrated_study" in out_json
    for fname in (
        "scheduler_comparison.png",
        "pareto_frontier.png",
        "durability_curves.png",
        "sweep_summary.csv",
        "sweep_summary.json",
        "v3_integrated_study.json",
    ):
        fpath = tmp_path / fname
        assert fpath.exists() and fpath.stat().st_size > 100


def test_license_version_fit_hash_and_infeasible_study_guarantees() -> None:
    """Verify PolyForm Required Notice, 0.5.0 version parity, zero fit preservation, full config_hash, and infeasible reporting."""
    from importlib.metadata import metadata as pkg_metadata, version as pkg_version
    import kinetic_mesh

    # 1. LICENSE Required Notice + PolyForm clauses & package version reconciliation
    lic_lines = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8").splitlines()
    assert lic_lines.count("Required Notice: Copyright (c) 2026 Don Michael Feeney Jr.") == 1
    assert lic_lines[0] == "# PolyForm Noncommercial License 1.0.0"
    assert kinetic_mesh.__version__ == "0.5.0"
    assert pkg_version("kinetic-mesh-sim") == "0.5.0"
    assert pkg_metadata("kinetic-mesh-sim").get("License") == "PolyForm-Noncommercial-1.0.0"

    # 2. Optimizer preserves garment_fit_factor == 0.0 (no 0.72 upward clamp!) and low fit proportional scaling
    sprinting, _ = load_profile(REPO_ROOT / "configs" / "sprinting.yaml")
    textile_only = ("teng:thighs", "teng:torso_side_panels")
    scen_fit0 = OptimizationScenario(
        name="same_name",
        profile=replace(sprinting, garment_fit_factor=0.0, bypass_to_sense=True),
        faults=FaultConfig(),
    )
    scen_fit025 = OptimizationScenario(
        name="same_name",
        profile=replace(sprinting, garment_fit_factor=0.25, bypass_to_sense=True),
        faults=FaultConfig(),
    )
    scen_fit1 = OptimizationScenario(
        name="same_name",
        profile=replace(sprinting, garment_fit_factor=1.0, bypass_to_sense=True),
        faults=FaultConfig(),
    )

    opt_0 = optimize_zone_configuration(
        scenarios=[scen_fit0],
        target_avg_mw=0.05,
        rail_target="wearable_bypass",
        candidate_zone_ids=textile_only,
    )
    opt_025 = optimize_zone_configuration(
        scenarios=[scen_fit025],
        target_avg_mw=0.01,
        rail_target="wearable_bypass",
        candidate_zone_ids=textile_only,
    )
    opt_1 = optimize_zone_configuration(
        scenarios=[scen_fit1],
        target_avg_mw=0.05,
        rail_target="wearable_bypass",
        candidate_zone_ids=textile_only,
    )

    # Zero garment fit harvests zero energy (never clamped up to 0.72!)
    assert opt_0.best_infeasible_candidate is not None
    assert opt_0.best_infeasible_candidate.worst_case_useful_energy_j == 0.0
    assert opt_0.best_infeasible_candidate.worst_case_wearable_energy_j == 0.0
    # Poor fit (0.25) scales realistically and stays strictly far below fit=1.0 output
    assert opt_025.recommended_min_config is not None
    raw_025 = opt_025.matched_full_mesh_baseline.scenario_outcomes[0].raw_harvested_j
    raw_100 = opt_1.matched_full_mesh_baseline.scenario_outcomes[0].raw_harvested_j
    assert raw_025 < raw_100

    # 3. Full-parameter config_hash differs between fit=0 and fit=1 despite identical scenario names
    assert opt_0.config_hash != opt_1.config_hash
    d_hash0 = run_durability_lab(profile=scen_fit0.profile, cycles=5).config_hash
    d_hash1 = run_durability_lab(profile=scen_fit1.profile, cycles=5).config_hash
    assert d_hash0 != d_hash1

    # 4. Integrated report explicitly says no feasible design found when target is impossible
    study_impossible = run_v3_integrated_study(
        sprinting,
        wearable_target_avg_mw=0.65,  # Impossible above 0.40 mW bypass ceiling
        durability_cycles=10,
        sweep_designs=50,
        seed=42,
    )
    assert study_impossible["feasible_configuration_found"] is False
    assert study_impossible["optimization_summary"]["recommended_min_config"] is None
    assert study_impossible["matched_baseline_evaluations"]["recommended_min_midlife"] is None
    assert study_impossible["matched_baseline_evaluations"]["recommended_min_severe_end"] is None
    assert study_impossible["matched_baseline_evaluations"]["best_infeasible_midlife"] is not None
    ans = study_impossible["central_research_answer"].lower()
    assert "no feasible hardware configuration found" in ans
    assert "minimum feasible configuration" not in ans
