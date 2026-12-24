"""Comprehensive V4 regression, invariance, mutation, and qualification test suite."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from kinetic_mesh import (
    DEFAULT_V4_WORKLOAD,
    CalibrationDataError,
    CertificateValidationError,
    CertificationBounds,
    DatasetProvenance,
    ExperimentalDataset,
    OptimizationScenario,
    ScheduledTaskSpec,
    build_synthetic_dataset,
    calibrate_parameters,
    certify_admission,
    compare_equal_avg_power_burst_schedules,
    compare_v4_schedulers,
    execute_certified_job,
    load_and_recover_kernel,
    load_profile,
    optimize_under_admissible_uncertainty,
    plot_v4_identifiability_and_validation,
    rank_prospective_experiments,
    revalidate_and_authorize,
    run_certified_runtime,
    run_v4_integrated_study,
    save_kernel_journal,
    simulate_power_failure_and_recover,
    validate_on_held_out,
    verify_abstract_runtime_contracts,
)
from kinetic_mesh.calibration import SCHEMA_VERSION, HarvesterPulseRecord, StoragePmicObservationRecord
from kinetic_mesh.certified_runtime import RuntimeKernelState, TaskCheckpoint, _conservative_demand_eval, _harvest_power_at_slices
from kinetic_mesh.models import DEFAULT_WEARABLE_BUFFER, ElectricalBufferConfig
from kinetic_mesh.provenance import build_provenance_report
from kinetic_mesh.pulse import HarvestPulseEvent, build_wearable_harvest_events
from kinetic_mesh.scheduler import _CircuitExecutor, _JobArrival


def _make_runtime_kernel(
    *,
    capacitance_f: float = 0.02,
    initial_soc: float = 0.45,
    esr_ohm: float = 1.5,
    bounds: CertificationBounds | None = None,
    harvest_slices: list[tuple[float, float, float]] | None = None,
    precharged_already_awake: bool = True,
) -> RuntimeKernelState:
    buf = ElectricalBufferConfig(
        capacitance_f=capacitance_f,
        v_max_v=5.0,
        v_min_cutoff_v=1.8,
        esr_ohm=esr_ohm,
        max_discharge_current_ma=40.0,
        regulator_efficiency=0.86,
        leakage_power_mw=0.012,
    )
    active_bounds = bounds or CertificationBounds.from_buffer(buf)
    slices = harvest_slices or [(0.0, 2.0, 0.0)]
    ex = _CircuitExecutor(
        buf=buf,
        initial_buffer_soc=initial_soc,
        harvest_slices=slices,
        precharged_already_awake=precharged_already_awake,
        base_v_min_v=2.0,
        base_v_start_v=2.3,
        base_startup_cost_j=0.0005,
        idle_power_w=0.0,
        record_trace=False,
    )
    return RuntimeKernelState(executor=ex, bounds=active_bounds)


def _sample_job(
    *,
    job_id: int = 1,
    arrival_s: float = 0.0,
    priority: int = 8,
    energy_j: float = 6.0e-5,
    peak_power_w: float = 0.015,
    deadline_s: float = 0.15,
    category: str = "wireless",
) -> _JobArrival:
    spec = ScheduledTaskSpec(
        task_id=f"task_{category}_{job_id}",
        name=f"Task {category}",
        energy_j=energy_j,
        peak_power_w=peak_power_w,
        period_s=1.0,
        deadline_s=deadline_s,
        priority=priority,
        utility_weight=3.0,
        startup_cost_j=0.0005,
        execution_overhead_j=2.0e-6,
        min_operating_voltage_v=2.0,
        startup_voltage_v=2.3,
        category=category,  # type: ignore[arg-type]
    )
    return _JobArrival(
        job_id=job_id,
        spec=spec,
        arrival_s=arrival_s,
        abs_deadline_s=arrival_s + deadline_s,
    )


# ---------------------------------------------------------------------------
# 1. V4 Certified Energy-Aware Runtime Kernel & Formal Proofs
# ---------------------------------------------------------------------------


def test_v4_admission_decisions_and_insufficient_evidence_fail_closed() -> None:
    """Verify explicit ALLOW, DEFER, SHED, and INSUFFICIENT_EVIDENCE decisions with machine-readable certs."""
    # ALLOW under healthy charge
    k_ok = _make_runtime_kernel(initial_soc=0.50)
    j_ok = _sample_job(job_id=1, deadline_s=0.10)
    cert_ok = certify_admission(k_ok, j_ok)
    assert cert_ok.decision == "ALLOW"
    assert cert_ok.state_version == k_ok.state_version
    assert cert_ok.reserved_energy_j > j_ok.spec.energy_j
    assert "PASS_ALL_CERTIFIED_GUARDS" in cert_ok.reason_codes

    # DEFER under empty capacitor while slack still remains
    k_low = _make_runtime_kernel(initial_soc=0.05)
    j_slack = _sample_job(job_id=2, arrival_s=0.0, deadline_s=0.20)
    cert_def = certify_admission(k_low, j_slack)
    assert cert_def.decision == "DEFER"
    assert cert_def.reserved_energy_j == 0.0
    assert len(cert_def.binding_constraints) > 0

    # SHED when empty capacitor and zero remaining slack (at latest_start_s)
    j_tight = _sample_job(job_id=3, arrival_s=0.0, deadline_s=j_slack.spec.task_duration_s)
    cert_shed = certify_admission(k_low, j_tight)
    assert cert_shed.decision == "SHED"

    # INSUFFICIENT_EVIDENCE when any required bound is missing (None)
    incomplete_bounds = CertificationBounds(
        capacitance_lower_f=0.018,
        capacitance_upper_f=0.022,
        esr_upper_ohm=None,
        reg_eff_lower=0.82,
        leakage_upper_mw=0.015,
        max_current_lower_ma=35.0,
    )
    k_missing = _make_runtime_kernel(initial_soc=0.50, bounds=incomplete_bounds)
    cert_ins = certify_admission(k_missing, j_ok)
    assert cert_ins.decision == "INSUFFICIENT_EVIDENCE"
    assert not cert_ins.evidence_complete
    assert any("ERR_MISSING_EVIDENCE:esr_upper_ohm" in rc for rc in cert_ins.reason_codes)


def test_v4_certificate_binding_staleness_replay_and_reservation_guards() -> None:
    """Reject stale versions, replayed IDs, expired TTL, wrong task/job binding, and double locks."""
    k = _make_runtime_kernel(initial_soc=0.50)
    job = _sample_job(job_id=10)
    cert = certify_admission(k, job)
    assert cert.decision == "ALLOW"

    # Wrong task/job binding
    other_job = _sample_job(job_id=99)
    with pytest.raises(CertificateValidationError, match="ERR_TASK_BINDING_MISMATCH"):
        revalidate_and_authorize(k, cert, other_job)

    # Expired TTL
    k.time_s = cert.valid_until_s + 0.01
    with pytest.raises(CertificateValidationError, match="ERR_EXPIRED_CERTIFICATE"):
        revalidate_and_authorize(k, cert, job)
    k.time_s = 0.0

    # Stale state_version
    k.bump_version()
    with pytest.raises(CertificateValidationError, match="ERR_STALE_STATE_VERSION"):
        revalidate_and_authorize(k, cert, job)

    # Fresh certificate executes once, then replay MUST fail cleanly
    cert_fresh = certify_admission(k, job)
    ok, _, _ = execute_certified_job(k, cert_fresh, job)
    assert ok
    # Replaying same consumed certificate fails even before state check or duplicate check
    with pytest.raises(CertificateValidationError, match="ERR_DUPLICATE_CERTIFICATE"):
        revalidate_and_authorize(k, cert_fresh, job)

    # Duplicate active reservation check (mocking state version still rejected as forged certificate!)
    k2 = _make_runtime_kernel(initial_soc=0.50)
    job_a = _sample_job(job_id=20)
    job_b = _sample_job(job_id=21)
    cert_a = certify_admission(k2, job_a)
    cert_b = certify_admission(k2, job_b)
    revalidate_and_authorize(k2, cert_a, job_a)
    # Tampering cert_b state_version fails authority digest check; raw cert_b fails stale version
    with pytest.raises(CertificateValidationError, match="ERR_STALE_STATE_VERSION"):
        revalidate_and_authorize(k2, cert_b, job_b)
    cert_b_spoof = replace(cert_b, state_version=k2.state_version)
    with pytest.raises(CertificateValidationError, match="ERR_FORGED_OR_TAMPERED_CERTIFICATE"):
        revalidate_and_authorize(k2, cert_b_spoof, job_b)
    # True active reservation contention tested via valid cert re-issued after lock while kernel stays reserved
    k2.active_reservation_j = 0.001
    cert_b_valid_ver = certify_admission(k2, job_b)
    assert cert_b_valid_ver.decision in ("DEFER", "SHED")
    with pytest.raises(CertificateValidationError):
        revalidate_and_authorize(k2, cert_b_valid_ver, job_b)


def test_v4_shared_buffer_causality_overhead_and_power_failure_recovery() -> None:
    """Verify causal zero-future-credit, shared-category accounting, overhead deduction, and crash recovery."""
    # 1. Causality: HUGE future harvest at t=1.8s MUST NOT credit admission at t=0.0s!
    future_events = [
        HarvestPulseEvent(start_s=1.80, end_s=1.85, power_mw=500.0),
    ]
    rep_future = run_certified_runtime(
        tasks=[_sample_job(job_id=1, arrival_s=0.0, deadline_s=0.05).spec],
        duration_s=2.0,
        harvest_events=future_events,
        initial_buffer_soc=0.0,  # Empty at t=0
        record_trace=False,
    )
    assert rep_future.metrics.tasks_completed == 0
    assert rep_future.metrics.brownout_count == 0
    assert rep_future.certificate_counts["ALLOW"] == 0

    # 2. Shared-category buffer conservation + scheduler overhead across 5 categories
    rep_shared = run_certified_runtime(
        tasks=DEFAULT_V4_WORKLOAD,
        duration_s=5.0,
        harvest_events=[HarvestPulseEvent(start_s=0.2, end_s=4.8, power_mw=2.0)],
        initial_buffer_soc=0.45,
        record_trace=True,
    )
    assert rep_shared.scheduler_overhead_j > 0.0
    assert abs(rep_shared.metrics.conservation_residual_j) < 1e-10
    assert set(rep_shared.useful_by_category_j.keys()) == {"sensing", "inference", "wireless", "logging", "indicator"}
    assert sum(rep_shared.useful_by_category_j.values()) > 0.0

    # 3. Simulated power failure checkpoints & reconciliation (interrupted task never marked completed!)
    k_crash = _make_runtime_kernel(initial_soc=0.40)
    j_crash = _sample_job(job_id=55)
    c_crash = certify_admission(k_crash, j_crash)
    revalidate_and_authorize(k_crash, c_crash, j_crash)
    k_crash.checkpoints[j_crash.job_id] = k_crash.checkpoints.get(j_crash.job_id) or TaskCheckpoint(
        job_id=j_crash.job_id,
        task_id=j_crash.spec.task_id,
        category=j_crash.spec.category,
        last_status="executing",
    )
    k_crash.checkpoints[j_crash.job_id].last_status = "executing"
    rec = simulate_power_failure_and_recover(
        k_crash,
        crash_time_s=0.10,
        lost_in_flight_energy_j=0.002,
        recovery_delay_s=0.02,
    )
    assert k_crash.mode == "degraded_brownout_recovery"
    assert k_crash.active_reservation_j == 0.0
    assert j_crash.job_id in rec["incomplete_jobs_not_falsely_completed"]
    assert k_crash.checkpoints[j_crash.job_id].last_status == "recovered_after_power_loss"
    assert not k_crash.checkpoints[j_crash.job_id].completed
    assert abs(rec["conservation_residual_j"]) < 1e-10


def test_v4_four_way_comparison_and_formal_abstract_proofs() -> None:
    """Verify formal Z3/exhaustive proofs + conservative admission tradeoff against offline/V3 baselines."""
    proofs = verify_abstract_runtime_contracts()
    assert proofs["z3_smt_executed"] is True
    assert proofs["all_abstract_proofs_passed"] is True
    assert len(proofs["proved_in_abstract_model"]) >= 5
    assert len(proofs["tested_in_implementation"]) >= 4

    # Transient 8 mF regime matching physical uncertainty margins
    prof_w, _ = load_profile("configs/walking.yaml")
    ev15 = build_wearable_harvest_events(replace(prof_w, duration_s=1.5), 0.1355e-3 * 1.5)
    t_buf = ElectricalBufferConfig(
        capacitance_f=0.008,
        v_max_v=5.0,
        v_min_cutoff_v=1.8,
        esr_ohm=2.66,
        max_discharge_current_ma=40.0,
        regulator_efficiency=0.86,
        leakage_power_mw=0.012,
    )
    t_bounds = CertificationBounds(
        capacitance_lower_f=0.0072,
        capacitance_upper_f=0.0088,
        esr_upper_ohm=20.0,
        reg_eff_lower=0.84,
        leakage_upper_mw=0.015,
        max_current_lower_ma=38.0,
    )
    cmp_res = compare_v4_schedulers(
        duration_s=1.5,
        harvest_events=ev15,
        tasks=DEFAULT_V4_WORKLOAD[:3],
        buffer_config=t_buf,
        bounds=t_bounds,
        initial_buffer_soc=0.215,
        precharged_already_awake=False,
        include_offline_bound=True,
        record_traces=False,
    )
    assert cmp_res.offline_optimal_bound is not None
    assert cmp_res.v4_certified.metrics.brownout_count == 0
    # Conservative admission genuinely sacrifices completions vs nominal/clairvoyant when ESR bound is wide (20 ohm)
    assert cmp_res.v4_certified.metrics.tasks_completed < cmp_res.offline_optimal_bound.tasks_completed
    assert cmp_res.v4_certified.metrics.tasks_completed < cmp_res.v3_energy_aware.tasks_completed


def test_v4_mutation_checks_detect_broken_invariants() -> None:
    """Mutation tests confirming runtime contracts catch reserve/stale mutations rather than masking them."""
    k = _make_runtime_kernel(initial_soc=0.20, capacitance_f=0.008)
    j = _sample_job(job_id=77)
    # Normal reserve keeps marginal charge un-admitted
    cert_strict = certify_admission(k, j)
    assert cert_strict.decision in ("DEFER", "SHED")

    # Mutant 1: disabling reserve floor (reserve_floor_j=-0.01) raises Validation Error / invalid bounds
    bad_bounds = CertificationBounds(
        capacitance_lower_f=0.007,
        capacitance_upper_f=0.009,
        esr_upper_ohm=1.5,
        reg_eff_lower=0.86,
        leakage_upper_mw=0.012,
        max_current_lower_ma=40.0,
        reserve_floor_j=-0.05,
    )
    k_mut = _make_runtime_kernel(initial_soc=0.20, capacitance_f=0.008, bounds=bad_bounds)
    assert certify_admission(k_mut, j).decision == "INSUFFICIENT_EVIDENCE"

    # Mutant 2: stale kernel version & forged version mutation must both raise CertificateValidationError
    k2 = _make_runtime_kernel(initial_soc=0.55)
    c2 = certify_admission(k2, j)
    k2.bump_version()
    with pytest.raises(CertificateValidationError, match="ERR_STALE_STATE_VERSION"):
        revalidate_and_authorize(k2, c2, j)
    c2_mutated_stale = replace(c2, state_version=c2.state_version + 5)
    with pytest.raises(CertificateValidationError, match="ERR_FORGED_OR_TAMPERED_CERTIFICATE"):
        revalidate_and_authorize(k2, c2_mutated_stale, j)


# ---------------------------------------------------------------------------
# 2. V4 Calibration-Aware Inverse Design Engine
# ---------------------------------------------------------------------------


def test_calibration_schema_rejects_contradictory_units_overunity_and_synthetic_as_measured() -> None:
    """Verify strict schema validation rejects contradictory physics, bad units, and mislabeled fixtures."""
    ds_valid, _ = build_synthetic_dataset(kind="rich_multi_stress", noise_level=0.0, seed=7)
    assert ds_valid.provenance.is_synthetic_fixture is True
    assert ds_valid.provenance.data_source_type != "measured_bench"

    # Reject synthetic data labeled as measured_bench
    with pytest.raises(CalibrationDataError, match="CONTRADICTORY_PROVENANCE"):
        DatasetProvenance(
            data_source_type="measured_bench",
            instrument_id="FakeBench",
            calibration_date_iso="2026-07-01",
            operator_or_generator="synthetic_script",
            sampling_rate_hz=1000.0,
            is_synthetic_fixture=True,
        )

    base_h = ds_valid.harvester_records[0]
    # Reject invalid SI unit
    with pytest.raises(CalibrationDataError, match="Invalid SI units"):
        replace(base_h, unit_energy="mJ")

    # Reject over-unity bus delivery > harvested energy
    with pytest.raises(CalibrationDataError, match="Contradictory over-unity bus"):
        replace(base_h, bus_delivered_j=base_h.harvested_teng_j + base_h.harvested_piezo_j + 0.1)

    # Reject non-monotonic timestamps (positive times out of chronological order)
    h_bad_order = list(ds_valid.harvester_records)
    h_bad_order[0] = replace(h_bad_order[0], time_s=25.0)
    h_bad_order[1] = replace(h_bad_order[1], time_s=5.0)
    with pytest.raises(CalibrationDataError, match="Non-monotonic timestamps"):
        ExperimentalDataset(
            schema_version=SCHEMA_VERSION,
            dataset_id="bad_order",
            provenance=ds_valid.provenance,
            harvester_records=h_bad_order,
            storage_pmic_records=ds_valid.storage_pmic_records,
            degradation_records=ds_valid.degradation_records,
        )

    # Reject contradictory storage terminal voltage > open-circuit voltage
    base_s = ds_valid.storage_pmic_records[0]
    with pytest.raises(CalibrationDataError, match="Contradictory storage discharge"):
        StoragePmicObservationRecord(
            record_id="s_bad",
            split="calibration",
            time_s=0.1,
            capacitance_f=0.05,
            v_oc_v=3.0,
            load_power_mw=15.0,
            burst_duration_s=0.004,
            measured_v_term_v=3.5,
            measured_current_ma=5.0,
            measured_reg_efficiency=0.86,
            observed_burst_success=True,
            uncertainty_v=0.01,
            uncertainty_eff=0.01,
        )


def test_calibration_identifiability_heldout_separation_and_experiment_ranking() -> None:
    """Confirm narrow fixture flags non-identifiable parameters, validation stays isolated, and rich narrows bounds."""
    ds_narrow, _ = build_synthetic_dataset(kind="narrow_dry_unidentifiable", noise_level=0.04, seed=42)
    adm_narrow = calibrate_parameters(ds_narrow, seed=42)
    assert len(adm_narrow.non_identifiable_parameters) >= 3
    assert "moisture_coeff" in adm_narrow.non_identifiable_parameters
    assert "encap_wash_decay" in adm_narrow.non_identifiable_parameters
    assert len(adm_narrow.equivalent_fit_examples) >= 2

    ds_rich, true_rich = build_synthetic_dataset(kind="rich_multi_stress", noise_level=0.0, seed=42)
    adm_rich = calibrate_parameters(ds_rich, seed=42)
    # Exact noise-free multi-stress identifies more parameters and tightens moisture & wash intervals dramatically
    assert adm_rich.effective_rank > adm_narrow.effective_rank
    narrow_m_span = adm_narrow.parameter_intervals["moisture_coeff"]["max"] - adm_narrow.parameter_intervals["moisture_coeff"]["min"]
    rich_m_span = adm_rich.parameter_intervals["moisture_coeff"]["max"] - adm_rich.parameter_intervals["moisture_coeff"]["min"]
    assert rich_m_span < narrow_m_span * 0.25
    assert abs(adm_rich.nominal_fit.teng_conv_eff - true_rich.teng_conv_eff) < 1e-3

    # Held-out validation leakage check: perturbing `validation` records MUST NOT alter calibration output!
    ds_tampered_val = replace(
        ds_narrow,
        harvester_records=[
            replace(r, bus_delivered_j=r.bus_delivered_j * 0.5) if r.split == "validation" else r
            for r in ds_narrow.harvester_records
        ],
    )
    adm_after_val_edit = calibrate_parameters(ds_tampered_val, seed=42)
    assert adm_after_val_edit.config_hash == adm_narrow.config_hash
    assert adm_after_val_edit.nominal_fit == adm_narrow.nominal_fit

    val_rep = validate_on_held_out(ds_narrow, adm_narrow)
    assert val_rep.out_of_domain_points >= 1
    assert len(val_rep.out_of_domain_warnings) >= 1
    assert val_rep.admissible_interval_coverage_rate is not None

    eru = rank_prospective_experiments(adm_narrow)
    assert len(eru) == 4
    assert eru[0].rank == 1
    assert eru[0].expected_decision_uncertainty_score >= eru[-1].expected_decision_uncertainty_score


# ---------------------------------------------------------------------------
# 3. Integrated Optimization Under Uncertainty, Refusals, Replay & CLI
# ---------------------------------------------------------------------------


def test_nominal_optimum_fails_under_uncertainty_and_refusals_work_honestly() -> None:
    """Reproduce nominal fragility while heavier uncertainty-aware subset passes; refuse impossible demands."""
    prof_w, faults_w = load_profile("configs/walking.yaml")
    p_bp = replace(prof_w, bypass_to_sense=True, random_seed=42)
    scenarios = [
        OptimizationScenario(
            name="dry_fresh",
            profile=replace(p_bp, humidity_rh=0.42, sweat_level=0.22, wash_cycles=2, flex_cycles=6000),
            faults=faults_w,
        ),
        OptimizationScenario(
            name="humid_sweat_aged35",
            profile=replace(p_bp, humidity_rh=0.88, sweat_level=0.85, wash_cycles=35, flex_cycles=105000),
            faults=faults_w,
        ),
    ]
    ds_narrow, _ = build_synthetic_dataset(kind="narrow_dry_unidentifiable", noise_level=0.04, seed=42)
    adm_narrow = calibrate_parameters(ds_narrow, seed=42)

    opt = optimize_under_admissible_uncertainty(
        admissible=adm_narrow,
        scenarios=scenarios,
        target_wearable_avg_mw=0.135,
        runtime_eval_duration_s=15.0,
    )
    assert opt.status == "FEASIBLE"
    assert opt.continuous_bound_certified is False
    assert "NOT_continuous_bound" in opt.guarantee_scope
    assert opt.nominal_optimum is not None
    assert opt.recommended_uncertainty_aware is not None
    assert opt.nominal_optimum_fails_under_uncertainty is True
    assert opt.nominal_optimum.total_mass_g < opt.recommended_uncertainty_aware.total_mass_g

    # Impossible power target MUST return NO_FEASIBLE_DESIGN cleanly without fallback promotion
    opt_impossible = optimize_under_admissible_uncertainty(
        admissible=adm_narrow,
        scenarios=scenarios,
        target_wearable_avg_mw=15.0,
        runtime_eval_duration_s=10.0,
    )
    assert opt_impossible.status == "NO_FEASIBLE_DESIGN"
    assert opt_impossible.recommended_uncertainty_aware is None

    # Insufficient calibration evidence MUST return INSUFFICIENT_EVIDENCE
    adm_insuff = replace(adm_narrow, sufficiency_status="INSUFFICIENT_EVIDENCE")
    opt_insuff = optimize_under_admissible_uncertainty(
        admissible=adm_insuff,
        scenarios=scenarios,
        target_wearable_avg_mw=0.08,
    )
    assert opt_insuff.status == "INSUFFICIENT_EVIDENCE"
    assert opt_insuff.recommended_uncertainty_aware is None


def test_v4_integrated_deterministic_replay_and_provenance() -> None:
    """Confirm identical deterministic replay, strict JSON serialization, and uncalibrated provenance."""
    prof_w, _ = load_profile("configs/walking.yaml")
    s1 = run_v4_integrated_study(prof_w, calibration_kind="narrow_dry_unidentifiable", seed=42)
    s2 = run_v4_integrated_study(prof_w, calibration_kind="narrow_dry_unidentifiable", seed=42)

    assert s1["config_hash"] == s2["config_hash"]
    j1 = json.dumps(s1, sort_keys=True, allow_nan=False)
    j2 = json.dumps(s2, sort_keys=True, allow_nan=False)
    assert j1 == j2
    assert s1["solver_status"] == "FEASIBLE"
    assert s1["optimization_under_uncertainty"]["nominal_optimum_fails_under_uncertainty"] is True
    assert s1["data_provenance"]["is_synthetic_fixture"] is True
    assert s1["continuous_bound_certified"] is False

    prov = build_provenance_report()
    assert prov["counts"]["measured"] == 0


def test_v4_cli_end_to_end_exports(tmp_path: Path) -> None:
    """Verify V4 CLI flags generate valid strict JSON, CSV comparison, and visualization PNGs."""
    cmd = [
        sys.executable,
        "-m",
        "kinetic_mesh.cli",
        "--config",
        "configs/walking.yaml",
        "--v4-verify",
        "--v4-study",
        "--v4-plots",
        "--v3-output-dir",
        str(tmp_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "[V4 Verifier] Z3 Executed=True" in proc.stdout
    assert "[V4 Central Answer]" in proc.stdout

    study_json = tmp_path / "v4_integrated_study.json"
    sched_csv = tmp_path / "v4_scheduler_comparison.csv"
    fig_id = tmp_path / "v4_identifiability_and_validation.png"
    fig_st = tmp_path / "v4_certified_study.png"
    assert study_json.exists()
    assert sched_csv.exists()
    assert fig_id.exists()
    assert fig_st.exists()

    parsed = json.loads(study_json.read_text(encoding="utf-8"))
    assert parsed["v4_study_version"] == "0.4.1"
    assert parsed["solver_status"] == "FEASIBLE"

    with sched_csv.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["policy"] for r in rows] == ["fixed_periodic", "v3_energy_aware", "v4_certified"]


# ---------------------------------------------------------------------------
# 4. V4.1 Corrective Qualification Regressions
# ---------------------------------------------------------------------------


def test_v4_1_forged_certificates_same_id_task_swap_and_unreleased_job_rejected() -> None:
    """Reject caller-modified DEFER->ALLOW certificates, same-ID modified specs, bad TTL/overhead, and unreleased jobs."""
    # 1. Forged DEFER -> ALLOW
    k_low = _make_runtime_kernel(initial_soc=0.05)
    j_low = _sample_job(job_id=200, deadline_s=0.30)
    c_def = certify_admission(k_low, j_low)
    assert c_def.decision == "DEFER"
    c_forged = replace(c_def, decision="ALLOW", reserved_energy_j=j_low.spec.energy_j)
    with pytest.raises(CertificateValidationError, match="ERR_FORGED_OR_TAMPERED_CERTIFICATE"):
        revalidate_and_authorize(k_low, c_forged, j_low)

    # 2. Same task_id/job_id with altered task energy/power spec
    k_ok = _make_runtime_kernel(initial_soc=0.50)
    j_orig = _sample_job(job_id=201, energy_j=6.0e-5, peak_power_w=0.015)
    c_orig = certify_admission(k_ok, j_orig)
    assert c_orig.decision == "ALLOW"
    j_swapped_spec = replace(j_orig, spec=replace(j_orig.spec, energy_j=3.0e-4, peak_power_w=0.050))
    with pytest.raises(CertificateValidationError, match="ERR_TASK_BINDING_MISMATCH"):
        revalidate_and_authorize(k_ok, c_orig, j_swapped_spec)

    # 3. Altered reserved energy on legitimate ALLOW cert
    c_mod_res = replace(c_orig, reserved_energy_j=1.0e-6)
    with pytest.raises(CertificateValidationError, match="ERR_FORGED_OR_TAMPERED_CERTIFICATE"):
        revalidate_and_authorize(k_ok, c_mod_res, j_orig)

    # 4. Physical buffer drop between certify and execute caught by full guard recomputation
    k_drop = _make_runtime_kernel(initial_soc=0.50)
    c_drop = certify_admission(k_drop, j_orig)
    k_drop.executor.e_cap_j = 0.001
    with pytest.raises(CertificateValidationError, match="ERR_RECOMPUTED_PHYSICAL_GUARD_FAILED"):
        revalidate_and_authorize(k_drop, c_drop, j_orig)

    # 5. Unreleased job (now < job.arrival_s) deferred and never authorized early
    k_early = _make_runtime_kernel(initial_soc=0.50)
    j_future = _sample_job(job_id=202, arrival_s=0.50, deadline_s=0.30)
    c_future = certify_admission(k_early, j_future)
    assert c_future.decision == "DEFER"
    assert "ERR_JOB_NOT_YET_RELEASED" in c_future.reason_codes

    # 6. Negative scheduler overhead and invalid TTL (<= 0) fail closed at both admission & revalidation
    bad_oh_bounds = CertificationBounds.from_buffer(k_ok.executor.buf)
    bad_oh_bounds = replace(bad_oh_bounds, scheduler_overhead_j=-1e-5)
    k_bad_oh = _make_runtime_kernel(initial_soc=0.50, bounds=bad_oh_bounds)
    assert certify_admission(k_bad_oh, j_orig).decision == "INSUFFICIENT_EVIDENCE"
    with pytest.raises(CertificateValidationError, match="ERR_INVALID_BOUNDS_ON_REVALIDATION"):
        revalidate_and_authorize(k_bad_oh, c_orig, j_orig)

    bad_ttl_bounds = replace(CertificationBounds.from_buffer(k_ok.executor.buf), certificate_ttl_s=0.0)
    k_bad_ttl = _make_runtime_kernel(initial_soc=0.50, bounds=bad_ttl_bounds)
    assert certify_admission(k_bad_ttl, j_orig).decision == "INSUFFICIENT_EVIDENCE"

    # 7. Altered bounds after issuance rejected via bounds_hash
    k_bchg = _make_runtime_kernel(initial_soc=0.50)
    c_bchg = certify_admission(k_bchg, j_orig)
    k_bchg.bounds = replace(k_bchg.bounds, esr_upper_ohm=k_bchg.bounds.esr_upper_ohm + 2.0)  # type: ignore[operator]
    with pytest.raises(CertificateValidationError, match="ERR_BOUNDS_HASH_MISMATCH"):
        revalidate_and_authorize(k_bchg, c_bchg, j_orig)

    # 8. Unpayable scheduler overhead fails closed inside execute_certified_job without executing load
    tight_oh = 0.015  # 15 mJ cert overhead exceeds capacitor margin when degraded or drained post-auth
    oh_bounds = replace(CertificationBounds.from_buffer(k_ok.executor.buf), scheduler_overhead_j=tight_oh)
    k_unpay = _make_runtime_kernel(initial_soc=0.45, bounds=oh_bounds)
    j_unpay = _sample_job(job_id=203)
    c_unpay = certify_admission(k_unpay, j_unpay)
    assert c_unpay.decision == "ALLOW"
    k_unpay.executor.e_cap_j = 0.5 * k_unpay.executor.buf.capacitance_f * (k_unpay.executor.v_min_base_v ** 2) + 0.001
    with pytest.raises(CertificateValidationError):
        execute_certified_job(k_unpay, c_unpay, j_unpay)


def test_v4_1_calibration_rejects_empty_admissible_set_without_fallback_and_hashes_all_inputs(tmp_path: Path) -> None:
    """Reject unsatisfiable fits with 0 vectors (never fall back to x_mle) and hash full calibration/val splits separately."""
    ds, _ = build_synthetic_dataset(kind="rich_multi_stress", noise_level=0.04, seed=42)
    adm_rej = calibrate_parameters(ds, acceptance_z_sigma=0.005, max_chi2_multiplier=0.005, seed=42)
    assert adm_rej.sufficiency_status == "INSUFFICIENT_EVIDENCE"
    assert len(adm_rej.admissible_vectors) == 0
    assert adm_rej.accepted_candidate_count == 0
    assert adm_rej.rejected_candidate_count > 0
    assert adm_rej.nominal_max_z_sigma > 0.005
    assert adm_rej.full_set_bounds_certified is False
    assert "NOT certified full continuous-set bounds" in adm_rej.extrema_scope_note
    for iv in adm_rej.parameter_intervals.values():
        assert iv["min"] is None and iv["max"] is None
        assert iv["identifiability"] == "rejected_no_admissible_fit"

    # Held-out validation & experiment ranking & plotting must handle 0-vector rejection gracefully
    val_rej = validate_on_held_out(ds, adm_rej)
    assert val_rej.admissible_interval_coverage_rate is None
    eru_rej = rank_prospective_experiments(adm_rej)
    assert len(eru_rej) == 4
    p_fig = plot_v4_identifiability_and_validation(adm_rej, val_rej, output_path=tmp_path / "rej.png")
    assert p_fig.exists()

    # Complete hashing: modifying ONLY calibration uncertainty changes config_hash & calibration_data_hash
    ds_unc_mod = replace(
        ds,
        harvester_records=[
            replace(r, uncertainty_j=r.uncertainty_j * 1.5) if (r.split == "calibration" and idx == 0) else r
            for idx, r in enumerate(ds.harvester_records)
        ],
    )
    adm_base = calibrate_parameters(ds, seed=42)
    adm_u_mod = calibrate_parameters(ds_unc_mod, seed=42)
    assert adm_u_mod.calibration_data_hash != adm_base.calibration_data_hash
    assert adm_u_mod.config_hash != adm_base.config_hash

    # Fitting option changes alter config_hash cleanly
    adm_z_mod = calibrate_parameters(ds, acceptance_z_sigma=4.0, seed=42)
    assert adm_z_mod.calibration_data_hash == adm_base.calibration_data_hash
    assert adm_z_mod.config_hash != adm_base.config_hash

    # Validation modification alters held_out_data_hash ONLY, never calibration hash!
    ds_val_mod = replace(
        ds,
        harvester_records=[
            replace(r, bus_delivered_j=r.bus_delivered_j * 0.8) if r.split == "validation" else r
            for r in ds.harvester_records
        ],
    )
    adm_v_mod = calibrate_parameters(ds_val_mod, seed=42)
    val_base = validate_on_held_out(ds, adm_base)
    val_mod = validate_on_held_out(ds_val_mod, adm_v_mod)
    assert adm_v_mod.config_hash == adm_base.config_hash
    assert adm_v_mod.calibration_data_hash == adm_base.calibration_data_hash
    assert val_mod.held_out_data_hash != val_base.held_out_data_hash


def test_v4_1_durable_serialized_journal_recovery_across_subprocess_restarts(tmp_path: Path) -> None:
    """Verify persistent disk JSON journal recovery across fresh OS Python subprocesses at all 4 crash points."""
    src_path = str(Path(__file__).resolve().parents[1] / "src")
    worker_code = """
import json, sys
from dataclasses import replace
from kinetic_mesh.models import ElectricalBufferConfig
from kinetic_mesh.certified_runtime import (
    CertificationBounds, RuntimeKernelState, TaskCheckpoint,
    certify_admission, revalidate_and_authorize, execute_certified_job,
    save_kernel_journal, load_and_recover_kernel, CertificateValidationError,
)
from kinetic_mesh.scheduler import ScheduledTaskSpec, _CircuitExecutor, _JobArrival

phase = sys.argv[1]
jpath = sys.argv[2]
buf = ElectricalBufferConfig(0.02, 5.0, 1.8, 1.5, 40.0, 0.86, 0.012)
bnds = CertificationBounds.from_buffer(buf)
spec = ScheduledTaskSpec(
    task_id="ble",
    name="BLE",
    energy_j=6e-5,
    peak_power_w=0.015,
    period_s=1.0,
    deadline_s=0.25,
    priority=8,
    utility_weight=3.0,
    startup_cost_j=0.0005,
    execution_overhead_j=2e-6,
    min_operating_voltage_v=2.0,
    startup_voltage_v=2.3,
    category="wireless",
)
job = _JobArrival(101, spec, 0.0, 0.25)

if phase == "writer_crash":
    mode = sys.argv[3]
    ex = _CircuitExecutor(
        buf=buf,
        initial_buffer_soc=0.50,
        harvest_slices=[(0.0, 2.0, 0.0)],
        precharged_already_awake=True,
        base_v_min_v=2.0,
        base_v_start_v=2.3,
        base_startup_cost_j=0.0005,
        idle_power_w=0.0,
        record_trace=False,
    )
    k = RuntimeKernelState(executor=ex, bounds=bnds, journal_path=jpath)
    cert = certify_admission(k, job)
    if mode == "PRE_RESERVE":
        k.journal_phase = "PRE_RESERVE"
        k.in_flight_job_id = job.job_id
        save_kernel_journal(k, jpath)
        print(json.dumps({"cert_id": cert.certificate_id}))
    elif mode == "RESERVED":
        revalidate_and_authorize(k, cert, job)
        k.checkpoints[job.job_id] = TaskCheckpoint(job.job_id, spec.task_id, spec.category, attempt_count=1, last_status="reserved")
        save_kernel_journal(k, jpath)
        # Also write raw cert JSON to test replay block across process restart!
        with open(jpath + ".cert.json", "w", encoding="utf-8") as cf:
            from dataclasses import asdict as _ad
            json.dump(_ad(cert), cf)
        print(json.dumps({"cert_id": cert.certificate_id, "state_version": k.state_version}))
    elif mode == "EXECUTED_PAID":
        revalidate_and_authorize(k, cert, job)
        k.checkpoints[job.job_id] = TaskCheckpoint(job.job_id, spec.task_id, spec.category, attempt_count=1, last_status="executing")
        ok, t_fin, _ = ex.execute_non_preemptible_job(job, 0.0)
        k.time_s = t_fin
        k.active_reservation_j = 0.0
        k.reserved_job_id = None
        k.reserved_certificate_id = None
        k.journal_phase = "EXECUTED_PAID"
        save_kernel_journal(k, jpath)
    elif mode == "COMMITTED_COMPLETE":
        ok, t_fin, _ = execute_certified_job(k, cert, job)
        assert ok
        save_kernel_journal(k, jpath)
elif phase == "recover":
    loss_j = float(sys.argv[3])
    rk, info = load_and_recover_kernel(jpath, buf=buf, bounds=bnds, harvest_slices=[(0.0, 2.0, 0.0)], inject_crash_energy_loss_j=loss_j)
    ck = rk.checkpoints.get(101)
    replay_blocked = False
    import os as _os
    if _os.path.exists(jpath + ".cert.json"):
        from kinetic_mesh.certified_runtime import AdmissionCertificate
        raw_c = json.loads(open(jpath + ".cert.json", encoding="utf-8").read())
        old_cert = AdmissionCertificate(**raw_c)
        try:
            revalidate_and_authorize(rk, old_cert, job)
        except CertificateValidationError:
            replay_blocked = True
    print(json.dumps({
        "info": info,
        "mode": rk.mode,
        "completed": ck.completed if ck else False,
        "useful_wireless_j": rk.useful_by_category_j["wireless"],
        "wasted_j": rk.executor.wasted_interrupted_load_j,
        "consumed_count": len(rk.consumed_certificates),
        "active_res": rk.active_reservation_j,
        "replay_blocked": replay_blocked,
    }))
"""
    import os
    env = {**os.environ, "PYTHONPATH": src_path}

    # Test ALL 4 crash phases across real subprocess boundaries
    for mode, loss_j, exp_completed, exp_dirty in (
        ("PRE_RESERVE", 0.0, False, True),
        ("RESERVED", 0.0, False, True),
        ("EXECUTED_PAID", 0.001, False, True),
        ("COMMITTED_COMPLETE", 0.0, True, False),
    ):
        jfile = tmp_path / f"journal_{mode}.json"
        subprocess.run([sys.executable, "-c", worker_code, "writer_crash", str(jfile), mode], env=env, check=True)
        res_p = subprocess.run([sys.executable, "-c", worker_code, "recover", str(jfile), str(loss_j)], env=env, capture_output=True, text=True, check=True)
        out = json.loads(res_p.stdout)
        assert out["info"]["restarted_from_phase"] == mode
        assert out["info"]["was_dirty_crash"] is exp_dirty
        assert abs(out["info"]["conservation_residual_j"]) < 1e-10
        assert out["completed"] is exp_completed
        assert out["active_res"] == 0.0
        if mode == "EXECUTED_PAID":
            assert out["wasted_j"] >= 0.001 - 1e-12
            assert out["useful_wireless_j"] == 0.0
        if mode == "RESERVED":
            assert out["consumed_count"] == 1
            assert out["replay_blocked"] is True
        if mode == "COMMITTED_COMPLETE":
            assert out["useful_wireless_j"] > 0.0


def test_v4_1_multi_realization_workload_qualification_sustainability_and_equal_avg_bursts() -> None:
    """Verify full-realization deadline checking, initial-precharge honesty, sustainable refusal, and equal-avg bursts."""
    prof_w, _ = load_profile("configs/walking.yaml")
    study = run_v4_integrated_study(prof_w, calibration_kind="narrow_dry_unidentifiable", seed=42)
    opt = study["optimization_under_uncertainty"]
    rec = opt["recommended_uncertainty_aware"]
    nom_unc = opt["nominal_under_uncertainty_eval"]

    # Every realization in 48 sampled x 2 scenarios = 96 MUST be evaluated (never just min_idx!)
    assert opt["total_realizations_checked"] == 96
    assert rec["realizations_evaluated"] == 96
    assert rec["realizations_passed"] == 96
    assert nom_unc["realizations_evaluated"] == 96
    assert nom_unc["realizations_failed"] > 0
    assert set(rec["scenario_level_counts"].keys()) == {"dry_fresh_exercise", "humid_sweat_aged35"}

    # Honest precharge vs harvest sustainability distinction on 20s walking SoC=0.50
    assert rec["short_horizon_buffer_funded"] is True
    assert rec["harvest_sustainable"] is False
    assert rec["worst_case_net_buffer_delta_j"] < 0.0
    assert rec["sustainability_classification"] == "SHORT_HORIZON_INITIAL_CHARGE_DRAINED"

    # Strict harvest-sustainable mode MUST return NO_FEASIBLE_DESIGN cleanly without fallback
    sust = study["harvest_sustainable_optimization_check"]
    assert sust["status"] == "NO_FEASIBLE_DESIGN"
    assert sust["recommended_uncertainty_aware"] is None

    # Equal-average-power different-burst-schedule comparison on identical average power (0.50 mW)
    bcmp = study["equal_avg_power_burst_sensitivity"]
    assert abs(bcmp["dense_steady_schedule"]["total_harvested_j"] - bcmp["sparse_delayed_schedule"]["total_harvested_j"]) < 1e-12
    assert bcmp["dense_steady_schedule"]["deadlines_met"] > bcmp["sparse_delayed_schedule"]["deadlines_met"]


def test_v4_1_formal_non_vacuity_and_implementation_correspondence() -> None:
    """Confirm Z3 SAT non-vacuity witnesses and concrete implementation agreement with abstract invariants."""
    proofs = verify_abstract_runtime_contracts()
    assert proofs["z3_smt_executed"] is True
    assert proofs["all_abstract_proofs_passed"] is True
    for p in proofs["proved_in_abstract_model"]:
        if "z3_smt" in p["solver"]:
            assert p.get("non_vacuity_sat_witness") is True
        else:
            assert p.get("non_vacuity_witness_allowed", 0) > 0
            assert p.get("non_vacuity_witness_blocked", 0) > 0

    # Implementation correspondence sweep over concrete electrical & mode combinations
    for soc in (0.12, 0.25, 0.55):
        for esr in (1.5, 18.0):
            k = _make_runtime_kernel(capacitance_f=0.015, initial_soc=soc, esr_ohm=esr)
            job = _sample_job(job_id=501, deadline_s=0.10)
            ev = _conservative_demand_eval(k.executor.e_cap_j, k.executor.is_on, k.executor.buf, k.bounds, job.spec, k.mode)
            cert = certify_admission(k, job)
            guards_pass = bool(ev["boot_ok"] and ev["current_ok"] and ev["volt_ok"] and ev["energy_ok"])
            if guards_pass:
                assert cert.decision == "ALLOW"
                ok, _, _ = execute_certified_job(k, cert, job)
                assert ok
                assert k.executor.e_cap_j >= ev["req_floor_j"] + ev["reserve_j"] - 1e-9
                assert abs(k.executor.conservation_residual()) < 1e-10
            else:
                assert cert.decision in ("DEFER", "SHED")

