"""Independent adversarial verification and time-grid convergence tests for pulse qualification."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from kinetic_mesh.cli import main as cli_main
from kinetic_mesh.failure_modes import FaultConfig, inject_cracked_bus
from kinetic_mesh.models import (
    DEFAULT_WEARABLE_BUFFER,
    EPS,
    ElectricalBufferConfig,
    LoadTarget,
)
from kinetic_mesh.pulse import (
    HarvestPulseEvent,
    simulate_pulse_resolved_events,
    simulate_pulse_resolved_grid,
)
from kinetic_mesh.reference_solver import (
    analytical_ideal_capacitor_solve,
    independent_rk4_esr_solve,
)
from kinetic_mesh.simulator import evaluate_load_target, load_profile, run_simulation

REPO_ROOT = Path(__file__).resolve().parents[1]


def _ble_target() -> LoadTarget:
    return LoadTarget(
        name="BLE Beacon Bursts (1 Hz)",
        category="wireless",
        active_power_mw=15.0,
        idle_power_mw=0.003,
        duty_cycle=0.004,
        burst_duration_s=0.004,
        repetition_interval_s=1.0,
        description="15 mW for 4 ms every 1 s + 3 uW idle.",
        rail="wearable",
        startup_cost_mj=1.20,
        min_operating_energy_mj=2.00,
        min_operating_voltage_v=2.0,
        startup_voltage_v=2.4,
    )


def test_identical_average_power_different_burst_schedules() -> None:
    """Identical 0.060 mW average power produces opposite outcomes under narrow vs. broad bursts."""
    # Both loads consume EXACTLY 0.060 mJ per 1.0 s cycle (0.060 mW average, 0 uW idle)
    broad_low_peak = LoadTarget(
        name="Broad Low-Peak Load",
        category="sensing",
        active_power_mw=0.15,
        idle_power_mw=0.0,
        duty_cycle=0.40,
        burst_duration_s=0.400,
        repetition_interval_s=1.0,
        description="0.15 mW for 400 ms every 1 s = 0.060 mJ/s",
        rail="wearable",
        startup_cost_mj=0.20,
        min_operating_voltage_v=2.0,
        startup_voltage_v=2.2,
    )
    narrow_high_peak = LoadTarget(
        name="Narrow High-Peak BLE",
        category="wireless",
        active_power_mw=15.0,
        idle_power_mw=0.0,
        duty_cycle=0.004,
        burst_duration_s=0.004,
        repetition_interval_s=1.0,
        description="15 mW for 4 ms every 1 s = 0.060 mJ/s",
        rail="wearable",
        startup_cost_mj=0.20,
        min_operating_voltage_v=2.0,
        startup_voltage_v=2.2,
    )
    assert math.isclose(
        broad_low_peak.effective_power_mw, narrow_high_peak.effective_power_mw, abs_tol=1e-12
    )

    buf = ElectricalBufferConfig(
        capacitance_f=0.002,
        v_max_v=5.0,
        v_min_cutoff_v=1.8,
        esr_ohm=18.0,
        max_discharge_current_ma=4.0,
        regulator_efficiency=0.88,
        leakage_power_mw=0.001,
    )
    harvest = [HarvestPulseEvent(0.0, 20.0, 0.12)]

    rep_broad, _ = simulate_pulse_resolved_events(
        target=broad_low_peak,
        duration_s=20.0,
        harvest_events=harvest,
        buffer_config=buf,
        initial_buffer_soc=0.60,  # V_oc = 3.0 V
    )
    rep_narrow, _ = simulate_pulse_resolved_events(
        target=narrow_high_peak,
        duration_s=20.0,
        harvest_events=harvest,
        buffer_config=buf,
        initial_buffer_soc=0.60,
    )

    assert rep_broad.classification == "QUALIFIED"
    assert rep_broad.successful_bursts == 20
    assert rep_broad.missed_bursts == 0

    assert rep_narrow.classification == "INSUFFICIENT"
    assert rep_narrow.successful_bursts == 0
    assert rep_narrow.missed_bursts == 20
    assert rep_narrow.current_limit_events > 0


def test_sufficient_stored_energy_but_insufficient_instantaneous_discharge() -> None:
    """Large 625 mJ stored energy still fails BLE bursts when ESR or current limit bottlenecks discharge."""
    ble = _ble_target()
    # 0.05 F @ 5.0 V holds 625 mJ (> 10,000x a 0.06 mJ BLE burst!), but ESR=120 ohm + I_max=2 mA
    high_esr_low_current_buf = ElectricalBufferConfig(
        capacitance_f=0.050,
        v_max_v=5.0,
        v_min_cutoff_v=1.8,
        esr_ohm=120.0,
        max_discharge_current_ma=2.0,
        regulator_efficiency=0.88,
        leakage_power_mw=0.005,
    )
    rep, _ = simulate_pulse_resolved_events(
        target=ble,
        duration_s=10.0,
        harvest_events=[],
        buffer_config=high_esr_low_current_buf,
        initial_buffer_soc=1.0,  # 625 mJ pre-stored!
    )
    assert math.isclose(rep.initial_buffer_energy_mj, 625.0)
    assert rep.successful_bursts == 0
    assert rep.missed_bursts == 10
    assert rep.classification == "INSUFFICIENT"
    assert rep.current_limit_events > 0 or rep.voltage_sag_events > 0


def test_successful_ble_bursts_under_adequate_buffer() -> None:
    """15 mW / 4 ms @ 1 Hz BLE bursts + 3 uW idle succeed 100% on an adequate low-ESR buffer."""
    ble = _ble_target()
    harvest = [HarvestPulseEvent(0.0, 60.0, 0.38)]
    rep, trace = simulate_pulse_resolved_events(
        target=ble,
        duration_s=60.0,
        harvest_events=harvest,
        buffer_config=DEFAULT_WEARABLE_BUFFER,
        initial_buffer_soc=0.55,  # Start at 2.75 V (> V_start=2.4 V)
        record_trace=True,
    )
    assert rep.total_scheduled_bursts == 60
    assert rep.successful_bursts == 60
    assert rep.missed_bursts == 0
    assert rep.interrupted_bursts == 0
    assert rep.brownout_count == 0
    assert rep.classification == "QUALIFIED"
    # Verify exact active burst energy + idle energy delivered: 60 * 0.06 mJ + idle ~ 0.179 mJ
    expected_active_mj = 60.0 * 0.06
    assert rep.load_delivered_mj >= expected_active_mj
    assert rep.load_delivered_mj < expected_active_mj + 0.25
    assert trace is not None and len(trace.times_s) > 60


def test_sparse_harvesting_cold_start_sag_and_repeated_brownouts() -> None:
    """Empty cold start + sparse harvest pulses trigger startup failures, voltage sag, and repeated brownouts."""
    pulsed_load = LoadTarget(
        name="Sparse Pulsed Node",
        category="indicator",
        active_power_mw=8.0,
        idle_power_mw=0.01,
        duty_cycle=0.05,
        burst_duration_s=0.050,
        repetition_interval_s=1.0,
        description="8 mW / 50 ms @ 1 Hz",
        rail="wearable",
        startup_cost_mj=1.20,
        min_operating_energy_mj=1.00,
        min_operating_voltage_v=2.0,
        startup_voltage_v=2.5,
    )
    buf = ElectricalBufferConfig(
        capacitance_f=0.001,  # 1 mF: V_start=2.5V -> 3.125 mJ, V_min=2.0V -> 2.0 mJ
        v_max_v=5.0,
        v_min_cutoff_v=1.8,
        esr_ohm=12.0,
        max_discharge_current_ma=25.0,
        regulator_efficiency=0.88,
        leakage_power_mw=0.005,
    )
    # Sparse 4.5 mJ harvest bursts arriving at t=2s, 10s, 18s (leaving long starvation gaps)
    sparse_harvest = [
        HarvestPulseEvent(2.0, 2.1, 45.0),
        HarvestPulseEvent(10.0, 10.1, 45.0),
        HarvestPulseEvent(18.0, 18.1, 45.0),
    ]
    rep, trace = simulate_pulse_resolved_events(
        target=pulsed_load,
        duration_s=24.0,
        harvest_events=sparse_harvest,
        buffer_config=buf,
        initial_buffer_soc=0.0,
        record_trace=True,
    )
    assert rep.startup_failures >= 2
    assert rep.cold_boots >= 2
    assert rep.brownout_count >= 2
    assert rep.max_voltage_sag_v > 0.04
    assert rep.missed_bursts > 0
    assert rep.successful_bursts > 0
    assert rep.classification == "DEGRADED"
    assert trace is not None and len(trace.missed_burst_times_s) > 0


def test_zero_input_zero_offload_exhausted_storage_and_isolated_rails() -> None:
    """Zero input, zero offload, exhausted storage, and isolated rails fail closed with finite values."""
    ble = _ble_target()
    rep_zero, _ = simulate_pulse_resolved_events(
        target=ble,
        duration_s=10.0,
        harvest_events=[],
        buffer_config=DEFAULT_WEARABLE_BUFFER,
        initial_buffer_soc=0.0,
    )
    assert rep_zero.successful_bursts == 0
    assert rep_zero.missed_bursts == 10
    assert rep_zero.classification == "INSUFFICIENT"
    assert math.isfinite(rep_zero.final_voltage_v)

    sprinting, _ = load_profile(REPO_ROOT / "configs" / "sprinting.yaml")
    res_zero_offload = run_simulation(replace(sprinting, offload_duration_s=0.0))
    assert res_zero_offload.board_rail_energy_j == 0.0
    assert all(p.classification == "INSUFFICIENT" for p in res_zero_offload.board_pulse_qualification)

    both_severed = inject_cracked_bus(
        inject_cracked_bus(FaultConfig(), "left_leg_bus"), "right_leg_bus"
    )
    res_severed = run_simulation(sprinting, faults=both_severed)
    assert res_severed.fault_state == "ISOLATED_TOTAL_BUS_LOSS"
    assert res_severed.wearable_rail_energy_j == 0.0
    assert all(p.classification == "INSUFFICIENT" for p in res_severed.wearable_pulse_qualification)
    assert any(
        p.classification in ("QUALIFIED", "QUALIFIED_WITH_WARMUP")
        for p in res_severed.board_pulse_qualification
    )


def test_counterexample_average_model_passes_pulse_model_rejects() -> None:
    """Counterexample: average-power check PASSES BLE (0.38 mW > 0.063 mW), pulse-resolved REJECTS."""
    sprinting, faults = load_profile(REPO_ROOT / "configs" / "sprinting.yaml")
    bypass_profile = replace(sprinting, bypass_to_sense=True)

    # Degraded/aged wearable PMIC/capacitor with 4.0 mA peak current limit or 95 ohm ESR
    # Average wearable power is 0.380 mW (6x BLE average 0.063 mW!), so avg-power passes easily.
    # Yet 15 mW active BLE bursts require > 3.5 mA / collapse terminal voltage below V_min!
    degraded_wearable_buf = ElectricalBufferConfig(
        capacitance_f=0.005,
        v_max_v=5.0,
        v_min_cutoff_v=1.8,
        esr_ohm=95.0,
        max_discharge_current_ma=4.0,
        regulator_efficiency=0.88,
        leakage_power_mw=0.005,
    )
    res = run_simulation(
        bypass_profile,
        offload_mode="direct",
        faults=faults,
        wearable_buffer=degraded_wearable_buf,
    )
    ble_row = next(
        row
        for row in res.average_vs_pulse_comparison
        if row["target_name"] == "BLE Beacon Bursts (1 Hz)"
    )
    assert ble_row["avg_model_feasible"] is True
    assert ble_row["pulse_classification"] == "INSUFFICIENT"
    assert ble_row["successful_bursts"] == 0
    assert ble_row["missed_bursts"] == 600


def test_time_grid_convergence_against_event_driven_reference() -> None:
    """Fine fixed time-grid solver converges smoothly toward the event-driven reference solution."""
    ble = _ble_target()
    # Intermittent athletic-style 50 ms pulses every 0.5 s over 10 s
    events = [HarvestPulseEvent(0.5 * k, 0.5 * k + 0.05, 4.0) for k in range(20)]
    buf = ElectricalBufferConfig(
        capacitance_f=0.002,
        v_max_v=5.0,
        v_min_cutoff_v=1.8,
        esr_ohm=3.0,
        max_discharge_current_ma=25.0,
        regulator_efficiency=0.88,
        leakage_power_mw=0.005,
    )
    ref_rep, _ = simulate_pulse_resolved_events(
        target=ble,
        duration_s=10.0,
        harvest_events=events,
        buffer_config=buf,
        initial_buffer_soc=0.55,
    )

    grid_errors = []
    for dt_s in (0.002, 0.001, 0.0005):
        g_rep = simulate_pulse_resolved_grid(
            target=ble,
            duration_s=10.0,
            dt_s=dt_s,
            harvest_events=events,
            buffer_config=buf,
            initial_buffer_soc=0.55,
        )
        assert g_rep.successful_bursts == ref_rep.successful_bursts
        assert g_rep.missed_bursts == ref_rep.missed_bursts
        err_load = abs(g_rep.load_delivered_mj - ref_rep.load_delivered_mj)
        err_v = abs(g_rep.final_voltage_v - ref_rep.final_voltage_v)
        grid_errors.append((dt_s, err_load, err_v))

    # Finest grid (0.5 ms) agrees closely with event-driven reference and improves over coarse 2 ms
    assert grid_errors[-1][1] < 0.01  # < 0.01 mJ discrepancy
    assert grid_errors[-1][2] < 1e-3  # < 1 mV discrepancy
    assert grid_errors[-1][1] <= grid_errors[0][1] + 1e-6


def test_pulse_csv_json_and_plot_exports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI exports reproducible CSV tables, trace waveforms, strict JSON, and pulse plots."""
    summary_csv = tmp_path / "pulse_summary.csv"
    trace_csv = tmp_path / "ble_trace.csv"
    pulse_png = tmp_path / "pulse_plot.png"

    capsys.readouterr()
    rc = cli_main(
        [
            "--config",
            str(REPO_ROOT / "configs" / "sprinting.yaml"),
            "--bypass-to-sense",
            "--pulse-plot",
            "--pulse-plot-path",
            str(pulse_png),
            "--pulse-target",
            "BLE Beacon Bursts (1 Hz)",
            "--export-csv",
            str(summary_csv),
            "--export-trace-csv",
            str(trace_csv),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["pulse_qualification"]) == len(payload["average_vs_pulse_comparison"])
    assert pulse_png.exists() and pulse_png.stat().st_size > 10000
    assert summary_csv.exists()
    assert trace_csv.exists()

    with summary_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
        assert len(rows) == len(payload["pulse_qualification"])
        assert rows[0]["target_name"] == "BLE Beacon Bursts (1 Hz)"

    with trace_csv.open("r", encoding="utf-8") as fh:
        t_rows = list(csv.DictReader(fh))
        assert len(t_rows) > 100
        assert {"time_s", "harvest_power_mw", "load_demand_mw", "v_oc_v", "v_term_v", "soc"} <= set(
            t_rows[0].keys()
        )


# --- Corrective Hardening Regression Tests (V2.2.1) ---


def test_grid_eliminates_vacuous_burst_success_4ms_10ms_2s() -> None:
    """Reproduce 4 ms bursts @ 1 Hz on a 10 ms grid over 2 s with zero harvest and empty storage.

    Neither solver may mark skipped bursts as successful; both must report 0/2 successful.
    """
    ble = _ble_target()
    ev_rep, _ = simulate_pulse_resolved_events(
        target=ble,
        duration_s=2.0,
        harvest_events=[],
        buffer_config=DEFAULT_WEARABLE_BUFFER,
        initial_buffer_soc=0.0,
    )
    gr_rep = simulate_pulse_resolved_grid(
        target=ble,
        duration_s=2.0,
        dt_s=0.010,
        harvest_events=[],
        buffer_config=DEFAULT_WEARABLE_BUFFER,
        initial_buffer_soc=0.0,
    )
    assert ev_rep.total_scheduled_bursts == 2
    assert ev_rep.successful_bursts == 0
    assert ev_rep.missed_bursts == 2
    assert ev_rep.load_delivered_mj == 0.0
    assert ev_rep.classification == "INSUFFICIENT"

    assert gr_rep.total_scheduled_bursts == 2
    assert gr_rep.successful_bursts == 0
    assert gr_rep.missed_bursts == 2
    assert gr_rep.load_delivered_mj == 0.0
    assert gr_rep.classification == "INSUFFICIENT"

    with pytest.raises(ValueError, match="exceeds burst_duration_s"):
        simulate_pulse_resolved_grid(
            target=ble,
            duration_s=2.0,
            dt_s=0.010,
            harvest_events=[],
            buffer_config=DEFAULT_WEARABLE_BUFFER,
            initial_buffer_soc=0.0,
            require_fine_resolution=True,
        )


def test_buffer_v_min_cutoff_honored_4v_vs_3v_init() -> None:
    """Reproduce 4 V buffer v_min_cutoff_v vs 3 V initial voltage counterexample -> must reject."""
    ble = _ble_target()  # target min_operating_voltage_v = 2.0 V, startup_voltage_v = 2.4 V
    buf_4v_cutoff = ElectricalBufferConfig(
        capacitance_f=0.005,
        v_max_v=5.0,
        v_min_cutoff_v=4.0,  # Buffer hardware cutoff higher than load's 2.0 V spec!
        esr_ohm=1.0,
        max_discharge_current_ma=50.0,
        regulator_efficiency=0.90,
        leakage_power_mw=0.002,
    )
    soc_3v = (3.0 / 5.0) ** 2  # Exactly 3.0 V open-circuit initial voltage

    ev_rep, _ = simulate_pulse_resolved_events(
        target=ble,
        duration_s=5.0,
        harvest_events=[],
        buffer_config=buf_4v_cutoff,
        initial_buffer_soc=soc_3v,
    )
    gr_rep = simulate_pulse_resolved_grid(
        target=ble,
        duration_s=5.0,
        dt_s=0.001,
        harvest_events=[],
        buffer_config=buf_4v_cutoff,
        initial_buffer_soc=soc_3v,
    )
    for rep in (ev_rep, gr_rep):
        assert rep.successful_bursts == 0
        assert rep.missed_bursts == 5
        assert rep.classification == "INSUFFICIENT"


def test_submillisecond_burst_fails_when_leakage_pushes_below_cutoff() -> None:
    """Sub-millisecond burst near threshold fails when leakage is accounted in end-of-step prediction."""
    # Exact energy budget: E_min = 0.5 * 0.001 * 2.0^2 = 2.0 mJ.
    # 0.4 ms burst at 1.0 mW draws 0.4 uJ; leakage at 1.0 mW draws another 0.4 uJ.
    # Set E_init = E_min + 0.6 uJ -> survives load alone (2.0002 mJ > 2.0 mJ),
    # MUST fail when leakage is included (2.0006 - 0.0004 - 0.0004 = 1.9998 mJ < 2.0 mJ)!
    subms_target = LoadTarget(
        name="Sub-ms Edge Burst",
        category="sensing",
        active_power_mw=1.0,
        idle_power_mw=0.0,
        duty_cycle=0.0004,
        burst_duration_s=0.0004,
        repetition_interval_s=1.0,
        description="0.4 ms burst testing leakage in end-of-step voltage prediction.",
        rail="wearable",
        startup_cost_mj=0.0,
        min_operating_voltage_v=2.0,
        startup_voltage_v=2.0,
    )
    c_f = 0.001
    v_max = 5.0
    e_max_j = 0.5 * c_f * (v_max ** 2)
    e_init_j = 0.5 * c_f * (2.0 ** 2) + 0.6e-6
    init_soc = e_init_j / e_max_j

    buf_leak = ElectricalBufferConfig(
        capacitance_f=c_f,
        v_max_v=v_max,
        v_min_cutoff_v=2.0,
        esr_ohm=0.0,
        max_discharge_current_ma=50.0,
        regulator_efficiency=1.0,
        leakage_power_mw=1.0,
    )
    rep_leak, _ = simulate_pulse_resolved_events(
        target=subms_target,
        duration_s=0.5,
        harvest_events=[],
        buffer_config=buf_leak,
        initial_buffer_soc=init_soc,
    )
    assert rep_leak.successful_bursts == 0
    assert rep_leak.brownout_count >= 1
    assert rep_leak.classification == "INSUFFICIENT"

    # Without leakage, the exact same initial charge succeeds cleanly!
    buf_no_leak = replace(buf_leak, leakage_power_mw=0.0)
    rep_ok, _ = simulate_pulse_resolved_events(
        target=subms_target,
        duration_s=0.5,
        harvest_events=[],
        buffer_config=buf_no_leak,
        initial_buffer_soc=init_soc,
    )
    assert rep_ok.successful_bursts == 1
    assert rep_ok.classification == "QUALIFIED"


def test_small_esr_numerical_stability() -> None:
    """Rationalized ESR quadratic stays stable across tiny ESR values down to 1e-12 ohm and 0."""
    ble = _ble_target()
    harvest = [HarvestPulseEvent(0.0, 5.0, 0.5)]
    results = []
    for esr in (0.0, 1e-12, 1e-9, 1e-6):
        buf = replace(DEFAULT_WEARABLE_BUFFER, esr_ohm=esr)
        rep, _ = simulate_pulse_resolved_events(
            target=ble,
            duration_s=5.0,
            harvest_events=harvest,
            buffer_config=buf,
            initial_buffer_soc=0.55,
        )
        assert math.isfinite(rep.final_voltage_v)
        assert math.isfinite(rep.peak_discharge_current_ma)
        results.append(rep)

    for rep in results[1:]:
        assert math.isclose(rep.final_voltage_v, results[0].final_voltage_v, rel_tol=1e-7)
        assert math.isclose(
            rep.peak_discharge_current_ma, results[0].peak_discharge_current_ma, rel_tol=1e-6
        )


def test_partial_burst_window_denominators_null_rate_and_warmup_label() -> None:
    """Partial end packets never count as successes; undefined rates are None; warmup labeled explicitly."""
    ble = _ble_target()  # 4 ms bursts at t=0.0, 1.0, 2.0
    # 2.001 s leaves a 1 ms trailing fragment at [2.000, 2.001) -> 2 complete + 1 partial!
    rep_partial, _ = simulate_pulse_resolved_events(
        target=ble,
        duration_s=2.001,
        harvest_events=[HarvestPulseEvent(0.0, 2.001, 1.0)],
        buffer_config=DEFAULT_WEARABLE_BUFFER,
        initial_buffer_soc=0.60,
    )
    assert rep_partial.total_scheduled_bursts == 3
    assert rep_partial.complete_scheduled_bursts == 2
    assert rep_partial.successful_bursts == 2
    assert rep_partial.partial_end_bursts == 1
    assert rep_partial.cold_start_missed_bursts == 0
    assert rep_partial.classification == "PARTIAL_WINDOW"
    assert rep_partial.active_window_burst_success_rate is not None
    assert 0.0 <= rep_partial.active_window_burst_success_rate <= 1.0

    # Active window placed purely between bursts [0.1, 0.9] -> 0 active-window bursts -> None (null)
    rep_empty_win, _ = simulate_pulse_resolved_events(
        target=ble,
        duration_s=2.0,
        harvest_events=[HarvestPulseEvent(0.0, 2.0, 1.0)],
        buffer_config=DEFAULT_WEARABLE_BUFFER,
        initial_buffer_soc=0.60,
        active_window_s_range=(0.10, 0.90),
    )
    assert rep_empty_win.active_window_scheduled_bursts == 0
    assert rep_empty_win.active_window_burst_success_rate is None
    assert json.loads(json.dumps(rep_empty_win.active_window_burst_success_rate)) is None

    # Active window straddling burst at t=1.0..1.004 ([0.5, 1.002]) -> denominator & numerator matched
    rep_straddle, _ = simulate_pulse_resolved_events(
        target=ble,
        duration_s=2.0,
        harvest_events=[HarvestPulseEvent(0.0, 2.0, 1.0)],
        buffer_config=DEFAULT_WEARABLE_BUFFER,
        initial_buffer_soc=0.60,
        active_window_s_range=(0.50, 1.002),
    )
    assert rep_straddle.active_window_scheduled_bursts == 1
    assert rep_straddle.active_window_successful_bursts == 0
    assert rep_straddle.partial_end_bursts >= 1
    assert rep_straddle.active_window_burst_success_rate == 0.0

    # Cold-start warmup classification distinguishes QUALIFIED_WITH_WARMUP from QUALIFIED
    sprinting, faults = load_profile(REPO_ROOT / "configs" / "sprinting.yaml")
    res_sprint_bypass = run_simulation(replace(sprinting, bypass_to_sense=True), faults=faults)
    ble_sprint = next(
        p for p in res_sprint_bypass.wearable_pulse_qualification if p.target_name == "BLE Beacon Bursts (1 Hz)"
    )
    assert ble_sprint.classification == "QUALIFIED_WITH_WARMUP"
    assert ble_sprint.cold_start_missed_bursts == 38
    assert ble_sprint.operational_missed_bursts == 0

    # Precharged wakeup semantics: precharged_already_awake=True vs False
    rep_awake, _ = simulate_pulse_resolved_events(
        target=ble,
        duration_s=2.0,
        harvest_events=[],
        buffer_config=DEFAULT_WEARABLE_BUFFER,
        initial_buffer_soc=0.60,
        precharged_already_awake=True,
    )
    rep_must_boot, _ = simulate_pulse_resolved_events(
        target=ble,
        duration_s=2.0,
        harvest_events=[],
        buffer_config=DEFAULT_WEARABLE_BUFFER,
        initial_buffer_soc=0.60,
        precharged_already_awake=False,
    )
    assert rep_awake.cold_boots == 0 and rep_awake.startup_energy_mj == 0.0
    assert rep_must_boot.cold_boots == 1 and math.isclose(rep_must_boot.startup_energy_mj, 1.20)


def test_strict_validation_bounds_and_active_window() -> None:
    """Validate finite inputs, initial SoC, and active_window_s_range consistently."""
    ble = _ble_target()
    for bad_dur in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            simulate_pulse_resolved_events(target=ble, duration_s=bad_dur, harvest_events=[])

    for bad_soc in (-0.01, 1.01, float("nan")):
        with pytest.raises(ValueError):
            simulate_pulse_resolved_events(
                target=ble, duration_s=2.0, harvest_events=[], initial_buffer_soc=bad_soc
            )

    for bad_win in ((-0.1, 1.0), (0.0, 2.5), (1.5, 1.0), (0.0, float("nan"))):
        with pytest.raises(ValueError):
            simulate_pulse_resolved_events(
                target=ble,
                duration_s=2.0,
                harvest_events=[],
                active_window_s_range=bad_win,
            )


def test_independent_analytical_and_rk4_reference_agreement() -> None:
    """Validate event_driven & grid solvers against independent closed-form and RK4 references."""
    ble = _ble_target()

    # 1. Ideal capacitor (R_esr = 0): phase-shifted harvest pulses + threshold-adjacent start
    ideal_buf = ElectricalBufferConfig(
        capacitance_f=0.002,
        v_max_v=5.0,
        v_min_cutoff_v=1.8,
        esr_ohm=0.0,
        max_discharge_current_ma=25.0,
        regulator_efficiency=0.88,
        leakage_power_mw=0.005,
    )
    # Phase-shifted harvest pulses crossing burst edges
    phase_events_raw = [(0.13 + 0.5 * k, 0.19 + 0.5 * k, 3.2) for k in range(16)]
    phase_events = [HarvestPulseEvent(s, e, p) for s, e, p in phase_events_raw]

    # Start just above V_start = 2.4 V (threshold-adjacent!)
    init_soc_adj = (2.42 / 5.0) ** 2
    ev_ideal, _ = simulate_pulse_resolved_events(
        target=ble,
        duration_s=8.0,
        harvest_events=phase_events,
        buffer_config=ideal_buf,
        initial_buffer_soc=init_soc_adj,
    )
    an_ideal = analytical_ideal_capacitor_solve(
        target=ble,
        duration_s=8.0,
        harvest_intervals=phase_events_raw,
        buf=ideal_buf,
        initial_buffer_soc=init_soc_adj,
    )
    assert ev_ideal.successful_bursts == an_ideal.successful_bursts
    assert ev_ideal.missed_bursts == an_ideal.missed_bursts
    assert ev_ideal.classification == an_ideal.classification
    assert math.isclose(ev_ideal.load_delivered_mj, an_ideal.load_delivered_mj, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(ev_ideal.final_voltage_v, an_ideal.final_voltage_v, rel_tol=1e-5, abs_tol=1e-5)

    # 2. Non-zero ESR + RK4 ODE independent reference
    esr_buf = ElectricalBufferConfig(
        capacitance_f=0.002,
        v_max_v=5.0,
        v_min_cutoff_v=1.8,
        esr_ohm=8.0,
        max_discharge_current_ma=25.0,
        regulator_efficiency=0.88,
        leakage_power_mw=0.005,
    )
    ev_esr, _ = simulate_pulse_resolved_events(
        target=ble,
        duration_s=6.0,
        harvest_events=phase_events,
        buffer_config=esr_buf,
        initial_buffer_soc=0.52,
    )
    rk4_esr = independent_rk4_esr_solve(
        target=ble,
        duration_s=6.0,
        harvest_intervals=phase_events_raw,
        buf=esr_buf,
        initial_buffer_soc=0.52,
    )
    assert ev_esr.successful_bursts == rk4_esr.successful_bursts
    assert ev_esr.classification == rk4_esr.classification
    assert math.isclose(ev_esr.load_delivered_mj, rk4_esr.load_delivered_mj, rel_tol=1e-3, abs_tol=1e-4)
    assert math.isclose(ev_esr.esr_loss_mj, rk4_esr.esr_loss_mj, rel_tol=5e-3, abs_tol=1e-4)
    assert math.isclose(ev_esr.final_voltage_v, rk4_esr.final_voltage_v, rel_tol=1e-4, abs_tol=1e-4)

    # 3. Constant-current ODE trajectory conservation check
    cc_ref = independent_rk4_esr_solve(
        target=ble,
        duration_s=4.0,
        harvest_intervals=[(0.0, 4.0, 0.5)],
        buf=esr_buf,
        initial_buffer_soc=0.60,
        constant_current_a=0.006,
    )
    assert cc_ref.successful_bursts == 4
    assert cc_ref.esr_loss_mj > 0.0
    assert cc_ref.classification == "QUALIFIED"

    # Analytical constant-current capacitor law check: V_oc(t) = V0 - (I/C)*t when P_harv=P_leak=0
    cc_no_leak_buf = replace(esr_buf, leakage_power_mw=0.0)
    cc_single_target = replace(ble, idle_power_mw=0.0, burst_duration_s=0.010, repetition_interval_s=1.0)
    i_cc = 0.010
    v0 = math.sqrt(0.60) * cc_no_leak_buf.v_max_v
    cc_exact = independent_rk4_esr_solve(
        target=cc_single_target,
        duration_s=0.010,
        harvest_intervals=[],
        buf=cc_no_leak_buf,
        initial_buffer_soc=0.60,
        constant_current_a=i_cc,
    )
    expected_v_end = v0 - (i_cc / cc_no_leak_buf.capacitance_f) * 0.010
    assert math.isclose(cc_exact.final_voltage_v, expected_v_end, rel_tol=1e-7, abs_tol=1e-7)


def test_phase_shifted_multi_grid_convergence() -> None:
    """Discretization cross-check converges across dt_s on non-aligned phase-shifted bursts."""
    non_aligned_target = LoadTarget(
        name="Non-Aligned Pulsed Load",
        category="sensing",
        active_power_mw=12.0,
        idle_power_mw=0.004,
        duty_cycle=0.0089,
        burst_duration_s=0.0033,  # 3.3 ms non-grid-aligned burst
        repetition_interval_s=0.370,
        description="3.3 ms bursts every 370 ms with phase-shifted harvest pulses.",
        rail="wearable",
        startup_cost_mj=0.50,
        min_operating_voltage_v=2.0,
        startup_voltage_v=2.3,
    )
    events_raw = [(0.011 + 0.41 * k, 0.064 + 0.41 * k, 5.5) for k in range(12)]
    events = [HarvestPulseEvent(s, e, p) for s, e, p in events_raw]
    buf = ElectricalBufferConfig(
        capacitance_f=0.002,
        v_max_v=5.0,
        v_min_cutoff_v=1.8,
        esr_ohm=4.5,
        max_discharge_current_ma=25.0,
        regulator_efficiency=0.88,
        leakage_power_mw=0.005,
    )

    ref_ev, _ = simulate_pulse_resolved_events(
        target=non_aligned_target,
        duration_s=5.0,
        harvest_events=events,
        buffer_config=buf,
        initial_buffer_soc=0.50,
    )

    errs = []
    for dt_s in (0.002, 0.001, 0.0005, 0.00025):
        g_rep = simulate_pulse_resolved_grid(
            target=non_aligned_target,
            duration_s=5.0,
            dt_s=dt_s,
            harvest_events=events,
            buffer_config=buf,
            initial_buffer_soc=0.50,
        )
        assert g_rep.successful_bursts == ref_ev.successful_bursts
        errs.append((dt_s, abs(g_rep.final_voltage_v - ref_ev.final_voltage_v)))

    # Voltage trajectory error at finest grid (0.25 ms) is sub-millivolt and improves over 2 ms
    assert errs[-1][1] < 5e-4
    assert errs[-1][1] <= errs[0][1] + 1e-6


def test_within_grid_causality_packet_before_harvest() -> None:
    """Within a 10 ms grid cell [10 ms, 20 ms), a burst at 15-17 ms MUST NOT use harvest from 18-20 ms."""
    target_15_17 = LoadTarget(
        name="Causal Edge Packet",
        category="wireless",
        active_power_mw=15.0,
        idle_power_mw=0.0,
        duty_cycle=0.002 / 0.015,
        burst_duration_s=0.002,
        repetition_interval_s=0.015,  # Burst 0 at 0-2 ms, Burst 1 at 15-17 ms
        description="2 ms bursts at 0-2 ms and 15-17 ms.",
        rail="wearable",
        startup_cost_mj=0.50,
        min_operating_energy_mj=1.0,
        min_operating_voltage_v=2.0,
        startup_voltage_v=2.4,
    )
    buf = ElectricalBufferConfig(
        capacitance_f=0.001,
        v_max_v=5.0,
        v_min_cutoff_v=1.8,
        esr_ohm=1.0,
        max_discharge_current_ma=25.0,
        regulator_efficiency=0.90,
        leakage_power_mw=0.0,
    )
    # Harvest arrives ONLY at 18-20 ms (10 mJ total, enough for boot + burst if it were earlier!)
    late_harvest = [HarvestPulseEvent(0.018, 0.020, 5000.0)]

    ev_rep, _ = simulate_pulse_resolved_events(
        target=target_15_17,
        duration_s=0.020,
        harvest_events=late_harvest,
        buffer_config=buf,
        initial_buffer_soc=0.0,
        active_window_s_range=(0.010, 0.020),
    )
    gr_rep = simulate_pulse_resolved_grid(
        target=target_15_17,
        duration_s=0.020,
        dt_s=0.010,  # Single cell [0.010, 0.020) contains BOTH 15-17 ms burst and 18-20 ms harvest!
        harvest_events=late_harvest,
        buffer_config=buf,
        initial_buffer_soc=0.0,
        active_window_s_range=(0.010, 0.020),
    )

    for rep in (ev_rep, gr_rep):
        assert rep.active_window_scheduled_bursts == 1
        assert rep.active_window_successful_bursts == 0
        assert rep.successful_bursts == 0
        assert rep.cold_start_missed_bursts == 2
        assert rep.load_delivered_mj == 0.0
        assert rep.classification == "INSUFFICIENT"
        # Harvest still charges the capacitor *after* the failed 15-17 ms burst
        assert rep.final_buffer_energy_mj > 5.0

    # Strict resolution check also rejects coarse grid step
    with pytest.raises(ValueError, match="cannot resolve"):
        simulate_pulse_resolved_grid(
            target=target_15_17,
            duration_s=0.020,
            dt_s=0.010,
            harvest_events=late_harvest,
            buffer_config=buf,
            initial_buffer_soc=0.0,
            require_fine_resolution=True,
        )


def test_partial_window_without_warmup_not_labeled_warmup() -> None:
    """10 complete bursts + 0 cold misses + 1 truncated final burst must NEVER be labeled QUALIFIED_WITH_WARMUP."""
    target = LoadTarget(
        name="10+1 Boundary Packet",
        category="sensing",
        active_power_mw=5.0,
        idle_power_mw=0.0,
        duty_cycle=0.004,
        burst_duration_s=0.004,
        repetition_interval_s=0.100,
        description="4 ms packet every 100 ms.",
        rail="wearable",
        startup_cost_mj=0.50,
        min_operating_energy_mj=1.0,
        min_operating_voltage_v=2.0,
        startup_voltage_v=2.3,
    )
    # 1.001 s -> 10 complete packets at 0.0, 0.1, ..., 0.9 + 1 truncated 1 ms packet at [1.000, 1.001)
    # Win success rate = 10/11 = 0.90909 (>= 0.90), cold misses = 0!
    harvest = [HarvestPulseEvent(0.0, 1.001, 2.0)]
    buf_ideal = ElectricalBufferConfig(
        capacitance_f=0.002,
        v_max_v=5.0,
        v_min_cutoff_v=1.8,
        esr_ohm=0.0,
        max_discharge_current_ma=25.0,
        regulator_efficiency=0.90,
        leakage_power_mw=0.001,
    )
    buf_esr = replace(buf_ideal, esr_ohm=2.5)

    ev_rep, _ = simulate_pulse_resolved_events(
        target=target,
        duration_s=1.001,
        harvest_events=harvest,
        buffer_config=buf_esr,
        initial_buffer_soc=0.60,
    )
    gr_rep = simulate_pulse_resolved_grid(
        target=target,
        duration_s=1.001,
        dt_s=0.001,
        harvest_events=harvest,
        buffer_config=buf_esr,
        initial_buffer_soc=0.60,
    )
    an_rep = analytical_ideal_capacitor_solve(
        target=target,
        duration_s=1.001,
        harvest_intervals=[(0.0, 1.001, 2.0)],
        buf=buf_ideal,
        initial_buffer_soc=0.60,
    )
    rk4_rep = independent_rk4_esr_solve(
        target=target,
        duration_s=1.001,
        harvest_intervals=[(0.0, 1.001, 2.0)],
        buf=buf_esr,
        initial_buffer_soc=0.60,
    )

    for rep in (ev_rep, gr_rep, an_rep, rk4_rep):
        assert rep.successful_bursts == 10
        assert rep.cold_start_missed_bursts == 0
        assert rep.operational_missed_bursts == 0
        assert rep.partial_end_bursts == 1
        assert rep.classification == "PARTIAL_WINDOW"

    # Mixed case with >= 90% success rate: 1 genuine warmup miss + 19 complete + 1 trailing partial
    # (19/21 = 90.5% >= 90%) -> MUST downgrade to DEGRADED rather than QUALIFIED_WITH_WARMUP.
    # 100 mW starting at 0.020 s supplies 8.0 mJ (> E_start = 5.29 mJ) before t = 0.100 s.
    cold_plus_partial_harv = [HarvestPulseEvent(0.020, 2.001, 100.0)]
    mixed_rep, _ = simulate_pulse_resolved_events(
        target=target,
        duration_s=2.001,
        harvest_events=cold_plus_partial_harv,
        buffer_config=buf_esr,
        initial_buffer_soc=0.0,
    )
    assert mixed_rep.cold_start_missed_bursts == 1
    assert mixed_rep.successful_bursts == 19
    assert mixed_rep.partial_end_bursts == 1
    assert mixed_rep.active_window_burst_success_rate >= 0.90
    assert mixed_rep.classification == "DEGRADED"
