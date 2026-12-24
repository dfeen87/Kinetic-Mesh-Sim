"""Regression tests for V2 physical qualification, strict accounting, and fault resilience."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from kinetic_mesh.cli import main as cli_main
from kinetic_mesh.failure_modes import FaultConfig, inject_cracked_bus
from kinetic_mesh.models import (
    EPS,
    EnergyConservationError,
    LayerMetrics,
    LoadTarget,
)
from kinetic_mesh.simulator import load_profile, run_simulation
from kinetic_mesh.temporal import simulate_timeseries

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_over_unity_raises_energy_conservation_error() -> None:
    """2.0 J output from 1.0 J input must raise EnergyConservationError rather than clamping."""
    with pytest.raises(EnergyConservationError):
        LayerMetrics.from_energies(
            layer_index=3,
            stage_name="illegal_gain_stage",
            description="Impossible over-unity stage",
            input_energy_j=1.0,
            output_energy_j=2.0,
            duration_s=10.0,
        )

    # Zero input with non-zero output also raises
    with pytest.raises(EnergyConservationError):
        LayerMetrics.from_energies(
            layer_index=3,
            stage_name="zero_in_positive_out",
            description="Energy from nothing",
            input_energy_j=0.0,
            output_energy_j=0.01,
            duration_s=10.0,
        )

    # Non-finite or negative values raise immediately
    for bad_val in (-0.1, float("nan"), float("inf")):
        with pytest.raises(EnergyConservationError):
            LayerMetrics.from_energies(
                layer_index=3,
                stage_name="invalid_value",
                description="Invalid physical input",
                input_energy_j=1.0,
                output_energy_j=bad_val,
                duration_s=10.0,
            )


def test_zero_input_returns_zero_efficiency_without_nan() -> None:
    """Zero input with zero output produces clean 0.0 efficiency (never NaN or ZeroDivisionError)."""
    layer = LayerMetrics.from_energies(
        layer_index=4,
        stage_name="idle_stage",
        description="Idle stage",
        input_energy_j=0.0,
        output_energy_j=0.0,
        duration_s=60.0,
    )
    assert layer.efficiency == 0.0
    assert layer.loss_energy_j == 0.0
    assert math.isfinite(layer.avg_power_mw)


def test_sensor_bypass_reconciles_in_pmu_ledger_and_not_counted_as_loss() -> None:
    """Bypass energy is explicitly separated from storage_loss_j and closes the PMU equation."""
    profile, faults = load_profile(REPO_ROOT / "configs" / "sprinting.yaml")
    bypass_profile = replace(profile, bypass_to_sense=True)

    res_no_bypass = run_simulation(profile, offload_mode="direct", faults=faults)
    res_bypass = run_simulation(bypass_profile, offload_mode="direct", faults=faults)

    assert res_no_bypass.useful_bypass_j == 0.0
    # 0.40 mW max bypass * 600 s * 0.95 pass efficiency = 0.228 J
    assert math.isclose(res_bypass.useful_bypass_j, 0.228, rel_tol=1e-6)

    # Closed PMU balance: input_to_pmu_j == stored_delta_j + useful_bypass_j + storage_loss_j + offload_delivered_j
    rhs = (
        res_bypass.retained_stored_j
        + res_bypass.useful_bypass_j
        + res_bypass.storage_loss_j
        + res_bypass.offload_delivered_j
    )
    assert math.isclose(res_bypass.routed_j, rhs, rel_tol=1e-12, abs_tol=EPS)

    # Crucial check: enabling bypass REDUCES or avoids inflating storage loss rather than counting 0.228 J as loss
    assert res_bypass.storage_loss_j < res_no_bypass.storage_loss_j
    assert res_bypass.useful_energy_j == pytest.approx(
        res_bypass.useful_bypass_j + res_bypass.regulated_output_j, rel=1e-12, abs=EPS
    )
    # Layer 5 metrics reflect bypass explicitly without dumping it into loss_energy_j
    storage_layer = next(l for l in res_bypass.layers if l.stage_name == "hybrid_storage")
    assert math.isclose(storage_layer.useful_bypass_j, res_bypass.useful_bypass_j, abs_tol=EPS)
    assert math.isclose(storage_layer.retained_energy_j, res_bypass.retained_stored_j, abs_tol=EPS)
    assert math.isclose(storage_layer.loss_energy_j, res_bypass.storage_loss_j, abs_tol=EPS)


def test_dual_bus_severed_produces_strict_finite_json_and_fault_state(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Severing both conductive buses produces finite metrics, ISOLATED_TOTAL_BUS_LOSS, and strict JSON."""
    profile, _ = load_profile(REPO_ROOT / "configs" / "sprinting.yaml")
    both_severed = inject_cracked_bus(
        inject_cracked_bus(FaultConfig(), "left_leg_bus"), "right_leg_bus"
    )
    result = run_simulation(profile, offload_mode="direct", faults=both_severed)

    assert result.fault_state == "ISOLATED_TOTAL_BUS_LOSS"
    routing_layer = next(l for l in result.layers if l.stage_name == "conductive_routing")
    assert routing_layer.breakdown["suit_delivered_j"] == 0.0
    assert routing_layer.breakdown["shoe_delivered_j"] > 0.0
    assert routing_layer.breakdown["bus_open_circuit"] == 1.0
    assert "effective_bus_ohm" not in routing_layer.breakdown

    strict_json = result.to_json()
    parsed = json.loads(strict_json)
    assert parsed["fault_state"] == "ISOLATED_TOTAL_BUS_LOSS"

    capsys.readouterr()
    rc = cli_main(
        [
            "--config",
            str(REPO_ROOT / "configs" / "sprinting.yaml"),
            "--crack-bus",
            "left_leg_bus",
            "--crack-bus",
            "right_leg_bus",
            "--json",
        ]
    )
    assert rc == 0
    cli_parsed = json.loads(capsys.readouterr().out)
    assert cli_parsed["fault_state"] == "ISOLATED_TOTAL_BUS_LOSS"


def test_unknown_bus_names_raise_value_error(tmp_path: Path) -> None:
    """Unknown conductive bus names must fail with ValueError across Python API, YAML, and CLI."""
    with pytest.raises(ValueError, match="Unknown"):
        FaultConfig(cracked_buses=["phantom_bus"])

    with pytest.raises(ValueError, match="Unknown"):
        inject_cracked_bus(FaultConfig(), bus_name="chest_bus")

    bad_yaml = tmp_path / "bad_bus.yaml"
    bad_yaml.write_text(
        "name: bad_bus\nduration_s: 60\nfaults:\n  cracked_buses:\n    - invalid_bus\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown"):
        load_profile(bad_yaml)

    with pytest.raises(ValueError, match="Unknown"):
        cli_main(
            [
                "--config",
                str(REPO_ROOT / "configs" / "walking.yaml"),
                "--crack-bus",
                "nonexistent_bus",
            ]
        )


def test_yaml_humidity_and_sweat_overrides_propagate_and_appear_in_metadata(tmp_path: Path) -> None:
    """YAML humidity & sweat_factor overrides validate [0,1], affect TENG output, and log in JSON."""
    dry_yaml = tmp_path / "dry_override.yaml"
    wet_yaml = tmp_path / "wet_override.yaml"

    dry_yaml.write_text(
        """
name: dry_override
duration_s: 300
garment_and_environment:
  encapsulation_protection: 0.0
faults:
  humidity: 0.15
  sweat_factor: 0.10
""",
        encoding="utf-8",
    )
    wet_yaml.write_text(
        """
name: wet_override
duration_s: 300
garment_and_environment:
  encapsulation_protection: 0.0
faults:
  humidity: 0.90
  sweat_factor: 0.85
""",
        encoding="utf-8",
    )

    p_dry, f_dry = load_profile(dry_yaml)
    p_wet, f_wet = load_profile(wet_yaml)
    res_dry = run_simulation(p_dry, faults=f_dry)
    res_wet = run_simulation(p_wet, faults=f_wet)

    assert res_dry.teng_raw_j > res_wet.teng_raw_j
    assert res_wet.effective_parameters["humidity_rh"] == pytest.approx(0.90)
    assert res_wet.effective_parameters["sweat_factor"] == pytest.approx(0.85)
    assert res_wet.effective_parameters["humidity_override_applied"] is True
    assert res_wet.effective_parameters["sweat_override_applied"] is True
    assert (
        res_wet.effective_parameters["teng_moisture_attenuation_factor"]
        < res_dry.effective_parameters["teng_moisture_attenuation_factor"]
    )

    # Out-of-range humidity override must raise ValueError
    invalid_yaml = tmp_path / "invalid_humidity.yaml"
    invalid_yaml.write_text(
        "name: bad_rh\nduration_s: 60\nfaults:\n  humidity: 1.45\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_profile(invalid_yaml)


def test_temporal_feasibility_catches_brownout_despite_sufficient_average_power() -> None:
    """A bursty waveform with >1x required average power still logs brownouts from empty buffer & startup cost."""
    target = LoadTarget(
        name="Bursty Sensor",
        category="sensing",
        active_power_mw=2.0,
        duty_cycle=0.5,  # 1.0 mW average draw -> requires 20 mJ over 20 s
        description="Test load requiring 1.0 mW continuous draw and 4 mJ cold-boot cost.",
        startup_cost_mj=4.0,
        min_operating_energy_mj=2.0,
    )
    dt_s = 0.05
    n_steps = 400  # 20.0 s total
    trace_mw = [0.0] * n_steps
    # Deliver two 15 mJ bursts at t=0.5 s and t=12.0 s -> 30 mJ total (1.5 mW avg > 1.0 mW req!)
    # Note: energy (mJ) = power (mW) * dt_s (s)
    trace_mw[10] = 15.0 / dt_s
    trace_mw[240] = 15.0 / dt_s

    avg_power_mw = sum(trace_mw) / n_steps
    assert avg_power_mw > target.effective_power_mw  # Naive session-average says feasible!

    report = simulate_timeseries(
        target=target,
        duration_s=20.0,
        dt_s=dt_s,
        harvest_power_mw=trace_mw,
        initial_buffer_soc=0.0,
        acceptance_eff=1.0,
    )
    assert report.brownout_count >= 1
    assert report.uptime_fraction < 1.0
    assert report.classification in ("DUTY_CYCLED", "INSUFFICIENT")

    # If a single pulse is smaller than startup threshold and gap causes leakage, boot waits or fails
    tiny_startup_fail = LoadTarget(
        name="High Boot Cost Node",
        category="wireless",
        active_power_mw=1.0,
        duty_cycle=0.5,
        description="Boot cost larger than initial pulse.",
        startup_cost_mj=20.0,
        min_operating_energy_mj=5.0,
    )
    report_wait = simulate_timeseries(
        target=tiny_startup_fail,
        duration_s=20.0,
        dt_s=dt_s,
        harvest_power_mw=trace_mw,
        initial_buffer_soc=0.0,
        acceptance_eff=1.0,
    )
    # First 15 mJ pulse cannot cross 25 mJ threshold -> must wait 12 s for second pulse
    assert report_wait.uptime_fraction < 0.45
    assert report_wait.classification == "DUTY_CYCLED"


def test_mechanical_work_bound_and_non_overlapping_force_allocation() -> None:
    """Total zone harvest stays strictly bounded below athlete mechanical work with unity force splits."""
    for cfg_name in ("walking.yaml", "sprinting.yaml", "basketball_cut.yaml", "sweat_degraded.yaml"):
        profile, faults = load_profile(REPO_ROOT / "configs" / cfg_name)
        result = run_simulation(profile, offload_mode="direct", faults=faults)

        audit = result.force_allocation_audit
        assert audit["double_counting_prevented"] is True
        assert math.isclose(audit["heel_strike_partition_sum"], 1.0, abs_tol=EPS)
        assert math.isclose(audit["forefoot_push_partition_sum"], 1.0, abs_tol=EPS)
        assert math.isclose(audit["upper_limb_partition_sum"], 1.0, abs_tol=EPS)

        zone_sum_j = sum(result.zone_contributions_mj.values()) / 1000.0
        assert zone_sum_j <= result.total_mechanical_input_j + EPS
        assert zone_sum_j <= result.athlete_mechanical_work_budget_j + EPS
        assert result.total_mechanical_input_j <= result.athlete_mechanical_work_budget_j + EPS
        assert result.parameter_provenance["counts"]["measured"] == 0
        assert result.parameter_provenance["total_parameters"] >= 15


def test_wearable_loads_fail_causally_when_bypass_disabled() -> None:
    """Post-exercise ground offload energy MUST NEVER power wearable sensors during exercise."""
    sprinting, faults = load_profile(REPO_ROOT / "configs" / "sprinting.yaml")
    assert sprinting.bypass_to_sense is False

    res_no_bypass = run_simulation(sprinting, offload_mode="direct", faults=faults)
    assert res_no_bypass.wearable_rail_energy_j == 0.0
    assert res_no_bypass.board_rail_energy_j > 3.0

    # Every wearable target (including BLE!) must be INSUFFICIENT with 0% uptime when bypass is off
    for rep in res_no_bypass.wearable_temporal_feasibility:
        assert rep.rail == "wearable"
        assert rep.total_harvested_to_buffer_mj == 0.0
        assert rep.cold_boots == 0
        assert rep.uptime_fraction == 0.0
        assert rep.classification == "INSUFFICIENT"

    # Enabling bypass feeds ONLY useful_bypass_j (~0.38 mW) to the wearable rail, never board energy
    res_bypass = run_simulation(
        replace(sprinting, bypass_to_sense=True), offload_mode="direct", faults=faults
    )
    assert math.isclose(res_bypass.wearable_rail_energy_j, res_bypass.useful_bypass_j, abs_tol=EPS)
    wear_by_name = {r.target_name: r for r in res_bypass.wearable_temporal_feasibility}
    assert wear_by_name["BLE Beacon Bursts (1 Hz)"].classification == "CONTINUOUS"
    # 0.38 mW wearable bypass cannot power 0.531 mW combined telemetry continuously
    assert wear_by_name["Combined Telemetry Stack"].classification != "CONTINUOUS"


def test_board_rail_receives_power_only_during_offload_window() -> None:
    """Board loads stay off during exercise and receive energy strictly during offload_duration_s."""
    sprinting, _ = load_profile(REPO_ROOT / "configs" / "sprinting.yaml")
    res = run_simulation(sprinting, offload_mode="direct")

    max_board_duty_fraction = sprinting.offload_duration_s / (
        sprinting.duration_s + sprinting.offload_duration_s
    )
    for rep in res.board_temporal_feasibility:
        assert rep.rail == "board"
        assert math.isclose(rep.duration_s, sprinting.duration_s + sprinting.offload_duration_s)
        assert math.isclose(rep.active_window_s, sprinting.offload_duration_s)
        # Never claims uptime before the offload window starts
        assert rep.uptime_fraction <= max_board_duty_fraction + 1e-9
        assert rep.classification != "CONTINUOUS"
        assert rep.active_window_uptime_fraction > 0.95

    # With offload_duration_s == 0.0, nothing transfers to the board
    zero_offload = run_simulation(replace(sprinting, offload_duration_s=0.0), offload_mode="direct")
    assert zero_offload.board_rail_energy_j == 0.0
    assert zero_offload.offload_delivered_j == 0.0
    assert all(r.classification == "INSUFFICIENT" for r in zero_offload.board_temporal_feasibility)


def test_timeseries_rejects_mismatched_duration() -> None:
    """simulate_timeseries must reject traces whose step count * dt_s != duration_s."""
    target = LoadTarget(
        name="Test Load",
        category="sensing",
        active_power_mw=1.0,
        duty_cycle=1.0,
        description="Duration alignment test target",
    )
    with pytest.raises(ValueError, match="does not match requested duration_s"):
        simulate_timeseries(
            target=target,
            duration_s=30.0,
            dt_s=0.05,
            harvest_power_mw=[1.0] * 400,  # 20.0 s != 30.0 s
        )

    with pytest.raises(ValueError, match="integer multiple"):
        simulate_timeseries(
            target=target,
            duration_s=1.03,
            dt_s=0.05,
            harvest_power_mw=[1.0] * 21,
        )


def test_temporal_buffer_reports_overflow_startup_and_leakage() -> None:
    """Temporal report explicitly tracks buffer overflow, startup energy, and leakage with closed balance."""
    target = LoadTarget(
        name="Overflow Test Load",
        category="sensing",
        active_power_mw=0.5,
        duty_cycle=1.0,
        description="Load testing explicit buffer overflow, startup, and leakage accounting.",
        startup_cost_mj=2.0,
        min_operating_energy_mj=1.0,
    )
    dt_s = 0.05
    n_steps = 200  # 10.0 s
    trace_mw = [0.0] * n_steps
    # Inject a 20 mJ burst at step 5 into a 10 mJ buffer -> guarantees >= 10 mJ overflow!
    trace_mw[5] = 20.0 / dt_s

    report = simulate_timeseries(
        target=target,
        duration_s=10.0,
        dt_s=dt_s,
        harvest_power_mw=trace_mw,
        buffer_capacity_j=0.010,
        initial_buffer_soc=0.0,
        acceptance_eff=1.0,
        pmu_leakage_mw=0.10,
    )
    assert report.buffer_overflow_mj >= 10.0 - 1e-6
    assert report.startup_energy_consumed_mj >= 2.0 - 1e-9
    assert report.leakage_energy_mj > 0.0
    assert report.cold_boots >= 1

    final_mj = report.final_buffer_soc * 10.0
    reconciled_mj = (
        final_mj
        + report.total_load_consumed_mj
        + report.startup_energy_consumed_mj
        + report.leakage_energy_mj
        + report.buffer_overflow_mj
    )
    assert math.isclose(report.total_harvested_to_buffer_mj, reconciled_mj, rel_tol=1e-9, abs_tol=1e-9)
