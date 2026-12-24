"""Verification tests for energy conservation, fault isolation, moisture monotonicity, and load budgets."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from kinetic_mesh.cli import main as cli_main
from kinetic_mesh.failure_modes import (
    FaultConfig,
    inject_ankle_coupler_disconnect,
    inject_board_contamination,
    inject_cracked_bus,
    inject_teng_cell_fault,
)
from kinetic_mesh.models import LoadTarget
from kinetic_mesh.simulator import load_profile, run_simulation

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATHS = [
    REPO_ROOT / "configs" / "walking.yaml",
    REPO_ROOT / "configs" / "sprinting.yaml",
    REPO_ROOT / "configs" / "basketball_cut.yaml",
    REPO_ROOT / "configs" / "sweat_degraded.yaml",
]


@pytest.mark.parametrize("config_path", CONFIG_PATHS, ids=lambda p: p.stem)
@pytest.mark.parametrize("offload_mode", ["direct", "inductive"])
def test_conservation_invariant_across_profiles_and_modes(
    config_path: Path, offload_mode: str
) -> None:
    """Output energy must never exceed harvested energy, and every stage must have efficiency <= 1.0."""
    profile, faults = load_profile(config_path)
    result = run_simulation(profile, offload_mode=offload_mode, faults=faults)  # type: ignore[arg-type]

    result.verify_conservation()
    assert result.total_mechanical_input_j > 0.0
    assert 0.0 <= result.regulated_output_j <= result.offload_intake_j
    assert result.offload_intake_j <= result.offload_delivered_j
    assert (
        result.offload_delivered_j + result.retained_stored_j + result.useful_bypass_j
        <= result.routed_j + 1e-12
    )
    assert result.routed_j <= result.rectified_j + 1e-12
    assert result.rectified_j <= result.total_raw_harvested_j + 1e-12
    assert result.total_raw_harvested_j <= result.total_mechanical_input_j + 1e-12

    assert 0.0 <= result.end_to_end_efficiency <= 1.0
    assert 0.0 <= result.harvest_to_output_efficiency <= 1.0

    for layer in result.layers:
        accounted = (
            layer.output_energy_j
            + layer.useful_bypass_j
            + layer.retained_energy_j
            + layer.loss_energy_j
        )
        assert math.isclose(accounted, layer.input_energy_j, rel_tol=1e-12, abs_tol=1e-12)
        assert 0.0 <= layer.efficiency <= 1.0
        assert layer.loss_energy_j >= 0.0

    total_losses_mj = sum(result.waterfall_losses_mj.values())
    accounted_mj = (result.useful_energy_j + result.retained_stored_j) * 1000.0
    assert math.isclose(
        total_losses_mj + accounted_mj,
        result.total_mechanical_input_j * 1000.0,
        rel_tol=1e-9,
        abs_tol=1e-9,
    )


@pytest.mark.parametrize("fault_mode", ["open", "short"])
def test_single_teng_cell_fault_isolation(fault_mode: str) -> None:
    """Disabling one modular TENG panel cell reduces output proportionally without bus collapse."""
    profile, _ = load_profile(REPO_ROOT / "configs" / "sprinting.yaml")
    baseline = run_simulation(profile, offload_mode="direct", faults=FaultConfig())

    faulted_cfg = inject_teng_cell_fault(
        FaultConfig(), zone="upper_arms", cell_index=1, mode=fault_mode  # type: ignore[arg-type]
    )
    faulted = run_simulation(profile, offload_mode="direct", faults=faulted_cfg)

    # upper_arms has 4 modular cells -> disabling 1 cell preserves exactly 3/4 of that zone
    base_upper = baseline.zone_contributions_mj["teng:upper_arms"]
    fault_upper = faulted.zone_contributions_mj["teng:upper_arms"]
    assert math.isclose(fault_upper / base_upper, 0.75, rel_tol=1e-9)

    # Neighboring TENG zones and piezoelectric zones remain completely online
    for zone_key in (
        "teng:thighs",
        "teng:torso_side_panels",
        "teng:inner_knee",
        "teng:shoulder_seams",
        "piezo:heel",
        "piezo:knees",
    ):
        assert math.isclose(
            faulted.zone_contributions_mj[zone_key],
            baseline.zone_contributions_mj[zone_key],
            rel_tol=1e-9,
        )

    # Overall regulated output remains healthy (> 90% of baseline)
    assert 0.90 * baseline.regulated_output_j < faulted.regulated_output_j < baseline.regulated_output_j


def test_dual_bus_redundancy_and_ankle_coupler_isolation() -> None:
    """Single leg-bus fracture keeps suit online; ankle disconnect isolates suit while shoe stays active."""
    profile, _ = load_profile(REPO_ROOT / "configs" / "sprinting.yaml")
    baseline = run_simulation(profile, offload_mode="direct", faults=FaultConfig())

    one_bus_cracked = inject_cracked_bus(FaultConfig(), bus_name="left_leg_bus", severity=1.0)
    res_one_crack = run_simulation(profile, offload_mode="direct", faults=one_bus_cracked)
    assert 0.0 < res_one_crack.routed_j < baseline.routed_j

    ankle_open = inject_ankle_coupler_disconnect(FaultConfig(), disconnected=True)
    res_ankle_open = run_simulation(profile, offload_mode="direct", faults=ankle_open)
    # Suit energy is blocked cleanly at the disconnected ankle coupler, but shoe piezo remains online
    routing_layer = next(l for l in res_ankle_open.layers if l.stage_name == "conductive_routing")
    assert routing_layer.breakdown["suit_delivered_j"] == 0.0
    assert routing_layer.breakdown["shoe_delivered_j"] > 0.0
    assert res_ankle_open.regulated_output_j > 0.0


def test_sweat_and_humidity_monotonicity() -> None:
    """Higher humidity strictly lowers unencapsulated TENG output; encapsulation mitigates loss."""
    base_profile, _ = load_profile(REPO_ROOT / "configs" / "walking.yaml")
    unencapsulated = replace(base_profile, encapsulation_protection=0.0, sweat_level=0.30)

    humidities = [0.10, 0.30, 0.50, 0.70, 0.90]
    teng_outputs = [
        run_simulation(replace(unencapsulated, humidity_rh=rh), faults=FaultConfig()).teng_raw_j
        for rh in humidities
    ]
    assert all(earlier > later for earlier, later in zip(teng_outputs, teng_outputs[1:]))

    sweats = [0.05, 0.35, 0.65, 0.95]
    sweat_outputs = [
        run_simulation(replace(unencapsulated, sweat_level=sw), faults=FaultConfig()).teng_raw_j
        for sw in sweats
    ]
    assert all(earlier > later for earlier, later in zip(sweat_outputs, sweat_outputs[1:]))

    # Hydrophobic encapsulation preserves substantially more TENG energy at high moisture
    humid_unencap = replace(base_profile, humidity_rh=0.90, sweat_level=0.85, encapsulation_protection=0.0)
    humid_encap = replace(base_profile, humidity_rh=0.90, sweat_level=0.85, encapsulation_protection=0.78)
    assert (
        run_simulation(humid_encap, faults=FaultConfig()).teng_raw_j
        > run_simulation(humid_unencap, faults=FaultConfig()).teng_raw_j
    )


def test_direct_vs_inductive_offload_tradeoff() -> None:
    """Direct contact excels in clean conditions; inductive resists surface dirt/moisture."""
    profile, _ = load_profile(REPO_ROOT / "configs" / "sprinting.yaml")
    clean = FaultConfig()
    res_direct_clean = run_simulation(profile, offload_mode="direct", faults=clean)
    res_ind_clean = run_simulation(profile, offload_mode="inductive", faults=clean)
    assert res_direct_clean.regulated_output_j > res_ind_clean.regulated_output_j

    dirty_pad = inject_board_contamination(
        FaultConfig(), dirt_level=0.75, moisture_level=0.65, alignment_error=0.05
    )
    res_direct_dirty = run_simulation(profile, offload_mode="direct", faults=dirty_pad)
    res_ind_dirty = run_simulation(profile, offload_mode="inductive", faults=dirty_pad)
    assert res_ind_dirty.regulated_output_j > res_direct_dirty.regulated_output_j


def test_load_budget_sanity() -> None:
    """Realistic milliwatt loads evaluate cleanly on isolated rails; high-wattage loads fail."""
    walking, _ = load_profile(REPO_ROOT / "configs" / "walking.yaml")
    sprinting, _ = load_profile(REPO_ROOT / "configs" / "sprinting.yaml")

    res_walk = run_simulation(walking, offload_mode="direct")
    res_sprint = run_simulation(sprinting, offload_mode="direct")

    assert res_sprint.board_rail_energy_j > res_walk.board_rail_energy_j
    assert res_sprint.board_rail_window_avg_power_mw > res_walk.board_rail_window_avg_power_mw
    assert 0.1 < res_walk.regulated_avg_power_mw < 2.0
    assert 1.0 < res_sprint.regulated_avg_power_mw < 15.0

    # Without bypass_to_sense, wearable rail is strictly 0.0 mW during exercise
    assert res_sprint.wearable_rail_energy_j == 0.0
    assert all(c.feasible is False for c in res_sprint.wearable_load_checks)

    # With bypass_to_sense enabled, wearable rail powers low-draw BLE & env sensing causally
    res_sprint_bypass = run_simulation(replace(sprinting, bypass_to_sense=True), offload_mode="direct")
    wear_checks = {c.target_name: c for c in res_sprint_bypass.wearable_load_checks}
    assert wear_checks["BLE Beacon Bursts (1 Hz)"].feasible is True
    assert wear_checks["Environmental Sensor Polling"].feasible is True

    # Board rail supports low-power offload loads during its window
    sprint_board_checks = {c.target_name: c for c in res_sprint.board_load_checks}
    assert sprint_board_checks["Board Asset/ID BLE Beacon"].feasible is True
    assert sprint_board_checks["Board Indicator LED (Continuous)"].feasible is True

    # Explicitly reject unrealistic smartphone/grid-scale loads (Section 8 realism check)
    unrealistic = [
        LoadTarget(
            name="Smartphone Fast Charge",
            category="unrealistic",
            active_power_mw=5000.0,
            duty_cycle=1.0,
            description="5 W consumer smartphone charge benchmark (expected infeasible).",
            rail="board",
        )
    ]
    res_check_unrealistic = run_simulation(sprinting, offload_mode="direct", targets=unrealistic)
    assert res_check_unrealistic.load_checks[0].feasible is False
    assert res_check_unrealistic.load_checks[0].achievable_duty_cycle < 0.01


def test_cli_and_waterfall_plot_generation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI generates waterfall PNG and valid JSON output cleanly."""
    plot_file = tmp_path / "energy_waterfall.png"
    rc = cli_main(
        [
            "--config",
            str(REPO_ROOT / "configs" / "sprinting.yaml"),
            "--offload",
            "direct",
            "--plot",
            "--plot-path",
            str(plot_file),
        ]
    )
    assert rc == 0
    assert plot_file.exists()
    assert plot_file.stat().st_size > 5000

    capsys.readouterr()
    rc_json = cli_main(
        [
            "--config",
            str(REPO_ROOT / "configs" / "basketball_cut.yaml"),
            "--offload",
            "inductive",
            "--json",
        ]
    )
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["offload_mode"] == "inductive"
    assert payload["profile"]["name"] == "basketball_cut"
    assert len(payload["layers"]) == 7
