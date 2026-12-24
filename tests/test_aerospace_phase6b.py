"""Phase 6B finite input fixtures, exact accounting and adapter correspondence."""
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import random
from pathlib import Path
import subprocess
import sys

import pytest

from kinetic_mesh.plugins.aerospace_scenarios import (
    MAX_HORIZON_MS, MAX_SEED, PROFILES, SLOT_MS, SOURCE, TASKS,
    core_inputs, generate_scenario,
)
from kinetic_mesh.scheduler import _generate_job_arrivals, compare_schedulers

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", PROFILES)
@pytest.mark.parametrize("horizon", [1, 249, 250, 251, 999, 1000, 20_000])
def test_interval_partition_and_exact_budget(name, horizon):
    scene = generate_scenario(name, seed=42, horizon_ms=horizon)
    assert scene.intervals[0].start_ms == 0
    assert scene.intervals[-1].end_ms == horizon
    assert len(scene.intervals) == (horizon + SLOT_MS - 1) // SLOT_MS
    assert all(a.end_ms == b.start_ms for a, b in zip(scene.intervals, scene.intervals[1:]))
    assert all(0 < i.end_ms - i.start_ms <= SLOT_MS and i.power_uw >= 0
               for i in scene.intervals)
    oracle = sum((min(i.end_ms, horizon) - max(i.start_ms, 0)) * i.power_uw
                 for i in scene.intervals)
    assert scene.report()["input_budget"]["supplied_harvest_energy_nj"] == oracle


@pytest.mark.parametrize("seed", [0, 1, 42, 12345, MAX_SEED])
def test_equal_energy_different_timing_and_attenuation(seed):
    a = generate_scenario("steady_wearable", seed=seed)
    b = generate_scenario("intermittent_wearable", seed=seed)
    c = generate_scenario("attenuated_wearable", seed=seed)
    z = generate_scenario("rest_zero_harvest", seed=seed)
    for offset in range(0, len(a.intervals), 4):
        x, y, w = (s.intervals[offset:offset+4] for s in (a, b, c))
        assert sum(i.energy_nj for i in x) == sum(i.energy_nj for i in y)
        assert y[0].power_uw == 4 * x[0].power_uw
        assert all(i.power_uw == 0 for i in y[1:])
        assert all(i.power_uw == j.power_uw * 600 // 1000 for i, j in zip(w, y))
    assert all(i.energy_nj == 0 for i in z.intervals)
    assert a.arrivals == b.arrivals == c.arrivals == z.arrivals


@pytest.mark.parametrize("name", PROFILES)
def test_deterministic_prefix_unchanged_and_no_global_rng(name):
    before = random.getstate()
    small = generate_scenario(name, seed=42, horizon_ms=551)
    large = generate_scenario(name, seed=42, horizon_ms=1700)
    same = generate_scenario(name, seed=42, horizon_ms=551)
    assert small.canonical_json() == same.canonical_json()
    assert small.report()["scenario_sha256"] == hashlib.sha256(small.canonical_json()).hexdigest()
    for i, j in zip(small.intervals, large.intervals):
        assert (i.start_ms, i.power_uw) == (j.start_ms, j.power_uw)
        assert i.end_ms == min(j.end_ms, 551)
    assert random.getstate() == before
    assert small.source_classification == SOURCE
    assert small.authority == "NONE"


@pytest.mark.parametrize("horizon", [1, 199, 200, 201, 500, 501, 700, 20_000, 20_001])
def test_core_adapter_matches_independent_arrival_enumeration(horizon):
    scene = generate_scenario("steady_wearable", horizon_ms=horizon)
    events, tasks = core_inputs(scene)
    # Compare exact integer energy integral to the core float input integral.
    assert sum((e.end_s - e.start_s) * e.power_mw / 1000 for e in events) == pytest.approx(
        sum(i.energy_nj for i in scene.intervals) * 1e-9, abs=1e-12
    )
    for original, converted in zip(TASKS, tasks):
        assert converted.task_duration_s == pytest.approx(original.active_ms / 1000)
        assert converted.energy_j == pytest.approx(original.active_energy_nj / 1_000_000_000)
    # Independent integer formula for number with complete deadline windows.
    expected = sum(max(0, (horizon-t.deadline_ms)//t.period_ms + 1) for t in TASKS)
    actual = [a for a in scene.arrivals if a.complete_deadline_window]
    assert len(actual) == expected
    core = _generate_job_arrivals(tasks, horizon / 1000)
    assert len(core) == expected
    for a, b in zip(actual, core):
        # IDs for generated arrivals can differ when a previous deadline is
        # truncated. Compare task identity, release and absolute deadline.
        assert a.task_id == b.spec.task_id
        assert a.release_ms / 1000 == pytest.approx(b.arrival_s)
        assert a.absolute_deadline_ms / 1000 == pytest.approx(b.abs_deadline_s)
    assert scene.report()["input_budget"]["window_truncated_jobs"] == len(scene.arrivals)-expected


@pytest.mark.parametrize("seed,horizon", [(True, 1000), (-1, 1000), (MAX_SEED+1, 1000),
                                         (0, True), (0, 0), (0, 1.0), (0, MAX_HORIZON_MS+1)])
def test_bounds(seed, horizon):
    with pytest.raises(ValueError):
        generate_scenario("steady_wearable", seed=seed, horizon_ms=horizon)


def test_unknown_frozen_and_modified_inputs_rejected():
    with pytest.raises(ValueError):
        generate_scenario("flight_control")
    scene = generate_scenario("steady_wearable")
    with pytest.raises(FrozenInstanceError):
        scene.authority = "ALLOW"
    with pytest.raises(ValueError):
        core_inputs(replace(scene, authority="ALLOW"))
    with pytest.raises(ValueError):
        core_inputs(replace(scene, intervals=scene.intervals[:-1]))
    with pytest.raises(ValueError):
        core_inputs(replace(scene, intervals=(replace(scene.intervals[0], start_ms=False),
                                              *scene.intervals[1:])))
    out = scene.report()
    out["intervals"][0]["power_uw"] = 999999
    assert scene.report()["intervals"][0]["power_uw"] != 999999


def test_horizon_max_bounded():
    scene = generate_scenario("intermittent_wearable", seed=MAX_SEED, horizon_ms=MAX_HORIZON_MS)
    assert len(scene.intervals) == 480
    assert len(scene.arrivals) == 330
    assert len(scene.canonical_json()) < 200_000


def test_cli_determinism_and_failures():
    cmd = [sys.executable, "-m", "kinetic_mesh.plugins.aerospace_scenarios"]
    args = ["--scenario", "intermittent_wearable", "--seed", "42", "--horizon-ms", "1000"]
    a = subprocess.run(cmd+args, cwd=ROOT, capture_output=True, check=True)
    b = subprocess.run(cmd+args, cwd=ROOT, capture_output=True, check=True)
    assert a.stdout == b.stdout
    assert json.loads(a.stdout)["authority"] == "NONE"
    bad = subprocess.run(cmd+["--scenario","rest_zero_harvest","--horizon-ms","0"],
                         cwd=ROOT, capture_output=True)
    assert bad.returncode == 2
    assert not bad.stdout


def test_core_default_never_loads_scenarios():
    code = ("import kinetic_mesh; import kinetic_mesh.cli; import sys;"
            "assert 'kinetic_mesh.plugins.aerospace_scenarios' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


@pytest.mark.parametrize("name", PROFILES)
def test_existing_scheduler_smoke_conservation(name):
    scene = generate_scenario(name, seed=42, horizon_ms=20_000)
    events, specs = core_inputs(scene)
    result = compare_schedulers(duration_s=scene.horizon_ms/1000,
                                harvest_events=events, tasks=specs,
                                initial_buffer_soc=0.25,
                                precharged_already_awake=False,
                                record_traces=False)
    budget = scene.report()["input_budget"]
    for metrics in (result.fixed, result.energy_aware):
        assert metrics.tasks_arrived == budget["complete_deadline_window_jobs"]
        assert metrics.tasks_completed + metrics.tasks_shed + metrics.tasks_interrupted == metrics.tasks_arrived
        assert metrics.total_harvested_j == pytest.approx(budget["supplied_harvest_energy_nj"]*1e-9, abs=1e-12)
        assert abs(metrics.conservation_residual_j) < 1e-10

def test_no_credit_for_zero_initial_energy_and_zero_harvest():
    scene = generate_scenario("rest_zero_harvest", seed=42)
    events, specs = core_inputs(scene)
    result = compare_schedulers(duration_s=20.0, harvest_events=events, tasks=specs,
                                initial_buffer_soc=0.0, precharged_already_awake=False,
                                record_traces=False)
    for metrics in (result.fixed, result.energy_aware):
        assert metrics.tasks_arrived == 55
        assert metrics.tasks_completed == 0
        assert metrics.total_harvested_j == 0
        assert metrics.useful_energy_j == 0
        assert abs(metrics.conservation_residual_j) < 1e-10
