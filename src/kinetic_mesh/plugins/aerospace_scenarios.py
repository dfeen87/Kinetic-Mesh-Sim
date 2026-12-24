"""Phase 6B: deterministic synthetic input fixtures for civilian wearables.

These are abstract research inputs, not spacecraft environments or measured
human/flight data. No flight, life-support, clinical, or hardware controls.
No task is executed and no admission decision is produced.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from types import MappingProxyType
from typing import Sequence, TYPE_CHECKING

from kinetic_mesh.plugins.aerospace_assurance import PLUGIN_ID, SCOPE

if TYPE_CHECKING:
    from kinetic_mesh.pulse import HarvestPulseEvent
    from kinetic_mesh.scheduler import ScheduledTaskSpec

SCHEMA = "kinetic-mesh.aerospace-synthetic-scenario.1"
SOURCE = "ASSUMED_SYNTHETIC_NOT_MEASURED"
SLOT_MS = 250
BLOCK_SLOTS = 4
MAX_HORIZON_MS = 120_000
MAX_SEED = 2**32 - 1


@dataclass(frozen=True, slots=True)
class Profile:
    scenario_id: str
    description: str
    # Activity-pattern multiplier per half-open slot, followed by abstract
    # attenuation. These are declared test coefficients, not physics models.
    pattern: tuple[int, int, int, int]
    attenuation_permille: int


PROFILES = MappingProxyType({
    "steady_wearable": Profile(
        "steady_wearable", "Synthetic steady low-power motion", (1, 1, 1, 1), 1000),
    "intermittent_wearable": Profile(
        "intermittent_wearable", "Same block energy concentrated in one interval",
        (4, 0, 0, 0), 1000),
    "attenuated_wearable": Profile(
        "attenuated_wearable", "Illustrative 40% modeled supply reduction",
        (4, 0, 0, 0), 600),
    "rest_zero_harvest": Profile(
        "rest_zero_harvest", "Explicit no-harvest control", (0, 0, 0, 0), 1000),
})


@dataclass(frozen=True, slots=True)
class TaskTemplate:
    task_id: str
    name: str
    category: str
    peak_power_uw: int
    active_ms: int
    period_ms: int
    deadline_ms: int
    priority: int
    startup_nj: int
    overhead_nj: int
    idle_power_uw: int
    minimum_voltage_mv: int
    startup_voltage_mv: int

    @property
    def active_energy_nj(self) -> int:
        # 1 microwatt * 1 millisecond = 1 nanojoule, exactly.
        return self.peak_power_uw * self.active_ms


# All workloads are noncritical simulated local logging or sample processing.
# The values are illustrative fixture parameters, not measured equipment.
TASKS = (
    TaskTemplate("motion_log", "Local wearable motion log", "sensing",
                 3000, 4, 500, 200, 3, 200_000, 2_000, 2, 1900, 2300),
    TaskTemplate("ambient_log", "Local noncritical ambient observation", "sensing",
                 2000, 5, 2000, 500, 2, 200_000, 2_000, 2, 1900, 2300),
    TaskTemplate("summary_compute", "Local offline summary calculation", "inference",
                 5000, 10, 4000, 1000, 1, 200_000, 3_000, 2, 1900, 2300),
)


@dataclass(frozen=True, slots=True)
class Interval:
    start_ms: int
    end_ms: int
    power_uw: int
    @property
    def energy_nj(self) -> int:
        return (self.end_ms - self.start_ms) * self.power_uw


@dataclass(frozen=True, slots=True)
class Arrival:
    job_id: int
    task_id: str
    release_ms: int
    absolute_deadline_ms: int
    active_energy_nj: int
    complete_deadline_window: bool


@dataclass(frozen=True, slots=True)
class Scenario:
    schema: str
    plugin_id: str
    scope: str
    source_classification: str
    authority: str
    qualification_status: str
    profile: Profile
    seed: int
    horizon_ms: int
    intervals: tuple[Interval, ...]
    tasks: tuple[TaskTemplate, ...]
    arrivals: tuple[Arrival, ...]

    def canonical_payload(self) -> dict:
        result = asdict(self)
        # Derived quantities are integer arithmetic, not a simulation result.
        result["intervals"] = [
            {**asdict(i), "energy_nj": i.energy_nj} for i in self.intervals
        ]
        result["tasks"] = [
            {**asdict(t), "active_energy_nj": t.active_energy_nj} for t in self.tasks
        ]
        included = [a for a in self.arrivals if a.complete_deadline_window]
        result["input_budget"] = {
            "supplied_harvest_energy_nj": sum(i.energy_nj for i in self.intervals),
            "sum_active_requested_energy_nj": sum(a.active_energy_nj for a in included),
            "sum_active_requested_energy_excludes_overhead": True,
            "released_jobs": len(self.arrivals),
            "complete_deadline_window_jobs": len(included),
            "window_truncated_jobs": len(self.arrivals) - len(included),
            "slot_ms": SLOT_MS,
        }
        return result

    def canonical_json(self) -> bytes:
        return json.dumps(self.canonical_payload(), sort_keys=True,
                          separators=(",", ":"), ensure_ascii=True,
                          allow_nan=False).encode("utf-8")

    def report(self) -> dict:
        result = self.canonical_payload()
        result["scenario_sha256"] = hashlib.sha256(self.canonical_json()).hexdigest()
        return result


def _bounded_int(name: str, value: int, lower: int, upper: int) -> int:
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"{name} must be an integer in [{lower}, {upper}]")
    return value


def _block_power_uw(seed: int, block: int) -> int:
    # Counter-based deterministic variation shared by all profiles: no global
    # RNG, no wall clock dependence, and extending a horizon preserves prefix.
    material = f"{SCHEMA}|{seed}|{block}".encode("ascii")
    return 100 + int.from_bytes(hashlib.sha256(material).digest()[:4], "big") % 81


def generate_scenario(scenario_id: str, *, seed: int = 42,
                      horizon_ms: int = 20_000) -> Scenario:
    """Generate exact, causal half-open input intervals and periodic arrivals."""
    if type(scenario_id) is not str or scenario_id not in PROFILES:
        raise ValueError("Unsupported synthetic profile")
    seed = _bounded_int("seed", seed, 0, MAX_SEED)
    horizon_ms = _bounded_int("horizon_ms", horizon_ms, 1, MAX_HORIZON_MS)
    # Own nested value objects as well as the top-level frozen container.
    # Returned fixtures must not share mutable-by-introspection dataclass
    # identities with the template registry or another prepared context.
    profile = replace(PROFILES[scenario_id])
    tasks = tuple(replace(task) for task in TASKS)
    intervals = []
    for index, start in enumerate(range(0, horizon_ms, SLOT_MS)):
        power = (_block_power_uw(seed, index // BLOCK_SLOTS)
                 * profile.pattern[index % BLOCK_SLOTS]
                 * profile.attenuation_permille // 1000)
        intervals.append(Interval(start, min(start + SLOT_MS, horizon_ms), power))

    raw = []
    for task in tasks:
        # Model every release strictly before the observation horizon. The core
        # only admits arrivals with a complete deadline window; preserve both
        # populations explicitly, without classifying truncated as failed.
        for release in range(0, horizon_ms, task.period_ms):
            raw.append((release, -task.priority, task))
    raw.sort(key=lambda item: (item[0], item[1], item[2].task_id))
    arrivals = tuple(
        Arrival(index, task.task_id, release, release + task.deadline_ms,
                task.active_energy_nj, release + task.deadline_ms <= horizon_ms)
        for index, (release, _, task) in enumerate(raw)
    )
    return Scenario(SCHEMA, PLUGIN_ID, SCOPE, SOURCE, "NONE",
                    "SIMULATED_INPUT_FIXTURE_ONLY", profile, seed, horizon_ms,
                    tuple(intervals), tasks, arrivals)


def core_inputs(scenario: Scenario) -> tuple[
    tuple["HarvestPulseEvent", ...], tuple["ScheduledTaskSpec", ...]
]:
    """Convert a canonical fixture to existing core input types, never execute.

    Reject mixed/modified objects before adapting. The core itself remains final
    execution authority; this function does not invoke a scheduler or device.
    """
    if type(scenario) is not Scenario:
        raise ValueError("Expected a generated Scenario")
    try:
        expected = generate_scenario(
            scenario.profile.scenario_id, seed=scenario.seed, horizon_ms=scenario.horizon_ms
        )
        # Canonical comparison also distinguishes JSON booleans from integer 0/1.
        if scenario.canonical_json() != expected.canonical_json():
            raise ValueError("Modified or inconsistent synthetic scenario")
    except (AttributeError, TypeError, OverflowError) as exc:
        raise ValueError("Malformed synthetic scenario") from exc
    # Adapt the freshly regenerated immutable values rather than caller data.
    scenario = expected
    from kinetic_mesh.pulse import HarvestPulseEvent
    from kinetic_mesh.scheduler import ScheduledTaskSpec

    events = tuple(
        HarvestPulseEvent(i.start_ms / 1000, i.end_ms / 1000, i.power_uw / 1000)
        for i in scenario.intervals
    )
    tasks = tuple(
        ScheduledTaskSpec(
            task_id=t.task_id, name=t.name, category=t.category,
            energy_j=t.active_energy_nj * 1e-9, peak_power_w=t.peak_power_uw * 1e-6,
            period_s=t.period_ms / 1000, deadline_s=t.deadline_ms / 1000,
            priority=t.priority, utility_weight=1.0,
            startup_cost_j=t.startup_nj * 1e-9,
            execution_overhead_j=t.overhead_nj * 1e-9,
            min_operating_voltage_v=t.minimum_voltage_mv / 1000,
            startup_voltage_v=t.startup_voltage_mv / 1000,
            idle_power_w=t.idle_power_uw * 1e-6,
        )
        for t in scenario.tasks
    )
    return events, tasks


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True, choices=tuple(PROFILES))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizon-ms", type=int, default=20_000)
    args = parser.parse_args(argv)
    try:
        result = generate_scenario(args.scenario, seed=args.seed, horizon_ms=args.horizon_ms)
        print(json.dumps(result.report(), sort_keys=True, indent=2, allow_nan=False))
    except ValueError as exc:
        parser.exit(2, f"Scenario rejected: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
