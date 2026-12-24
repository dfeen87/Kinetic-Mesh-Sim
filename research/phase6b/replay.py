"""Deterministic input fixture and existing-core integration smoke report.

Run from the repository root via PYTHONPATH=src python research/phase6b/replay.py.
This report is not a governance qualification or hardware experiment.
"""
import json
from dataclasses import asdict

from kinetic_mesh.models import DEFAULT_WEARABLE_BUFFER
from kinetic_mesh.plugins.aerospace_scenarios import PROFILES, generate_scenario, core_inputs
from kinetic_mesh.scheduler import compare_schedulers


def run() -> dict:
    rows = []
    for profile in PROFILES:
        scenario = generate_scenario(profile, seed=42, horizon_ms=20_000)
        inputs = scenario.report()
        events, specs = core_inputs(scenario)
        comparison = compare_schedulers(
            duration_s=20.0, harvest_events=events, tasks=specs,
            buffer_config=DEFAULT_WEARABLE_BUFFER, initial_buffer_soc=0.25,
            precharged_already_awake=False, record_traces=False,
        )
        metrics = {}
        for key, result in (("fixed_periodic", comparison.fixed),
                            ("energy_aware", comparison.energy_aware)):
            metrics[key] = {
                "arrived": result.tasks_arrived,
                "completed": result.tasks_completed,
                "shed": result.tasks_shed,
                "interrupted": result.tasks_interrupted,
                "brownouts": result.brownout_count,
                "total_harvested_j": result.total_harvested_j,
                "conservation_residual_j": result.conservation_residual_j,
            }
        rows.append({
            "profile": profile,
            "scenario_sha256": inputs["scenario_sha256"],
            "interval_rows": len(scenario.intervals),
            "input_budget": inputs["input_budget"],
            "existing_core_integration_smoke": metrics,
        })
    zero = generate_scenario("rest_zero_harvest", seed=42, horizon_ms=20_000)
    zero_events, zero_specs = core_inputs(zero)
    cold = compare_schedulers(
        duration_s=20.0, harvest_events=zero_events, tasks=zero_specs,
        buffer_config=DEFAULT_WEARABLE_BUFFER, initial_buffer_soc=0.0,
        precharged_already_awake=False, record_traces=False,
    )
    return {
        "zero_charge_zero_harvest_control": {
            "initial_buffer_soc": 0.0,
            "arrived": cold.fixed.tasks_arrived,
            "fixed_completed": cold.fixed.tasks_completed,
            "adaptive_completed": cold.energy_aware.tasks_completed,
            "fixed_conservation_residual_j": cold.fixed.conservation_residual_j,
            "adaptive_conservation_residual_j": cold.energy_aware.conservation_residual_j,
        },
        "schema": "kinetic-mesh.phase6b.synthetic-input-evidence.1",
        "scope": "OFFLINE_SYNTHETIC_NONCRITICAL_WEARABLE_ONLY",
        "authority": "NONE",
        "seed": 42,
        "horizon_ms": 20_000,
        "buffer": asdict(DEFAULT_WEARABLE_BUFFER),
        "initial_buffer_soc": 0.25,
        "precharged_already_awake": False,
        "note": "Fixture validation and unchanged-core integration only; no aerospace or governance qualification.",
        "scenarios": rows,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
