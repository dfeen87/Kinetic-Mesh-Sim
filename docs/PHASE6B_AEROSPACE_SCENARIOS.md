# Phase 6B — Synthetic civilian noncritical wearable scenario inputs

**Scope:** Optional, offline fixtures for exploratory civilian crew-wearable telemetry
research. These are abstract workload/supply patterns, not actual spacecraft conditions,
human-subject measurements, calibrated microgravity or material-response models.
No flight-control, propulsion, clinical, life-support, actuation, device certification,
or hardware performance claims. No governance decision is made in Phase 6B.

This extension adds reproducible inputs to the unchanged Kinetic-Mesh-Sim circuit
and scheduler interfaces. It does not alter any v0.5.0 model, calibration, artifacts,
native runtime or default entry point. All constants in the extension are explicitly
**ASSUMED_SYNTHETIC_NOT_MEASURED**. A hypothetical environmental attenuation is a
stress-test coefficient, not a physical humidity, pressure or radiation law.

## A.3 — Model definitions

Let the horizon be H integer milliseconds (1 <= H <= 120,000). Slots of nominal length
250 ms partition [0,H) without overlapping; the last slot is truncated if needed.
Four slots form a nominal 1 s block. For block index b and seed s, define base
power in microwatts as q(s,b)=100+u(s,b) mod 81, where u is the unsigned integer
obtained from the first four bytes of SHA-256 of the ASCII string
`kinetic-mesh.aerospace-synthetic-scenario.1|s|b`. This is a deterministic
counter-based fixture generator, not a stochastic physical model. It neither
consumes global RNG state nor includes wall time. Common block values are reused
across profiles; extending the horizon preserves the previously defined power
prefix.

For profile p with integer pattern m[p,k] and attenuation a[p] in permille,
slot power is P[p,k] = floor(q(s,floor(k/4)) * m[p,k mod 4] * a[p]/1000).
Energy E[p,k] = P[p,k] * (end_ms - start_ms) nanojoules exactly.
Total input energy is the sum over all slots. A complete block has equal
energy in the steady and intermittent profiles; a partial block need not.
The attenuated profile has a 600 permille multiplier with downward integer
rounding. The zero-harvest control has no input power.

| Synthetic fixture | Pattern | Attenuation |
|---|---|---|
| steady_wearable | [1,1,1,1] | 1000 |
| intermittent_wearable | [4,0,0,0] | 1000 |
| attenuated_wearable | [4,0,0,0] | 600 |
| rest_zero_harvest | [0,0,0,0] | 1000 |

These profiles isolate temporal concentration and assumed supply attenuation.
They are **not** NASA specifications or models of an actual cabin.

The same three noncritical local task templates are used in every fixture:

| Task | Peak uW | Active ms | Energy nJ | Period ms | Relative deadline ms | Priority |
|---|---:|---:|---:|---:|---:|---:|
| Local motion log | 3000 | 4 | 12000 | 500 | 200 | 3 |
| Noncritical ambient log | 2000 | 5 | 10000 | 2000 | 500 | 2 |
| Offline summary calculation | 5000 | 10 | 50000 | 4000 | 1000 | 1 |

Additional assumed per-template startup 200000 nJ, execution overhead 2000 or
3000 nJ, idle 2 uW, minimum voltage 1900 mV, startup voltage 2300 mV are
NOT measured, and are separate from active requested work. These synthetic
voltages/powers serve solely to exercise the existing simulator. Every release
r=k*period strictly before H is retained, and its absolute deadline is r+d.
Complete deadline windows satisfy r+d <= H; all other releases are marked
window-truncated, never counted as deadline misses. The count for a task is
max(0, floor((H-d)/period)+1). Same arrivals are shared across profiles.

## Interface

`generate_scenario` returns immutable value objects, canonical JSON and SHA-256
record digest. The digest covers canonical JSON excluding the digest field.
`core_inputs` rejects a modified/mixed fixture by regenerating and comparing
canonical data, and converts exact ms/uW/nJ units into the original core's
seconds/mW/joules. It returns data only, never invokes an actuator, scheduler,
or execution authorization. The existing simulator's final admission
authority remains unchanged. The explicit CLI is:

```bash
python -m kinetic_mesh.plugins.aerospace_scenarios --scenario steady_wearable --seed 42 --horizon-ms 20000
python -m kinetic_mesh.plugins.aerospace_scenarios --scenario intermittent_wearable --seed 42 --horizon-ms 20000
PYTHONPATH=src python research/phase6b/replay.py
PYTHONPATH=src python -m pytest -q tests/test_aerospace_phase6a.py tests/test_aerospace_phase6b.py
```

## Observed synthetic fixture evidence (seed 42, 20 s)

Every profile contains 80 non-overlapping slots, 55 complete deadline-window
jobs, 0 truncated releases and 0.830 mJ of **active** requested workload energy
(excluding overhead/startup/regulation/leakage). The energy sums are exact
integer arithmetic:

| Profile | Supplied energy mJ |
|---|---:|
| steady_wearable | 2.796 |
| intermittent_wearable | 2.796 |
| attenuated_wearable | 1.67575 |
| rest_zero_harvest | 0 |

The unchanged existing fixed-periodic and energy-aware schedulers were also
exercised in a local integration smoke check with the assumed default wearable
buffer (5 mF), SoC=0.25, not initially awake. Both completed 55/55 in each
fixture, including the zero-harvest control: completion in these runs cannot
establish self-sustainability because initial charge is a confounder.
The independent zero-charge, zero-harvest control must report zero completed
jobs; see committed JSON for actual outcomes. No policy advantage is claimed.
The eight precharged policy executions closed their modeled energy ledger within
1e-10 J. These checks establish scenario adapter correspondence only; governance
and comparative fault qualification in Phase 6C/6D remain pending.

## Files and traceability

- `src/kinetic_mesh/plugins/aerospace_scenarios.py`: generator, typed immutable
  scenario, canonical serialization, strict adapter, explicit CLI.
- `tests/test_aerospace_phase6b.py`: boundary, deterministic prefix, matched
  energy, denominator, adapter, zero-harvest, canonical integrity and isolation checks.
- `research/phase6b/replay.py`: deterministic fixture/integration evidence script.
- `research/phase6b/scenario_evidence.json`: observed synthetic result data.
- `research/phase6b/manifest.json`: digest of additive Phase 6B artifacts.

**Appendix A status:** 6B bounded synthetic-input and core-interface laboratory
implemented; 6C advisory governance, 6D compound-failure comparative tests,
6E performance and 6F final integrated qualification remain PENDING QUALIFICATION.

## Local verification checkpoint

Phase 6A and 6B focused suites: 93 passed, 0 failed (31 Phase 6A, 62 Phase 6B).
One unrelated installed pytest/anyio deprecation warning. Two executions of
the replay script in the same Linux environment yielded byte-identical JSON.
The maximum absolute conservation residual across the eight precharged smoke
executions was 3.365363543395006e-16 J, and the two zero-energy control
executions each completed 0/55 with residual 0 J. No full-suite or hosted CI
claim is made by this checkpoint.
