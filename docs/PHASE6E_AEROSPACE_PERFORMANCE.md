# Phase 6E — Prepared immutable fixture and host performance

**Scope:** Offline synthetic noncritical civilian wearable computation research.
This is a local host software optimization, not an MCU/GPU benchmark, aerospace
hardware performance measurement, flight-control, life-support, clinical or
device safety qualification.

## A.6 — Performance hypothesis and preservation obligations

The Phase 6D compound-failure campaign performs 3,072 independent reset-snapshot
comparisons. In the reference implementation, each synthetic observation generator
and each advisory call independently validates/regenerates the same static scenario,
computes its full canonical JSON, and hashes it. This costs repeated serialization
of unchanged interval and job tables. The reference was profiled before changes
on one selected profile and eight fault masks (192 rows), using cProfile. The
profile showed 1,154 scenario canonical-JSON calls, 384 scenario validation calls,
and 384 core certifier calls; scenario canonical serialization occupied roughly
2.025 s cumulative of 2.514 s campaign cumulative time in that specific profiled
run. These instrumented timings are diagnostic, not wall-clock benchmarks.

Optimize only the static scenario preparation: validate and regenerate once,
retain a freshly generated frozen context and its SHA-256, and bind two pure
callbacks (scenario evidence fixture generation and advisory evaluation).
Every advisory invocation still checks job identity, time, evidence binding,
source count/health, freshness, declared dependency overlap, uncertainty and
deadline eligibility. The existing (unprepared) entrypoint remains available.

The optimization **does not** cache eligibility, a decision, evidence intervals,
an authority token, a certificate, a mutable kernel, or a core certifier output.
No changes to the original simulator, native runtime, policy thresholds, V5
model parameters, or existing release evidence. Both core certifier calls per
snapshot remain executed and preserved, as do state/semantic correspondence
checks and independent finite eligibility oracle. No certificate is dispatched.
The prepared context is in-process immutable model data, not a security boundary
against a malicious Python process.

### Correspondence condition

Let S be a valid canonical scenario and H its deterministic digest. The reference
assess(S,j,t,E) first regenerates S and recomputes H. The prepared path computes
S,H at construction, retains its own regenerated immutable copy, then evaluates
the same function on each (j,t,E). Since the core predicate and serialization
are identical, if S is the same immutable context and input E is unchanged,
output records should be byte-identical. This is a conditional software
reasoning argument, not an unrestricted proof over malicious mutation of
interpreter state. Test invalid contexts, cross-scenario evidence, per-call
fault changes and the original complete finite campaign.

## Reproduction

```bash
# Optimized default, prints deterministic compact summary:
python -m kinetic_mesh.plugins.aerospace_fault_lab --summary
# Reference path, same observable result:
python -m kinetic_mesh.plugins.aerospace_fault_lab --summary --reference
# Three alternating whole-campaign benchmark pairs:
PYTHONPATH=src python research/phase6e/benchmark.py --repetitions 3
PYTHONPATH=src python -m pytest -q tests/test_aerospace_phase6a.py tests/test_aerospace_phase6b.py tests/test_aerospace_phase6c.py tests/test_aerospace_phase6d.py tests/test_aerospace_phase6e.py
```

The benchmark warms both paths using the same profiled subset, interleaves
reference/prepared order by pair, invokes gc.collect() before each timed full
campaign and uses perf_counter_ns. All 3,072 row records and full report are
compared canonically for every pair; additionally compare the compact output
to the immutable Phase 6D archived summary. Benchmark telemetry is variable
and kept separate from deterministic research summaries. Never use a host
timing as evidence of an MCU deadline, power draw or energy savings. No GPU
or hardware timing has been measured.

## Source and evidence map

- `src/kinetic_mesh/plugins/aerospace_governance.py`: prepare_advisory and the
  shared underlying evaluator; original entrypoint continues validating.
- `src/kinetic_mesh/plugins/aerospace_fault_lab.py`: optimized default/reference
  toggle; candidate conditions and certifier calls unchanged.
- `tests/test_aerospace_phase6e.py`: per-call reference correspondence,
  invalid input/context binding, no result-cache promotion, direct full
  campaign comparison to original archived summary.
- `research/phase6e/benchmark.py`: diagnostic paired host benchmark.
- `research/phase6e/host_performance_observation.json`: actual host telemetry
  and full campaign hash; timings not reproducibility targets.
- `research/phase6e/manifest.json`: exact source/evidence hashes for this phase.

Phase 6F final integrated qualification and optional Studio presentation
remain pending.

## Observed host performance and correspondence

Linux x86-64, CPython 3.12.16, seed 42. Three matched whole-campaign pairs,
each containing all 3,072 independent reset snapshots. Timing in seconds
(rounded only for this table; JSON retains nanoseconds).

| Pair | Order | Reference s | Prepared s | Full report correspondence |
|---|---|---:|---:|---|
| 1 | Reference, prepared | 12.5400 | 1.0706 | Byte-identical |
| 2 | Prepared, reference | 12.9428 | 1.0233 | Byte-identical |
| 3 | Reference, prepared | 13.5677 | 1.1315 | Byte-identical |

Median reference = 12.942783220 s. Median prepared = 1.070609384 s.
Ratio of median elapsed times = **12.0891740848x** on this host and workload.
This is a descriptive within-environment benchmark, not an inference about
other machines, GPU kernels or embedded device performance.

The paired cProfile subset included 192 snapshots each. Observed static scenario
validation calls: 384 -> 1; scenario canonical-JSON calls: 1,154 -> 5;
core certify_admission calls: **384 -> 384**. No core calls were removed.
All three pairs reproduced the original full row SHA-256
`812105b1168263d6c83638bfca548633ce3c58ad03e67f5f7ac6aa0f56c20679`.
Every complete canonical report (including all 3,072 rows) matched its
reference path byte-for-byte, and compact summaries matched the committed
Phase 6D reference. All fault, advisory/core veto, noninterference and
negative availability results remain intact. No timing is included in
the deterministic 6D ledger.

## Local qualification checkpoint

190 focused Phase 6A–6E tests passed (31 + 62 + 37 + 42 + 18), zero failed.
One unrelated installed pytest/anyio deprecation warning. A separate direct full
3,072-row reference/prepared comparison in the suite also matched the archived
6D compact summary. No full repository regression or hosted CI result is
represented by this checkpoint.

Phase 6C and 6D manifests refer to their frozen historical commits. Their
advisory and fault-lab source digests are intentionally superseded by the
two current source digests in the Phase 6E manifest; no historical evidence
or manifest was rewritten. Verify historical files at their respective commits.
