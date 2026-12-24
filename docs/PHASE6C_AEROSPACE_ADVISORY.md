# Phase 6C — Evidence-aware advisory governance

**Scope:** Offline synthetic noncritical civilian wearable logging and computation
fixtures. This extension is not an aerospace qualification, safety controller,
flight/propulsion control, life-support system, clinical system, or hardware
interface. No physical energy data are present.

Inspired by AILEE's separation of observation, verification and authority,
Phase 6C is a pure sidecar: the original simulator and runtime do not import
or consume this module. Its positive output is RECOMMEND_ALLOW, meaning
**eligible for a separate core admission check**, not ALLOW, not a certificate,
not execution confirmation. Every record has authority=NONE,
core_admission_required=true and future_harvest_credit_nj=0. No reserve,
dispatch or command mutation API is exposed. No claim of OS/process isolation
or cryptographically authenticated evidence is made.

## Appendix A.4 — Conditional mathematical screen

For a Phase 6B canonical scenario with digest h, consider a generated job j
with release r, deadline d and active duration tau, at modeled time t. Only
jobs with complete deadline windows are eligible for evaluation. Latest start
is d-tau. A job not yet released is deferred; a job past its latest start is
denied. A truncated deadline window receives INSUFFICIENT_EVIDENCE rather
than a failure count.

Let the two required declared evidence sources be buffer_estimate and
ledger_estimate. A supplied observation carries binding h, source ID,
declared root set D, sample epoch s, health flag and an integer interval
[l,u] of *reported* available energy (nJ). Both observations must be well
formed, distinct, healthy, bound to h, synchronized to the same epoch,
and satisfy 0 <= t-s <= 250 ms. Declared dependency roots must have
empty intersection. This is **only a declaration-level check**, not a proof
of mathematical, physical or administrative independence. Omitted shared
roots, malicious/inaccurate observations and continuous between-sample
changes are not excluded.

The two intervals must overlap:
max(l1,l2) <= min(u1,u2). Otherwise evidence is contradictory.
Use the union envelope L=min(l1,l2), U=max(u1,u2), not an optimistic
intersection. Require U-L <= 100000 nJ (an arbitrary explicit synthetic
policy threshold, not a calibrated uncertainty bound).

The minimum energy **screen** C(j)=E_active+E_startup+E_execution_overhead,
obtained from the canonical Phase 6B task template, always includes the
listed startup cost in this screen regardless of assumed device wake state.
It is deliberately not the complete dynamic physics requirement: regulator,
ESR, idle/leakage, reserve, scheduling, voltage and current constraints
must still be checked by the original runtime. No future harvest is credited
and no available energy is inferred from the scenario's future input trace.

Define P = complete window AND r<=t<=d-tau AND valid healthy aligned
fresh evidence AND disjoint declared roots AND overlapping intervals AND
U-L<=100000 AND L>=C(j).
Within this advisory implementation:
- P => RECOMMEND_ALLOW (ELIGIBLE_FOR_CORE_CHECK).
- If evidence is valid but L<C(j), defer while slack remains, distinguishing
  U<C(j) from a straddling interval; deny at latest start.
- Missing, malformed, stale, future-dated, unaligned, unhealthy, shared
  dependency, conflicting and excessively uncertain evidence cannot yield
  RECOMMEND_ALLOW while the time window is valid.
- Timing/truncation guards take precedence over evidence failure reasons;
  these also cannot produce a positive recommendation.

The record binds policy version/hash, scenario hash, job ID, task ID,
evaluation/release/latest-start/deadline times, screen energy, union bounds,
recommendation and reason to a deterministic SHA-256 of canonical JSON.
Roots and sources are normalized by name. Valid evidence rows are retained;
malformed rows are deliberately not reserialized, only reason and
container count are reported. These hashes identify data, not signatures or
device attestations. Record immutability is a Python value constraint, not
protection against forged records or an adversarial process. No core
consumer recognizes the record as authority.

## Reproduce

```bash
python -m kinetic_mesh.plugins.aerospace_governance --demo
PYTHONPATH=src python research/phase6c/replay.py
PYTHONPATH=src python -m pytest -q tests/test_aerospace_phase6a.py tests/test_aerospace_phase6b.py tests/test_aerospace_phase6c.py
```

The demo returns 13 named synthetic witnesses. These cover one positive case,
energy insufficient/uncertain, dependency overlap, unhealthy, missing, future,
stale, contradictory, wide interval, before release, insufficient energy at
latest start and missed latest start. Demonstrations use supplied synthetic
energy declarations, not measurements or a replay of an energy buffer.

## Finite eligibility oracle

The independent conjunction oracle evaluates a Cartesian grid:
2 declared-root conditions x 2 health conditions x 3 freshness conditions x
2 alignment conditions x 5 energy regimes x 4 time positions = 480 cases.
The health dimension changes the second source; the time positions are before
release, release, latest start and just beyond latest start. The five energy
regimes are sufficient, insufficient, straddling, conflicting and wide.
The oracle determines only eligibility vs noneligibility independently of
the implementation's detailed disposition/reason. Actual named witnesses
and exact-boundary unit tests separately inspect detailed dispositions.

Observed counts from the committed replay:
| Disposition | Count |
|---|---:|
| RECOMMEND_ALLOW | 2 |
| RECOMMEND_DEFER | 122 |
| RECOMMEND_DENY | 122 |
| INSUFFICIENT_EVIDENCE | 234 |
| Total | 480 |

The oracle expected two positive cases; the implementation observed two,
with **zero eligibility mismatches** and no execution authority in any result.
This intentionally stress-heavy finite grid is not an empirical distribution
or statistical false-positive rate. It is not a proof over all possible
observations, trust roots, actual system states or trajectories. No physical
or operational result is claimed.

Local Phase 6A/6B/6C focused tests: 130 passed (31 + 62 + 37), 0 failed.
One installed pytest/anyio deprecation warning. Full repository regression
and hosted CI are not represented by this count. Phase 6D compound-failure
policy experiments, Phase 6E performance and Phase 6F integrated qualification
remain PENDING QUALIFICATION.

## Artifacts

- `src/kinetic_mesh/plugins/aerospace_governance.py`: pure advisory engine.
- `tests/test_aerospace_phase6c.py`: distinct boundary and fault tests,
  finite eligibility grid and CLI isolation checks.
- `research/phase6c/replay.py`: named witnesses and finite grid replay.
- `research/phase6c/advisory_evidence.json`: observed exact replay outcomes.
- `research/phase6c/manifest.json`: source/evidence digest record.

No change to main, V5 physical model, original runtime, Phase 6A/B fixtures
or original qualification artifacts is needed.

Two consecutive executions of the finite replay in the same Linux environment yielded byte-identical JSON.
