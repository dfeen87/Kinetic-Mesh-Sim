# Phase 6D — Matched compound-failure advisory laboratory

**Scientific scope:** Offline synthetic noncritical civilian wearable sensing and
local computation. No flight-control, propulsion, clinical, life-support,
hardware actuation, operational authority, aerospace qualification, or physical
safety claims. The original v0.5.0 physics, runtime and artifacts are unchanged.

This phase experimentally compares the existing core certifier's semantic decisions,
a deliberately evidence-blind single-source screen, and the Phase 6C advisory screen
on identical reset snapshots. It is not a closed-loop policy execution campaign.
The hypothetical conjunctions are **post-hoc calculations**, not implemented
actuation gates. The plugin does not issue authorization certificates; the harness
invokes the unchanged core's existing admission-only function on disposable
simulation states and discards its randomized certificate IDs/digests. No
certificate is revalidated, reserved, executed, exported, or used for dispatch.

## Appendix A.5 — Experimental design

For each of four Phase 6B supply profiles select the first generated complete-window
job with release at or after 500 ms for each of the three workload templates.
Evaluate at its modeled release t. For each independently reset snapshot:
E_snapshot = min(E_cap,max, E_initial + integral of delivered synthetic power
over [0,t)). Both precharged (50% of modeled capacity) and zero-initial-charge
conditions are exercised. There is **no prior simulated task consumption** in
these independently reset states. Thus the prefix is a specified static
experiment input, not an estimate of charge after a real execution trajectory.
No future harvest enters the state or screen. Nominal buffer is the original
5 mF default; all parameters and input-power profiles are synthetic.

For each snapshot exercise both complete modeled electrical bounds and a missing
core leakage bound. Exercise both truthful input centers and an explicitly
hidden common-mode reporting offset of +20,000,000 nJ on both sources; the
latter retains the declared disjoint roots. These are deliberately synthetic
stress conditions, not inferred probabilities, actual sensor calibration,
or proof of an adversary's abilities. Each report interval is centered at the
synthetic reported value with +/-5000 nJ margin (nonnegative lower endpoint).

Five declared evidence defects form a complete 32-mask inclusion grid:
1. STALE_SAMPLE: both sample timestamps aged beyond the policy threshold.
2. SHARED_DECLARED_ROOT: both evidence declarations name the same root.
3. UNHEALTHY_SECOND: second source marked unhealthy.
4. CONTRADICTORY_SECOND: second interval shifted so it is disjoint.
5. MISSING_SECOND: remove second source.

Mutations are composed in this fixed sequence; removing a source may mask
other indicated faults. Mask cardinality counts injected fixture flags rather
than independent observable failures. All 32 masks are evaluated under all
other conditions. The denominator is 4 profiles x 3 workload representatives
x 2 initial-charge regimes x 2 core-bound regimes x 2 common-bias regimes
x 32 masks = **3072 paired independent snapshots**.

## Matched policies and reference semantics

A = observed existing Python core certifier decision ALLOW, evaluated on
the modeled capacitor snapshot, including voltage/current/reserve constraints.
N = naive analytic eligibility using only first report's lower energy against
active+startup+execution overhead, disregarding health/freshness/dependencies.
This is a deliberately simple comparison screen, **not** the prior shipped
runtime or a production baseline.
G = observed Phase 6C RECOMMEND_ALLOW (eligible for another independent core check).
A AND N and A AND G are post-hoc counterfactual intersections. Neither can
promote a core rejection, by construction. They are not actual run outcomes.

The explicit finite oracle predicts G only from the generated context:
no declared defects and the first supplied lower bound (calculated independently
from the snapshot center and margin) >= the minimum energy screen. This oracle
is valid for this fixed generator and fault catalog, not every possible evidence
configuration. It intentionally does not test hidden root truth. In the hidden
bias cases both intervals can be plausible but inaccurate; neither the naive
screen nor Phase 6C is an estimator of the true capacitor charge.

To test shadow noninterference, capture mutable core state and all executor ledger
fields, evaluate the existing admission-only function, compute the advisory,
then evaluate the same unchanged certifier and semantic state again.
Compare decision, reason codes, binding constraints, reserved-energy **estimate**
and evidence completeness; randomized certificate IDs and private authority
digest are deliberately excluded. No reserve is actually taken. Abort replay
if any state/semantic mismatch occurs. This is bounded in-process state observation,
not OS isolation or physical plant validation.

## Observed results (seed 42)

| Quantity | Observed |
|---|---:|
| Paired independent snapshot rows | 3072 |
| Core ALLOW | 768 |
| Core DEFER | 768 |
| Core INSUFFICIENT_EVIDENCE (missing bound) | 1536 |
| Naive single-source eligible | 2624 |
| Advisory RECOMMEND_ALLOW | 82 |
| Advisory RECOMMEND_DEFER | 14 |
| Advisory INSUFFICIENT_EVIDENCE | 2976 |
| Core AND naive (hypothetical) | 768 |
| Core AND advisory (hypothetical) | 24 |
| Advisory positive but core veto | 58 |
| Of these, hidden common-bias fixture | 36 |
| Core eligible but advisory withheld | 744 |
| Finite eligibility oracle mismatches | 0 |
| Recorded semantic/state changes | 0 |

No declared nonzero mask yielded a positive advisory. The mask-zero stratum
contained 96 cases (82 advisory positives, 24 core positives and 24 joint
positives); 2976 nonzero-mask rows had zero positive advisories and 744
core positives. The aggregate withholding (744/768 core-eligible, 96.875%)
is a consequence of deliberately including every declared fault mask with
equal count. It is not a measured uptime loss, a statistical error rate or
an estimate of field reliability.

The counterexample witness for rest_zero_harvest, zero initial charge,
complete core bounds, no declared defects and hidden common-mode bias has
zero true snapshot energy, a positive recommendation from two misleading
but declared-disjoint reports, and a core DEFER. This is an explicit
boundary: **declared independence and matching observations do not establish
true energy availability**. Conversely, the missing-core-bound witness has
a positive advisory but core INSUFFICIENT_EVIDENCE. The unchanged core is
not interchangeable with the advisory and must retain authority.

No trajectory has been run by these comparison policies. "Core allow"
denotes a certificate decision on a reset model snapshot only; no completed
tasks, delivered work, energy expenditure, brownout avoidance, physical safety
or dynamic resilience advantage is claimed. The more conservative conjunction
does not increase core-permitted candidates; it trades additional evidence
screening for fewer candidates in this test grid. This is the supported
negative result as well as the boundary demonstration.

## Reproduction

```bash
python -m kinetic_mesh.plugins.aerospace_fault_lab --summary
python -m kinetic_mesh.plugins.aerospace_fault_lab > phase6d-full-replay.json
PYTHONPATH=src python -m pytest -q tests/test_aerospace_phase6a.py tests/test_aerospace_phase6b.py tests/test_aerospace_phase6c.py tests/test_aerospace_phase6d.py
```

The compact committed `research/phase6d/fault_lab_summary.json` contains
counts grouped by mask and fault cardinality, four concrete observed rows,
and SHA-256 of the canonical full ordered row ledger. The full ledger is
regenerable by removing --summary. Only semantic fields of the disposable
core certificates enter evidence. The hash is over canonical JSON and
does not attest a physical device. Two separate reruns within the same
environment are checked below. Phase 6E performance and Phase 6F full
scientific/reproducibility qualification remain pending.

## Source map

- `src/kinetic_mesh/plugins/aerospace_fault_lab.py`: independent fixture
  generation, original admission-only core invocation, pure shadow comparison,
  oracle and observed aggregate.
- `tests/test_aerospace_phase6d.py`: factorial non-vacuity, exact denominators,
  prefix oracle, unchanged core decisions, hidden-bias and missing-bound veto,
  matched aggregate, deterministic replay, fail-closed selectors.
- `research/phase6d/fault_lab_summary.json`: compact exact evidence.
- `research/phase6d/manifest.json`: digest of additive phase files.

Existing main/v0.5.0 evidence is not changed or included in this new experiment.

## Local qualification checkpoint

Combined Phase 6A–6D focused plugin tests: **172 passed, zero failed** (31 + 62 +
37 + 42). One unrelated installed pytest/anyio deprecation warning.
Two executions of the compact full campaign summary in the same Linux
environment were byte-identical, including the canonical full-row digest.
This checkpoint is not a full repository regression or hosted CI result.
