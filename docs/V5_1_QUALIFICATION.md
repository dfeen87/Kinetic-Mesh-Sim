# Phase 5.1 corrective qualification — working checkpoint

**Scope:** PR #1, initial pushed baseline `941085e29bc694634b5bef98859d0e4eb962dd2c`. This is an unreleased, synthetic research implementation, not a certification of physical hardware.

## Native execution and recovery

The initial partial hardening rejected missing ESR/leakage, inconsistent task demand, checkpoint exhaustion, initial journal failure and zero-expenditure success in independent probes. Two remaining defects were reproduced: the host mock charged startup despite an already-awake runtime, and a successful dispatch followed by a failed EXECUTED_PAID write could recover RESERVED state, restore the earlier energy balance and authorize that job again.

The revised HAL contract (5.1) passes startup_required explicitly; the host mock charges startup only on a transition from off. The host mock refuses persistence when no journal path is configured. The native recovery procedure treats durable RESERVED as potentially dispatched, forfeits the entire reserved energy as a conservative upper bound on unconfirmed expenditure and retains a failed-closed, unknown-outcome checkpoint for the job. It refuses new admission while the in-memory journal is in UNKNOWN_EXEC, until recovery. This intentionally sacrifices availability when no independent outcome witness exists. Earlier ABI records are rejected, not silently migrated. The host mock is not evidence of a real hardware durable-write implementation or of exactly-once external side effects.

Executed on Linux x86-64 in the isolated review workspace:

- Four new native HAL tests: nominal awake/cold startup differential, failed first write, failed paid write and failed final commit.
- Six selected pytest tests (four new and two original native tests) passed.
- Strict C17 host compilation with warnings as errors succeeded.
- ASan/UBSan host admission executable ran 50,000 calls successfully with LeakSanitizer disabled because the sandbox is traced. This is not an ASan qualification of every HAL path.

The original Python/C17 differential remains an admission differential using the Python circuit executor. A fully independent physical plant and hardware qualification remain future work.

The V5.0 JSON walkthrough and Studio export in the initial PR are historical snapshots, not results for the revised contract. The historical 10-second walkthrough records 78/85 completed on each path, and strict cold-start harvest-sustainability remains a negative result in that snapshot. A fresh corrective walkthrough was executed with seed 42; see below.

The package remains 0.5.0 during this unreleased correction. MCU timing, MCU energy, physical sensing and measured material performance are unavailable.

## Laboratory and Studio corrective tests

In the isolated checkout, 28 targeted laboratory tests passed (including the pre-existing clean-fixture HIL replay). Unknown channels, contradictory zero current or voltage with positive interval energy, missing matched rail/environment rows, mismatched durations, duplicate/invalid rows and paths, and inconsistent task outcomes are rejected. SHA-256 lineage covers the exact parsed bytes. Replay uses interval power without artificial compression, never invents input for missing intervals, and refuses a rejected calibration. Mechanical work and its 55/45 partition remain modeling assumptions, not empirical mechanical-work measurements. The zero-energy consistency check is not a general proof of agreement between integrated energy and sampled nonzero voltage/current.

Seventeen focused Studio tests passed, and a real localhost analysis/export smoke check produced Markdown, CSV and JSON with exact cached evidence. Invalid selections and cross-origin/host requests are rejected; imported text is rendered as text; the selection, full-mesh baseline and optimizer recommendation are separately scoped. The local Studio is a research tool, not a hardened network service.

## Corrective walkthrough (seed 42)

Executed the V5 CLI walkthrough after the native, laboratory and Studio corrections. The immutable checked-in synthetic fixture was read without regeneration. The admission-replay input was derived from the computed recommended candidate's sampled worst average (0.1354720676 mW), rather than a fixed rounded literal.

- 26.5 g three-zone footwear configuration: 96/96 finite sampled realizations; initial SoC 0.50; classification SHORT_HORIZON_INITIAL_CHARGE_DRAINED. Strict harvest-only optimization: NO_FEASIBLE_DESIGN.
- Illustrative 10 s synthetic admission replay: Python 78/85, C17 78/85; conservation residual 2.637e-16 J in the shared circuit executor. This is not independent verification of the physical plant or all realizations.
- Synthetic fixture: effective calibration rank 6/7; reported held-out interval coverage 1.0; one out-of-domain point. Not evidence of physical accuracy.
- Linux x86-64 host benchmark: 50,000 admission evaluations, 1122.66 ns mean for the executed run; kernel journal 3752 B; certificate 136 B. Host timings are variable, not reproducible scientific constants. No MCU inference.
- 42 tracked parameters: 27 assumed, 15 literature-range, zero measured.

The updated walkthrough and Studio exports retain observed outcomes, with the local build path normalized to a basename in the host size output. The evidence manifest specifies hashes of the source inputs and generated outputs; timing fields need not match byte-for-byte on rerun.
