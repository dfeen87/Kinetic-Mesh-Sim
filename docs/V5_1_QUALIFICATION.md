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

The V5.0 JSON walkthrough and Studio export in the initial PR are historical snapshots, not results for the revised contract. The historical 10-second walkthrough records 78/85 completed on each path, and strict cold-start harvest-sustainability remains a negative result in that snapshot. Contemporary evidence must be regenerated and reconciled before release.

The package remains 0.5.0 during this unreleased correction. MCU timing, MCU energy, physical sensing and measured material performance are unavailable.
