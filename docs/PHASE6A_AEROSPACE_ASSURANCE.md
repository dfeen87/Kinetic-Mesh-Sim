# Phase 6A — Kinetic Mesh Aerospace Assurance: opt-in research boundary

**Status:** Initial software extension; aerospace qualification remains pending.
**Scope:** Offline, synthetic civilian noncritical wearable sensing/telemetry research.
**Exclusions:** No flight-control, propulsion control, life-support control, operational
actuation, flight certification, device safety, or hardware performance claims.

The optional module is inspired by AILEE's observe/verify/record/preserve-authority
philosophy, not coupled to AILEE. The existing Kinetic-Mesh-Sim simulation, command
path, model parameters, released artifacts, and admission authority are unchanged.
There is no environment-specific scheduler in Phase 6A.

## Explicit entry point

```bash
python -m pip install -e .
python -m kinetic_mesh.plugins.aerospace_assurance --describe
python -m kinetic_mesh.plugins.aerospace_assurance \
  --baseline-report outputs/v5_walkthrough_report.json
python -m pytest -q tests/test_aerospace_phase6a.py
```

The plugin is never loaded by the normal simulator or Studio. Invocation above is
explicit opt-in. The report is an observation of supplied synthetic evidence, not a
governance verdict or certification. A SHA-256 digest covers exact input bytes and
another covers canonical record JSON excluding the digest field. Neither digest
authenticates the evidence producer or proves the supplied values correct. Inputs
must be bounded, strictly parsed JSON with explicit V5 version and synthetic,
non-hardware provenance. Duplicate keys or nonfinite numbers, inconsistent denominators,
invalid scope, and contradictory sustainability labels fail closed. Exported records
have no authority and do not accept mutable runtime objects.

## Appendix A traceability

| Phase | Obligation | Status |
| --- | --- | --- |
| 6A | Explicit opt-in, immutable evidence envelope, strict validation, no execution authority | Initial implementation; see tests and qualification below |
| 6B | Synthetic civilian noncritical wearable environmental/workload models with declared assumptions | PENDING QUALIFICATION |
| 6C | Evidence-aware advisory decision model; original command authority unchanged | PENDING QUALIFICATION |
| 6D | Matched compound-failure experiments and independent reference checks | PENDING QUALIFICATION |
| 6E | Profile, optimize, verify correspondence; host-only performance | PENDING QUALIFICATION |
| 6F | Reproducibility manifest, evidence reconciliation, optional Studio presentation | PENDING QUALIFICATION |

The V5 walkthrough's 96/96 checked synthetic realizations and
SHORT_HORIZON_INITIAL_CHARGE_DRAINED classification describe the original
20-second precharged footwear design, not an aerospace experiment. Strict
harvest-only NO_FEASIBLE_DESIGN remains negative. Future extensions must
separate observed evidence, modeled feasibility, and execution permission.

## Initial execution results (local Linux, pre-merge)

- 31 focused tests passed, zero failed. Includes strict input rejection,
  frozen records, deterministic canonical output and explicit CLI operation.
- Four original CLI profiles (walking, sprinting, basketball_cut, sweat_degraded)
  produced byte-identical JSON versus the unmodified parent checkout
  `ac5527ed22f319938d3dcfbedf3b33547d4ffe47` for 2 s exercise and 2 s
  offload. Both versions used the same environment and arguments.
- Evidence record emitted from the archived V5 walkthrough without modifying it.

See `research/phase6a/baseline_isolation.json` and
`research/phase6a/observed_baseline_record.json`. The unchanged baseline manifest
is historical and does not cover these additive files. Core not imported by the
plugin is **not** asserted: Python loads the existing package initializer before a
submodule. The verified property is that the original entry point does not import
or consume the optional plugin. This is structural separation, not an OS sandbox.
These focused tests and short-profile comparisons do not establish full
regression-suite results, physical independence, production safety, or aerospace
hardware qualification.
