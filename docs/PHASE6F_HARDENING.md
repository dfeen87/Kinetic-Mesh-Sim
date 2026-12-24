# Phase 6F — Skeptical release hardening follow-up

Scope: the optional offline synthetic civilian noncritical wearable research
extension. No existing core simulation, native runtime, physics, original
V5 evidence or released source has been changed. No aerospace, operational,
flight, life-support, clinical, hardware or external execution claim.

## Reproduced findings and corrective changes

Three concrete gaps were reproduced at immutable original Phase 6F
`71f91011aef59f6f2d251bef33d6d6239755bfc2`:

1. **Manifest coverage:** the verifier originally accepted an arbitrary
   nonempty dictionary, including a one-file manifest, and printed MATCH.
   The corrected verifier constructs exact expected inventory independently,
   pins original V5 and 6B–6E manifest identities, incorporates the six
   immutable 6A digests and explicit 6F paths, rejects missing/extra/duplicate
   entries, and checks unchanged historical digests against their declarations.
   The final inventory includes the legitimate scenario-source replacement.
   This verifies coverage of **this defined snapshot**, not authentication
   against someone who can modify the verifier and its pinned roots.

2. **Self-consistent digest with contradictory science status:** a report with
   nonzero eligibility mismatches and a recomputed self-digest could render
   under the verified replay status. The corrected static viewer refuses
   nonzero replay mismatches/semantic changes; inconsistent phase/cardinality
   counts, positive recommendation counts, veto counts, timing replay flags
   or zero-energy control; and malformed fields. The report remains an
   inspectable self-digested record rather than authenticated evidence.
   A determined producer could still fabricate internally consistent data;
   compare with the immutable replay and external evidence.

3. **Nested fixture identity:** the original prepared context regenerated a
   top-level scenario but reused frozen task templates and profile objects
   from a shared registry. An explicit caller-side nested mutation via Python
   introspection changed the prepared minimum-energy screen from 214000 nJ
   to 1014000 nJ. Scenario generation now owns fresh dataclass copies of the
   profile and task templates. The prepared context regenerated from that
   scenario is not aliased to the caller's nested fixture. The regression
   demonstrates byte-identical before/after advisory records and rejects
   a mutated input on new preparation. This does not constitute an OS
   sandbox or protection against arbitrary malicious Python interpreter
   introspection; the plugin still has no runtime authority.

The original qualification JSON and manifests remain available at their own
immutable commits. Current Phase 6F report adds the explicit 6B source
replacement, validates the original digest at the previous 6F checkpoint
and verifies the current file against the updated closure manifest.
The scientific replay payload remains exactly equal to the original 6F
payload; only source-lineage metadata and enclosing report digest change.
Previous Phase 6B/C/D/E manifests were not overwritten.

## Verification

Run from the exact current source checkout:

```bash
python -m pip install -e .
python -m pytest -q tests/test_aerospace_phase6*.py tests/test_aerospace_hardening.py
PYTHONPATH=src python research/phase6f/qualify.py
python research/phase6f/verify_manifest.py
```

The original replay/benchmark results remain scoped to synthetic fixtures.
This audit does not establish absence of all defects. New hosted CI must run
against the corrective commit before merging; the prior head's check status
does not transfer to a later commit.

## Observed follow-up checkpoint

Combined Phase 6A–6F plus new skeptical-audit partition: **227 passed,
zero failed** (210 existing plus 17 new hardening regression tests; one
unrelated installed anyio/pytest deprecation warning). The entire
hardening-aware qualification report reproduced byte-identically after the
correction. Its replay payload (including 480 eligibility cases, 3,072 snapshot
comparison counts, and full row digest) equals the original 6F replay payload.
All 110 current manifest entries pass the independent inventory and byte-hash
check. The parent head completed hosted CI successfully; this new commit
requires its own hosted run. No original core code changed or test gate was
weakened; the original core suite is not separately rerun in this local
follow-up.
