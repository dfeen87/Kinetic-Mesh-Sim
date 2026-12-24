# Phase 6F — Integrated qualification and optional Engineering Studio report

**Research boundary:** Offline synthetic civilian noncritical wearable sensing,
local logging and local computation. No spacecraft, flight-control, propulsion,
life-support, clinical, hardware or safety qualification; no external actuation.
The optional research plugin does not possess operational execution authority.
This is not a claim of aerospace suitability, measured human/device performance,
production readiness, independent peer review, or indefinite energy autonomy.

**Release baseline:** the v0.5.0 frozen original research remains at
`f654874fd497057092829d467590844a93198b57`. No original physics, scheduler,
native admission, recovery, lab fixture or V5 output is modified by Phase 6.
The default Engineering Studio is unchanged. The optional static HTML companion
is a separate opt-in entry point.

## A.7 — Phase traceability and deterministic evidence

| Phase | Immutable checkpoint | Scientific result / limitation |
|---|---|---|
| 6A | `7aae5a689dca8cb15c054975dab3affef4ba7bbf` | Strict immutable evidence intake; four original short-profile outputs matched; zero authority |
| 6B | `50b6800d67c32fc9539e39d5acddd32734adedb6` | Four modeled supply profiles, three task templates, exact matched input energy; synthetic only |
| 6C | `13748820245556c55c757bba2648d82eb0c88d03` | 480 finite eligibility cases, two positive, no oracle mismatch; recommendation not execution |
| 6D | `f9d5eab8946045bcea181b84b40d966857105b9e` | 3,072 matched reset snapshots; core changes zero; 58 positive advisory/core veto, 744 core-eligible withheld |
| 6E | `5583fe7f57c8a7a936ce0557fef71bb24c1afb71` | Recorded 12.09x median local host campaign speedup; three byte-identical full comparison pairs |
| 6F | Current additive checkout | Historical integrity, exact deterministic replay, report view and test qualification |

All prior phase manifests are preserved as historical evidence. Phase 6A
predated a dedicated manifest; the six committed files are checked directly.
For 6B–6E, verify each declared file against its own immutable commit, then
validate the latest applicable source digest against the current checkout.
Two paths are intentionally superseded by 6E:
`aerospace_governance.py` and `aerospace_fault_lab.py`.
Their original 6C/6D digests remain correct at those commits.
The updated 6E digests account for the prepared immutable scenario optimization.

Observed verification:
- Original V5 manifest: 64 input and four output digests verified in frozen
  and current trees, and the manifest file itself is unchanged.
- 26 historical phase file-entry checks, including the six original Phase 6A
  files; four historical manifest files unchanged; 24 unique latest phase
  file digests verified. Two intentionally superseded paths reconciled.
- Phase 6A observed report was regenerated exactly.
- Phase 6B synthetic fixture/core integration replay and Phase 6C finite
  oracle report reproduced exactly against the historical JSON.
- Phase 6D reference and prepared campaigns ran again: complete 3,072-row
  canonical outputs matched one another and compact output matched the
  historical 6D report. The 6E historical full-report digest and recorded
  paired-row digests also matched. Historical host timing telemetry was not
  rerun in 6F, and is not a reproducible scientific constant.

The integrated report is `research/phase6f/qualification_report.json`. Its
SHA-256 is computed over canonical JSON excluding the digest field. This
identifies the record, not an authenticated producer, signed attestation or
independent audit. The verifier requires a full local Git history, contains
no network fetch, and will reject missing historical blobs or mismatched
hashes. Source-archive users can still verify the current files against the
final Phase 6F manifest; historical checks require the Git objects.

## Optional read-only Engineering Studio companion

Generate a static HTML view directly from the verified report:

```bash
python -m kinetic_mesh.plugins.aerospace_studio \
  --report research/phase6f/qualification_report.json \
  --output aerospace-report.html
```

Open the generated file in a browser. The original Studio's default server and
UI are not altered or started. This distinct, optional view exposes no network
service, scripts, remote assets, credential fields, requests, command controls
or actuation endpoints. Rendering validates the report's scope, authority,
canonical digest, finite/count metrics and selected cross-field consistency;
untrusted text is escaped. The HTML is emitted via exclusive creation and
refuses to overwrite an existing file. A digest can identify supplied data
but cannot establish producer authenticity. The archived example
`research/phase6f/studio_report.html` is reproducible exactly from the committed
JSON; it is explicitly a synthetic research evidence view, not a live monitor.

## Reproduction and qualification commands

From a complete Git checkout of this branch:

```bash
python -m pip install -e .
make -C embedded/c17 all
python -m pytest -q
PYTHONPATH=src python research/phase6f/qualify.py
python -m kinetic_mesh.plugins.aerospace_fault_lab --summary --reference
python -m kinetic_mesh.plugins.aerospace_fault_lab --summary
```

The first command is needed; importing through PYTHONPATH alone does not
install distribution metadata. The qualification JSON does not include
wall-clock telemetry from the rerun. Host performance is the previously
recorded Phase 6E experiment and is separate from deterministic evidence.
No GPU, MCU or physical hardware timings are claimed.

## A.8 — Remaining requirements

- Validate physical energy inputs and task energy costs using real, independently
  calibrated sensors and equipment under a separately reviewed protocol.
- Examine actual dependency completeness and trust roots; declared disjointness
  cannot exclude hidden bias or actual common-mode dependence.
- Distinguish simulated reset-snapshot eligibility from real deadline success,
  persistent resource trajectories, device endurance, and validated operations.
- Keep original admission/runtime authority mandatory; the advisory layer
  has no operational authority. Do not infer a safety margin from an advisory
  candidate eligibility or from a host performance ratio.
- No aerospace test, hardware qualification, human-subjects study or operational
  safety certification has occurred. The work is an offline research extension.

No claim of a clean hosted CI run, merge, release or tag is made by this report.

## Integrated replay and Studio checks

Two separate executions of the complete reconciliation script produced
byte-identical qualification JSON. The original 6D archived summary and
all 3,072 full replay rows matched across reference and prepared paths.
The static report generation, escaping, restrictive content security policy,
digest rejection, exclusive output and unchanged default Studio import were
tested in the plugin suite. A local Chromium visual render could not be
performed because the browser executable was unavailable on this host;
no interactive visual or browser-compatibility qualification is claimed.

Original strict native C17 compilation passed (warnings as errors). The
50,000-call host admission ASan/UBSan smoke passed with LeakSanitizer disabled
in the traced sandbox; this is not complete HAL memory-path or MCU qualification.

## Final local regression disposition

All 331 distinct test cases were exercised across two test partitions and a
targeted setup correction:

| Partition / run | Observed outcome |
|---|---|
| Original core, initial partition | 120 passed, 1 setup failure (337.63 s) |
| Exact failed test after normal editable installation | 1 passed (5.20 s) |
| Phase 6A–6F plugin partition | 210 passed, 0 failed (38.76 s) |

The initial failure was
`tests/test_v3_suite.py::test_license_version_fit_hash_and_infeasible_study_guarantees`,
with `importlib.metadata.PackageNotFoundError: No package metadata was found for kinetic-mesh-sim`.
The checkout had been imported via PYTHONPATH before editable installation.
`python -m pip install -e . --no-deps` established distribution metadata;
the exact unchanged test passed on targeted rerun. No test was relaxed,
skipped, or changed to resolve the setup error. The original partition
continued after the environment correction and finished with no other
failures. Thus 331 distinct cases passed across these runs, not a single
clean 331-test invocation. The installed pytest/anyio plugin emitted one
deprecation warning in each partition. Timing values describe this host only.
See `research/phase6f/test_disposition.json` for the structured record.

Verify the final current-snapshot manifest, without Git history, using:

```bash
python research/phase6f/verify_manifest.py
```

This checks current source/evidence bytes including the frozen V5 manifest
and current latest phase digests. It excludes the manifest's own bytes to
avoid recursion. Historical commitments remain independently verifiable
through the full-history qualification script.
