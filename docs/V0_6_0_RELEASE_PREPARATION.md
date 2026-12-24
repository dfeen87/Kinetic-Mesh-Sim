# v0.6.0 release preparation — metadata and immutable research lineage

Package version: **0.6.0**. Native ABI: **5.1**, unchanged. V5 walkthrough and default
Studio evidence schema/version remain **0.5.0**, not new experimental results.

The Phase 6 research extension and manuscript were qualified at separate immutable
checkpoints:

- Original v0.5.0 baseline: `f654874fd497057092829d467590844a93198b57`.
- Corrected Phase 6F head: `d993b997d0ae9a7fbaedeeac3249ac5c49b60541`.
- Paper-only checkpoint: `dbf53be27e006d681fe5117252f3813b7c449f9a` (root `PAPER.pdf`).

Version reconciliation changes **only** package-version declarations (including
`__version__`), README/citation metadata, version/qualification tests, and the
release verification workflow. Neither the simulation algorithms nor the
advisory/embedded runtime, historical fixtures, stored reports, historical
manifests, schemas or native ABI are altered. The old report's scientific replay
payload is the reference for the release verification.

The pinned Phase 6F manifest is kept byte-identical; its 110 entries supply the
historical inventory. The independently enumerated release overlay allows seven
specific superseded entries, records their old/new digests, and binds six
additional paths (including the paper, old manifest and CI workflow), for 116
current entries. The package files must reverse exactly to their historical
bytes by changing only the version string. No historical digest is silently
rewritten. A new release manifest is not self-authenticating or evidence of
physical validation.

## Verify the prepared release

Run from a source checkout:

```bash
python -m pip install -e .
make -C embedded/c17 all
python -m pytest -q
python research/release_v060/verify_release.py --replay
```

The release verifier checks the exact declared closure, old manifest identity,
explicit metadata changes and current bytes, then (with --replay) executes the
unchanged deterministic research replay and compares its canonical payload with
the archived 6F record. Archived wall-clock observations are not rerun. CI also
retains the strict native build and host sanitizer smoke checks.

For exact historical qualification use a **separate checkout** of the corrected
Phase 6F commit with full Git history and its own editable installation at
version 0.5.0. The historical `research/phase6f/verify_manifest.py` and
`research/phase6f/qualify.py` are unchanged and intentionally reject the release
overlay when run directly against the newer source tree. Do not reinterpret that
intentional historical mismatch as an unresolved regression. The release
verifier is the supported current-source entry point.

This record is release preparation, not a tag or release, new measurement,
peer review, hardware certification, flight-control or other operational claim.
