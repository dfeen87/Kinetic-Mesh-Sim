"""Verify the v0.6.0 metadata overlay without rewriting Phase 6 research evidence.

The pinned Phase 6F manifest defines the historical inventory and old digests.
Only explicitly enumerated metadata and qualification-test files may differ.
A new manifest binds the release overlay and unchanged research files; this is
integrity and replay correspondence, not producer authentication.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import runpy

ROOT = Path(__file__).resolve().parents[2]
BASE_CHECKPOINT = "dbf53be27e006d681fe5117252f3813b7c449f9a"
BASE_MANIFEST = "research/phase6f/manifest.json"
BASE_MANIFEST_SHA256 = "4273e4ca3aabeaa7453ce998523d0a413d11405809cf4c7102355ce65b2c3670"
PAPER_SHA256 = "adcfca62b99ec454e7a01f8b32e8c0be38400cb52c609634989d46b1b97d5962"
MANIFEST = "research/release_v060/manifest.json"
SCHEMA = "kinetic-mesh.release-overlay.1"
SUPERSEDED = {
    "README.md",
    "CITATION.cff",
    "pyproject.toml",
    "src/kinetic_mesh/__init__.py",
    "tests/test_v3_suite.py",
    "tests/test_aerospace_phase6f.py",
    "tests/test_aerospace_hardening.py",
}
ADDITIONAL = {
    BASE_MANIFEST,
    "PAPER.pdf",
    ".github/workflows/qualification.yml",
    "docs/V0_6_0_RELEASE_PREPARATION.md",
    "research/release_v060/verify_release.py",
    "tests/test_v060_release.py",
}
VERSION_REPLACEMENTS = {
    "pyproject.toml": (b'version = "0.6.0"', b'version = "0.5.0"'),
    "src/kinetic_mesh/__init__.py": (b'__version__ = "0.6.0"', b'__version__ = "0.5.0"'),
}
HEX = re.compile(r"[0-9a-f]{64}\Z")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise RuntimeError(f"Duplicate manifest key: {key}")
        result[key] = value
    return result


def _bad_constant(value):
    raise RuntimeError(f"Invalid JSON constant: {value}")


def _finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise RuntimeError("Nonfinite JSON number")
    return result


def _json(raw):
    return json.loads(raw, object_pairs_hook=_unique,
                      parse_constant=_bad_constant, parse_float=_finite_float)


def _blob(root: Path, name: str) -> bytes:
    rel = PurePosixPath(name)
    if rel.is_absolute() or not rel.parts or ".." in rel.parts or "\\" in name:
        raise RuntimeError(f"Unsafe path: {name}")
    target = (root / name).resolve(strict=True)
    if not target.is_relative_to(root):
        raise RuntimeError(f"Path outside snapshot: {name}")
    return target.read_bytes()


def _require(test, description):
    if not test:
        raise RuntimeError(description)


def verify(root: Path = ROOT) -> dict:
    root = root.resolve()
    historical_raw = _blob(root, BASE_MANIFEST)
    _require(_sha(historical_raw) == BASE_MANIFEST_SHA256,
             "Pinned Phase 6F manifest identity mismatch")
    historical = _json(historical_raw)["sha256"]
    _require(len(historical) == 110 and SUPERSEDED <= set(historical),
             "Incorrect historical inventory")
    report = _json(_blob(root, MANIFEST))
    _require(type(report) is dict and set(report) == {
        "schema", "package_version", "base_checkpoint", "base_manifest_sha256",
        "superseded", "sha256"}, "Malformed release record")
    _require(report["schema"] == SCHEMA and report["package_version"] == "0.6.0"
             and report["base_checkpoint"] == BASE_CHECKPOINT
             and report["base_manifest_sha256"] == BASE_MANIFEST_SHA256,
             "Release identity mismatch")
    entries = report["sha256"]
    expected = set(historical) | ADDITIONAL
    _require(type(entries) is dict and set(entries) == expected,
             "Release manifest inventory mismatch")
    superseded = report["superseded"]
    _require(type(superseded) is dict and set(superseded) == SUPERSEDED,
             "Unexpected supersession inventory")
    for name in sorted(expected):
        digest = entries[name]
        _require(type(digest) is str and HEX.fullmatch(digest) is not None,
                 f"Invalid digest: {name}")
        if name in historical and name not in SUPERSEDED:
            _require(digest == historical[name], f"Historical digest changed: {name}")
        if name in SUPERSEDED:
            record = superseded[name]
            _require(record == {"before": historical[name], "after": digest}
                     and digest != historical[name], f"Invalid supersession: {name}")
        if name == BASE_MANIFEST:
            _require(digest == BASE_MANIFEST_SHA256, "Historical manifest digest changed")
        if name == "PAPER.pdf":
            _require(digest == PAPER_SHA256, "Paper checkpoint digest changed")
        _require(_sha(_blob(root, name)) == digest, f"Current digest mismatch: {name}")

    # Prove the package source and packaging metadata are version-only replacements,
    # not arbitrary files authorized by rehashing a manifest.
    for name, (new, old) in VERSION_REPLACEMENTS.items():
        raw = _blob(root, name)
        _require(raw.count(new) == 1 and _sha(raw.replace(new, old, 1)) == historical[name],
                 f"Version-only correspondence failed: {name}")
    _require(b'version: "0.6.0"' in _blob(root, "CITATION.cff"),
             "Citation version mismatch")
    return {"schema": SCHEMA, "status": "MATCH", "package_version": "0.6.0",
            "historical_entries_reconciled": len(historical),
            "historical_entries_unchanged": len(historical)-len(SUPERSEDED),
            "current_files_verified": len(entries),
            "superseded_files": sorted(SUPERSEDED),
            "note": "The historical manifests, research reports, study versions and native ABI remain unchanged."}


def replay_current() -> dict:
    """Use the unchanged replay function, not its historical-current-file gate."""
    report = verify()
    qualifier = runpy.run_path(str(ROOT / "research/phase6f/qualify.py"))
    previous = _json(_blob(ROOT, "research/phase6f/qualification_report.json"))
    result = qualifier["replay"]()
    _require(qualifier["canonical"](result) == qualifier["canonical"](previous["replay"]),
             "Release scientific replay differs from pinned Phase 6F evidence")
    report["historical_replay_payload_identical"] = True
    report["timing_reexecuted"] = False
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true",
                        help="also execute deterministic Phase 6 replay; never rerun timings")
    args = parser.parse_args()
    print(json.dumps(replay_current() if args.replay else verify(),
                     sort_keys=True, indent=2, allow_nan=False))
