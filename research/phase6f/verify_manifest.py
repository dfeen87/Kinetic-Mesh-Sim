"""Verify the current Phase 6F snapshot without requiring Git history.

The independent expected closure is derived from pinned historical manifests
and explicit Phase 6A/6F file inventories. This is integrity validation, not
producer authentication or an assertion against modification of the verifier.
"""
from pathlib import Path, PurePosixPath
import hashlib
import json
import math
import re

ROOT = Path(__file__).resolve().parents[2]
HISTORICAL_MANIFESTS = {
    "outputs/v5_evidence_manifest.json": "80df54316bf313a700a4b1ba8e92f5eb90e010e8fc471a6e2910dd80245d162e",
    "research/phase6b/manifest.json": "14b9ed0c8ff19d6733c1af92cbe0978a9112669dd08bc4fb4e0520113a23e0e0",
    "research/phase6c/manifest.json": "eb186ec1bb053e11743efcb923878cf7686766c60d946170eb8653fff5b0829e",
    "research/phase6d/manifest.json": "6d04f8477cb3f35e739cf2cb8b336697c009d2c6c64df0c34e81d7e21e407669",
    "research/phase6e/manifest.json": "5c6063c1ff4bbba8365f5af0dbf7cb5d994715e194ea2a4d0581446f6aada210",
}
PHASE6A_DIGESTS = {
    "docs/PHASE6A_AEROSPACE_ASSURANCE.md": "da2313e86ca1a988750b3d72c57a2cd0a3f60cd394756c45876df7854262c73b",
    "research/phase6a/baseline_isolation.json": "4287c3d6f5a91b9ce96d4b1b54a78df50c2e0d34a89847b25b7d27fe4af4f96c",
    "research/phase6a/observed_baseline_record.json": "bfb60fd2771cbea9eea3ff662fccb614697b31ac00390a0b6e11e15217aa1c0f",
    "src/kinetic_mesh/plugins/__init__.py": "14fc09b147ad9a81d3fdf3520608000de7e26c5eff134a54ce29f0fb3f6d2c04",
    "src/kinetic_mesh/plugins/aerospace_assurance.py": "7bde32bd8591b96f95ec23595cb2bc1ba65876691f9e1b2d6bb48ff3ce23ae9f",
    "tests/test_aerospace_phase6a.py": "47fe6970e92c03b0378bdda0330b87eeba1d6b4aff9e6165723b8aeff9c8219f",
}
# The one intentionally superseded earlier plugin file is checked against
# the current manifest, with its old identity verified by qualify.py at the
# immutable 6F checkpoint, not silently rewritten in its original manifest.
HARDENED_PATHS = {"src/kinetic_mesh/plugins/aerospace_scenarios.py"}
CURRENT_ADDITIONS = {
    "README.md", "CITATION.cff",
    "docs/PHASE6F_AEROSPACE_QUALIFICATION.md",
    "docs/PHASE6F_HARDENING.md",
    "research/phase6f/qualify.py",
    "research/phase6f/qualification_report.json",
    "research/phase6f/studio_report.html",
    "research/phase6f/verify_manifest.py",
    "research/phase6f/test_disposition.json",
    "research/phase6f/hardening_disposition.json",
    "src/kinetic_mesh/plugins/aerospace_studio.py",
    "tests/test_aerospace_phase6f.py",
    "tests/test_aerospace_hardening.py",
}
HEX_SHA256=re.compile(r"[0-9a-f]{64}\Z")


def _unique(pairs):
    result={}
    for k,v in pairs:
        if k in result:
            raise RuntimeError(f"Duplicate manifest key: {k}")
        result[k]=v
    return result


def _bad_constant(value):
    raise RuntimeError(f"Invalid JSON constant: {value}")


def _finite_float(value):
    x=float(value)
    if not math.isfinite(x):
        raise RuntimeError("Nonfinite JSON number")
    return x


def _strict_json(raw):
    return json.loads(raw,object_pairs_hook=_unique,parse_constant=_bad_constant,
                      parse_float=_finite_float)


def _blob(root: Path,name: str) -> bytes:
    rel=PurePosixPath(name)
    if rel.is_absolute() or not rel.parts or ".." in rel.parts or "\\" in name:
        raise RuntimeError(f"Unsafe path: {name}")
    f=(root/name).resolve(strict=True)
    if not f.is_relative_to(root):
        raise RuntimeError(f"Path escapes snapshot: {name}")
    return f.read_bytes()


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def expected_closure(root: Path) -> tuple[set[str],dict[str,str]]:
    """Construct expected paths independently of the final manifest's keys."""
    root=root.resolve()
    fixed={}
    for path,digest in HISTORICAL_MANIFESTS.items():
        raw=_blob(root,path)
        if _digest(raw)!=digest:
            raise RuntimeError(f"Historical manifest identity mismatch: {path}")
        data=_strict_json(raw)
        if path=="outputs/v5_evidence_manifest.json":
            fixed.update(data["source_inputs"])
            fixed.update(data["outputs"])
        else:
            fixed.update(data["sha256"])
        fixed[path]=digest
    fixed.update(PHASE6A_DIGESTS)
    expected=set(fixed)|CURRENT_ADDITIONS
    for path in HARDENED_PATHS:
        if path not in fixed:
            raise RuntimeError("Unknown hardening replacement")
        del fixed[path]
    return expected,fixed


def verify(root: Path=ROOT):
    root=root.resolve()
    manifest=_strict_json(_blob(root,"research/phase6f/manifest.json"))
    if type(manifest) is not dict or manifest.get("schema")!="kinetic-mesh.phase6f.manifest.1":
        raise RuntimeError("Unsupported manifest")
    entries=manifest.get("sha256")
    if type(entries) is not dict or not entries:
        raise RuntimeError("Empty or invalid manifest")
    expected,fixed=expected_closure(root)
    if set(entries)!=expected:
        raise RuntimeError(f"Manifest inventory mismatch: missing={sorted(expected-set(entries))}, extra={sorted(set(entries)-expected)}")
    for name,digest in fixed.items():
        if entries[name]!=digest:
            raise RuntimeError(f"Historical digest disagreement: {name}")
    for name,digest in entries.items():
        if type(digest) is not str or not HEX_SHA256.fullmatch(digest):
            raise RuntimeError(f"Invalid digest: {name}")
        if _digest(_blob(root,name))!=digest:
            raise RuntimeError(f"Hash mismatch: {name}")
    return {"schema":manifest["schema"],"current_files_verified":len(entries),
            "status":"MATCH","note":"Closure and integrity only; no producer authentication"}


if __name__ == "__main__":
    print(json.dumps(verify(),sort_keys=True,indent=2))
