"""Verify the current Phase 6F snapshot without requiring Git history."""
from pathlib import Path, PurePosixPath
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]


def verify():
    manifest = json.loads((ROOT/"research/phase6f/manifest.json").read_text())
    if manifest.get("schema")!="kinetic-mesh.phase6f.manifest.1":
        raise RuntimeError("Unsupported manifest")
    entries=manifest["sha256"]
    if not entries:
        raise RuntimeError("Empty manifest")
    for name,digest in entries.items():
        rel=PurePosixPath(name)
        if rel.is_absolute() or ".." in rel.parts or "\\" in name:
            raise RuntimeError(f"Unsafe path: {name}")
        f=(ROOT/name).resolve(strict=True)
        if not f.is_relative_to(ROOT):
            raise RuntimeError(f"Path escapes snapshot: {name}")
        if hashlib.sha256(f.read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f"Hash mismatch: {name}")
    return {"schema":manifest["schema"],"current_files_verified":len(entries),
            "status":"MATCH","note":"Integrity only; no producer authentication"}


if __name__ == "__main__":
    print(json.dumps(verify(),sort_keys=True,indent=2))
