"""Adversarial checks for the explicitly scoped release metadata overlay."""
import hashlib
import json
from pathlib import Path
import runpy
import shutil

import pytest

ROOT = Path(__file__).resolve().parents[1]
VERIFY = runpy.run_path(str(ROOT / "research/release_v060/verify_release.py"))["verify"]
MANIFEST = "research/release_v060/manifest.json"
BASE_MANIFEST = "research/phase6f/manifest.json"


def read_manifest(root):
    return json.loads((root / MANIFEST).read_text())


def write_manifest(root, report):
    (root / MANIFEST).write_text(json.dumps(report, allow_nan=False))


@pytest.fixture
def snapshot(tmp_path):
    paths = set(read_manifest(ROOT)["sha256"]) | {MANIFEST}
    for name in paths:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    return tmp_path


def test_release_exact_inventory():
    report = VERIFY(ROOT)
    assert report["historical_entries_reconciled"] == 110
    assert report["current_files_verified"] == 116
    assert len(report["superseded_files"]) == 7
    assert report["package_version"] == "0.6.0"


@pytest.mark.parametrize("mode", ["missing", "extra", "one_file"])
def test_manifest_inventory_is_not_self_declared(snapshot, mode):
    report = read_manifest(snapshot)
    if mode == "missing":
        del report["sha256"]["PAPER.pdf"]
    elif mode == "extra":
        report["sha256"]["invented.txt"] = "0" * 64
    else:
        report["sha256"] = {"README.md": report["sha256"]["README.md"]}
    write_manifest(snapshot, report)
    with pytest.raises(RuntimeError, match="inventory mismatch"):
        VERIFY(snapshot)


def test_pinned_manifest_cannot_be_rehashed(snapshot):
    original = snapshot / BASE_MANIFEST
    original.write_bytes(original.read_bytes() + b"\n")
    report = read_manifest(snapshot)
    report["sha256"][BASE_MANIFEST] = hashlib.sha256(original.read_bytes()).hexdigest()
    write_manifest(snapshot, report)
    with pytest.raises(RuntimeError, match="Pinned Phase 6F manifest"):
        VERIFY(snapshot)


def test_rehashed_historical_report_rejected(snapshot):
    name = "research/phase6f/qualification_report.json"
    path = snapshot / name
    path.write_bytes(path.read_bytes() + b"\n")
    report = read_manifest(snapshot)
    report["sha256"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_manifest(snapshot, report)
    with pytest.raises(RuntimeError, match="Historical digest changed"):
        VERIFY(snapshot)


def test_rehashed_non_version_source_edit_rejected(snapshot):
    name = "src/kinetic_mesh/__init__.py"
    path = snapshot / name
    path.write_bytes(path.read_bytes() + b"\n# Unapproved source change\n")
    report = read_manifest(snapshot)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    report["sha256"][name] = digest
    report["superseded"][name]["after"] = digest
    write_manifest(snapshot, report)
    with pytest.raises(RuntimeError, match="Version-only correspondence"):
        VERIFY(snapshot)


def test_extra_supersession_rejected(snapshot):
    report = read_manifest(snapshot)
    report["superseded"]["src/kinetic_mesh/pulse.py"] = {
        "before": report["sha256"]["src/kinetic_mesh/pulse.py"],
        "after": "0" * 64}
    write_manifest(snapshot, report)
    with pytest.raises(RuntimeError, match="Unexpected supersession inventory"):
        VERIFY(snapshot)


def test_duplicate_release_manifest_keys_rejected(snapshot):
    p = snapshot / MANIFEST
    p.write_text('{"schema":"one","schema":"two"}')
    with pytest.raises(RuntimeError, match="Duplicate manifest key"):
        VERIFY(snapshot)


def test_paper_rehash_rejected(snapshot):
    path = snapshot / "PAPER.pdf"
    path.write_bytes(path.read_bytes() + b"\n")
    report = read_manifest(snapshot)
    report["sha256"]["PAPER.pdf"] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_manifest(snapshot, report)
    with pytest.raises(RuntimeError, match="Paper checkpoint digest changed"):
        VERIFY(snapshot)
