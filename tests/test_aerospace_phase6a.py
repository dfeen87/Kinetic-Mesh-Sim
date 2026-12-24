"""The Phase 6A plugin is opt-in, immutable, and has no execution authority."""
import copy
from dataclasses import FrozenInstanceError
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from kinetic_mesh.plugins.aerospace_assurance import (
    EvidenceError,
    MAX_INPUT_BYTES,
    contract,
    observe_baseline,
)

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "outputs/v5_walkthrough_report.json"
SRC = ROOT / "src"


def encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True).encode()


@pytest.fixture
def source():
    return json.loads(ARTIFACT.read_bytes())


def test_actual_artifact_preserved():
    raw = ARTIFACT.read_bytes()
    report = observe_baseline(raw)
    assert report.baseline.artifact_sha256 == hashlib.sha256(raw).hexdigest()
    assert report.baseline.realizations_passed == 96
    assert report.baseline.realizations_evaluated == 96
    assert report.baseline.initial_buffer_soc == 0.5
    assert report.baseline.strict_harvest_status == "NO_FEASIBLE_DESIGN"
    assert report.authority == "NONE"
    assert report.qualification_status == "PENDING_QUALIFICATION"
    assert ARTIFACT.read_bytes() == raw


def test_replay_same_bytes_same_digest():
    raw = ARTIFACT.read_bytes()
    a, b = observe_baseline(raw), observe_baseline(raw)
    assert a.canonical_json() == b.canonical_json()
    assert a.report() == b.report()
    assert a.report()["record_sha256"] == hashlib.sha256(a.canonical_json()).hexdigest()


def test_record_is_frozen_and_exports_are_copies():
    report = observe_baseline(ARTIFACT.read_bytes())
    with pytest.raises(FrozenInstanceError):
        report.baseline.mass_g = 1.0
    exported = report.report()
    exported["baseline"]["mass_g"] = 1.0
    assert report.report()["baseline"]["mass_g"] == 26.5


@pytest.mark.parametrize("path,value", [
    (("v5_study_version",), "0.6.0"),
    (("physical_hardware_integrated",), True),
    (("physical_hardware_integrated",), 0),
    (("lab_integration", "is_synthetic"), False),
    (("lab_integration", "data_classification"), "measured_lab"),
    (("seed",), True),
    (("v4_1_uncertainty_study_summary", "strict_harvest_sustainable_status"), "UNKNOWN"),
    (("v4_1_uncertainty_study_summary", "recommended_uncertainty_aware"), None),
    (("v4_1_uncertainty_study_summary", "recommended_uncertainty_aware", "initial_buffer_soc"), 1.1),
    (("v4_1_uncertainty_study_summary", "recommended_uncertainty_aware", "observation_horizon_s"), 0.0),
    (("v4_1_uncertainty_study_summary", "recommended_uncertainty_aware", "realizations_evaluated"), 95),
    (("v4_1_uncertainty_study_summary", "recommended_uncertainty_aware", "realizations_passed"), True),
    (("v4_1_uncertainty_study_summary", "recommended_uncertainty_aware", "realizations_failed"), -1),
    (("v4_1_uncertainty_study_summary", "recommended_uncertainty_aware", "total_mass_g"), -1.0),
    (("v4_1_uncertainty_study_summary", "recommended_uncertainty_aware", "worst_case_wearable_avg_mw"), False),
    (("v4_1_uncertainty_study_summary", "recommended_uncertainty_aware", "harvest_sustainable"), True),
])
def test_mutated_evidence_rejected(source, path, value):
    altered = copy.deepcopy(source)
    parent = altered
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value
    with pytest.raises(EvidenceError):
        observe_baseline(encode(altered))


@pytest.mark.parametrize("raw", [
    b"", b"{", b"[]", b"\xff", b'{"x":NaN}', b'{"x":Infinity}',
    b'{"x":1e999}', b'{"x":1,"x":2}', b'{"a":{"x":1,"x":2}}',
    b" " * (MAX_INPUT_BYTES + 1),
])
def test_invalid_json_rejected(raw):
    with pytest.raises(EvidenceError):
        observe_baseline(raw)


def test_default_core_does_not_load_plugin():
    code = ("import kinetic_mesh; import kinetic_mesh.cli; import sys;"
            "assert 'kinetic_mesh.plugins.aerospace_assurance' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def test_explicit_cli_and_invalid_artifact(tmp_path):
    cmd = [sys.executable, "-m", "kinetic_mesh.plugins.aerospace_assurance"]
    describe = subprocess.run(cmd + ["--describe"], cwd=ROOT, capture_output=True, check=True)
    assert json.loads(describe.stdout) == contract()
    assert not contract()["default_enabled"]
    a = subprocess.run(cmd + ["--baseline-report", str(ARTIFACT)], cwd=ROOT,
                       capture_output=True, check=True)
    b = subprocess.run(cmd + ["--baseline-report", str(ARTIFACT)], cwd=ROOT,
                       capture_output=True, check=True)
    assert a.stdout == b.stdout
    assert json.loads(a.stdout)["authority"] == "NONE"
    bad = tmp_path / "bad.json"
    bad.write_text('{"physical_hardware_integrated":true}')
    rejected = subprocess.run(cmd + ["--baseline-report", str(bad)], cwd=ROOT,
                              capture_output=True)
    assert rejected.returncode == 2
    assert not rejected.stdout
    assert b"Evidence rejected" in rejected.stderr
