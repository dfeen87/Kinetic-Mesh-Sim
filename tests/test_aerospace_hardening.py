"""Skeptical release regressions reproducing and closing three concrete gaps."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import runpy
import shutil

import pytest

from kinetic_mesh.plugins.aerospace_scenarios import generate_scenario
from kinetic_mesh.plugins.aerospace_governance import prepare_advisory
from kinetic_mesh.plugins.aerospace_studio import render_html,StudioReportError

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/"research/phase6f/qualification_report.json"
verifier=runpy.run_path(str(ROOT/"research/phase6f/verify_manifest.py"))
verify=verifier["verify"]


def rehash(report):
    obj={k:v for k,v in report.items() if k!="report_sha256"}
    obj["report_sha256"]=hashlib.sha256(json.dumps(obj,sort_keys=True,
        separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()).hexdigest()
    return json.dumps(obj).encode()


def test_nested_caller_mutation_does_not_affect_prepared_context():
    s=generate_scenario("steady_wearable",seed=42,horizon_ms=1000)
    other=generate_scenario("steady_wearable",seed=42,horizon_ms=1000)
    p=prepare_advisory(s)
    e=p.synthetic_evidence(observed_at_ms=100,lower_nj=300000,upper_nj=350000)
    first=p.assess(job_id=0,evaluation_ms=100,evidence=e)
    assert s.tasks[0] is not other.tasks[0]
    assert s.profile is not other.profile
    # Reproduce original nested alias gap via explicit in-process mutation.
    object.__setattr__(s.tasks[0],"startup_nj",1_000_000)
    object.__setattr__(s.profile,"description","tampered")
    second=p.assess(job_id=0,evaluation_ms=100,evidence=e)
    assert first.canonical_json()==second.canonical_json()
    assert second.minimum_screen_energy_nj==214000
    assert generate_scenario("steady_wearable",horizon_ms=1000).canonical_json()==other.canonical_json()
    with pytest.raises(ValueError):
        prepare_advisory(s)


@pytest.mark.parametrize("section,key,value",[
    ("phase6c","eligibility_mismatches",1),
    ("phase6d","oracle_mismatches",1),
    ("phase6d","state_or_semantic_changes",1),
    ("phase6e","current_full_reference_prepared_byte_identical",False),
    ("phase6e","timing_reexecuted_in_6f",True),
    ("phase6c","oracle_expected_allow",0),
    ("phase6e","recorded_pairs",0),
    ("phase6d","hidden_bias_positive_core_veto",59),
])
def test_self_rehashed_contradictory_report_rejected(section,key,value):
    r=json.loads(REPORT.read_bytes())
    r["replay"][section][key]=value
    with pytest.raises(StudioReportError):
        render_html(rehash(r))


def test_same_digest_style_control_must_remain_zero():
    r=json.loads(REPORT.read_bytes())
    r["replay"]["phase6b"]["zero_charge_zero_harvest_control"]["fixed_completed"]=1
    with pytest.raises(StudioReportError):
        render_html(rehash(r))


@pytest.fixture
def inventory_root(tmp_path):
    for name in list(verifier["HISTORICAL_MANIFESTS"])+["research/phase6f/manifest.json"]:
        target=tmp_path/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,target)
    return tmp_path


def test_valid_current_release_exact_closed_inventory():
    # All historical entries and the explicit release overlay are checked.
    # The original verifier remains unchanged at its pinned checkpoint.
    release_verify=runpy.run_path(str(ROOT/"research/release_v060/verify_release.py"))["verify"]
    result=release_verify(ROOT)
    assert result["status"]=="MATCH"
    assert result["historical_entries_reconciled"]==110
    assert result["current_files_verified"]==116


@pytest.mark.parametrize("mutation",["missing","extra","one_file"])
def test_incomplete_or_extra_manifest_rejected_before_file_checks(inventory_root,mutation):
    file=inventory_root/"research/phase6f/manifest.json"
    m=json.loads(file.read_text())
    if mutation=="missing":
        del m["sha256"]["tests/test_aerospace_phase6e.py"]
    elif mutation=="extra":
        m["sha256"]["unlisted.txt"]="0"*64
    else:
        m["sha256"]={"README.md":m["sha256"]["README.md"]}
    file.write_text(json.dumps(m))
    with pytest.raises(RuntimeError,match="inventory mismatch"):
        verify(inventory_root)


def test_pinned_historical_manifest_cannot_be_redefined(inventory_root):
    p=inventory_root/"research/phase6c/manifest.json"
    m=json.loads(p.read_text())
    del m["sha256"]["tests/test_aerospace_phase6c.py"]
    p.write_text(json.dumps(m))
    with pytest.raises(RuntimeError,match="Historical manifest identity mismatch"):
        verify(inventory_root)


def test_duplicate_manifest_key_rejected(inventory_root):
    p=inventory_root/"research/phase6f/manifest.json"
    p.write_text('{"schema":"kinetic-mesh.phase6f.manifest.1","sha256":{},"sha256":{}}')
    with pytest.raises(RuntimeError,match="Duplicate manifest key"):
        verify(inventory_root)


def test_manifest_rejects_overflow_numeric_metadata(inventory_root):
    p=inventory_root/"research/phase6f/manifest.json"
    m=p.read_text()
    p.write_text(m.replace('"schema":', '"invalid_number":1e999,"schema":',1))
    with pytest.raises(RuntimeError,match="Nonfinite JSON number"):
        verify(inventory_root)
