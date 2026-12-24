"""Final archive/Studio companion validation; original runtime remains untouched."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from kinetic_mesh.plugins.aerospace_studio import (
    MAX_BYTES, StudioReportError, read_report, render_html,
)

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/"research/phase6f/qualification_report.json"
HTML=ROOT/"research/phase6f/studio_report.html"


def rehash(report):
    obj={k:v for k,v in report.items() if k!="report_sha256"}
    obj["report_sha256"]=hashlib.sha256(json.dumps(
        obj,sort_keys=True,separators=(",",":"),ensure_ascii=True,
        allow_nan=False).encode()).hexdigest()
    return json.dumps(obj).encode()


def test_original_manifest_and_current_release_correspondence():
    # Original source bytes remain pinned; the release verifier requires exact
    # equality except for specifically identified metadata/qualification tests.
    import runpy
    m=json.loads((ROOT/"outputs/v5_evidence_manifest.json").read_text())
    assert len(m["source_inputs"])==64 and len(m["outputs"])==4
    verify_release=runpy.run_path(str(ROOT/"research/release_v060/verify_release.py"))["verify"]
    result=verify_release(ROOT)
    assert result["status"]=="MATCH"
    assert result["historical_entries_reconciled"]==110


def test_latest_additive_manifest_correspondence():
    latest={}
    for phase in ("6b","6c","6d","6e"):
        m=json.loads((ROOT/f"research/phase{phase}/manifest.json").read_text())
        latest.update(m["sha256"])
    assert len(latest)==18
    updated="src/kinetic_mesh/plugins/aerospace_scenarios.py"
    current=json.loads((ROOT/"research/phase6f/manifest.json").read_text())["sha256"]
    assert current[updated]!=latest[updated]
    latest[updated]=current[updated]
    for p,digest in latest.items():
        assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==digest


def test_report_traceability_and_nonauthority():
    r=read_report(REPORT.read_bytes())
    assert r["authority"]=="NONE"
    assert r["history"]["historical_entries_verified"]==26
    assert r["history"]["latest_unique_entries_verified"]==24
    assert len(r["history"]["superseded_paths"])==2
    assert [x["path"] for x in r["history"]["hardening_superseded_paths"]] == [
        "src/kinetic_mesh/plugins/aerospace_scenarios.py"]
    assert r["replay"]["phase6d"]["totals"]["evaluated"]==3072
    assert r["replay"]["phase6d"]["oracle_mismatches"]==0
    assert r["replay"]["phase6d"]["state_or_semantic_changes"]==0
    assert r["replay"]["phase6e"]["current_full_reference_prepared_byte_identical"] is True


def test_static_html_exact_replay_no_network_or_controls():
    html=render_html(REPORT.read_bytes())
    assert html==HTML.read_text()
    assert "Authority: NONE" in html
    assert "3072" in html and "12.09" in html
    assert "744" in html and "58" in html
    assert "<script" not in html.lower()
    assert "src=" not in html.lower()
    assert "<form" not in html.lower()
    assert "default-src 'none'" in html


@pytest.mark.parametrize("raw",[b"",b"[]",b"{",b"\xff",b'{"x":NaN}',b'{"x":1e999}',
                               b'{"x":1,"x":2}', b" "*(MAX_BYTES+1)])
def test_bad_input_rejected(raw):
    with pytest.raises(StudioReportError):
        render_html(raw)


@pytest.mark.parametrize("key,value",[("authority","ALLOW"),("scope","REAL_HARDWARE"),
                                       ("qualification_status","FLIGHT_READY")])
def test_digest_does_not_override_scope(key,value):
    r=json.loads(REPORT.read_bytes());r[key]=value
    with pytest.raises(StudioReportError):
        render_html(rehash(r))


def test_mutated_without_rehash_rejected():
    r=json.loads(REPORT.read_bytes());r["replay"]["phase6d"]["totals"]["evaluated"]=31337
    with pytest.raises(StudioReportError):
        render_html(json.dumps(r).encode())


def test_metrics_consistency_even_after_rehash():
    r=json.loads(REPORT.read_bytes());r["replay"]["phase6d"]["totals"]["core_allow"]=1
    with pytest.raises(StudioReportError):
        render_html(rehash(r))


def test_escape_untrusted_text_even_with_valid_digest():
    r=json.loads(REPORT.read_bytes());r["limitations"]=["<script>alert(1)</script>"]
    html=render_html(rehash(r))
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<script>" not in html


def test_cli_exclusive_output(tmp_path):
    output=tmp_path/"studio.html"
    cmd=[sys.executable,"-m","kinetic_mesh.plugins.aerospace_studio",
         "--report",str(REPORT),"--output",str(output)]
    first=subprocess.run(cmd,cwd=ROOT,capture_output=True)
    assert first.returncode==0 and output.read_bytes()==HTML.read_bytes()
    before=output.read_bytes()
    second=subprocess.run(cmd,cwd=ROOT,capture_output=True)
    assert second.returncode==2 and output.read_bytes()==before


def test_original_core_never_loads_companion():
    code=("import kinetic_mesh; import kinetic_mesh.studio_server; import sys;"
          "assert 'kinetic_mesh.plugins.aerospace_studio' not in sys.modules")
    subprocess.run([sys.executable,"-c",code],cwd=ROOT,check=True)
