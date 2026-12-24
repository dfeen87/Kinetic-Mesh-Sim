"""Studio's loopback, strict JSON, and server-owned evidence contract."""
import http.client
import json
import threading
from pathlib import Path

import pytest

from kinetic_mesh import studio_server as studio


@pytest.mark.parametrize("bad", [
    {"selected_zones": []}, {"selected_task_ids": []},
    {"selected_zones": "piezo:heel"}, {"selected_task_ids": ["unknown"]},
    {"selected_zones": ["piezo:heel", "piezo:heel"]},
    {"duration_s": True}, {"initial_soc": "0.25"},
    {"seed": 1.5}, {"crack_left_bus": "false"}, {"humidity_rh": float("nan")},
    {"esr_ohm": float("inf")}, {"offload_mode": "unknown"},
    {"initial_soc": -1}, {"v_max_v": 1},
])
def test_invalid_controls_fail_before_analysis(bad):
    with pytest.raises(ValueError):
        studio.run_studio_analysis(bad)


def test_non_loopback_binding_refused():
    with pytest.raises(ValueError, match="127.0.0.1"):
        studio.start_studio_server(host="0.0.0.0", port=0, open_browser=False)


def test_studio_strict_http_and_export(monkeypatch):
    # Test HTTP boundary without invoking the expensive engineering optimization.
    # Existing live suite covers the real engine end to end.
    def analyze(params):
        studio._validate_analysis_params(params)
        return {"config_hash": "fixture", "qualification_badge": "NO_FEASIBLE_DESIGN"}

    monkeypatch.setattr(studio, "run_studio_analysis", analyze)
    srv = studio.start_studio_server(port=0, open_browser=False)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    port = srv.server_address[1]

    def post(path, raw, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
        try:
            conn.request("POST", path, raw, headers=headers or {"Content-Type": "application/json"})
            resp = conn.getresponse()
            return resp.status, json.loads(resp.read())
        finally:
            conn.close()

    try:
        for malformed in (b'[]', b'{"seed":NaN}', b'{"seed":Infinity}', b'{"initial_soc":1e999}',
                          b'{"seed":1,"seed":2}', b'{"seed":true}', b'{"selected_zones":[]}',
                          b'{"selected_task_ids":[]}', b' ' * (studio.MAX_JSON_BODY_BYTES + 1)):
            assert post("/api/analyze", malformed)[0] == 400
        for headers in ({"Host": "evil.invalid", "Content-Type": "application/json"},
                        {"Origin": "https://evil.invalid", "Content-Type": "application/json"},
                        {"Content-Type": "text/plain"}):
            assert post("/api/analyze", b'{}', headers)[0] in (400, 403)
        status, result = post("/api/analyze", b'{"seed":0}')
        assert status == 200 and result["qualification_badge"] == "NO_FEASIBLE_DESIGN"

        def export(obj):
            return post("/api/export", json.dumps(obj).encode())
        forged = {**result, "qualification_badge": "APPROVED"}
        assert export({"format": "json", "analysis": forged})[0] == 400
        assert export({"format": "json", "result_id": "unknown"})[0] == 400
        assert export({"format": "invalid", "result_id": result["result_id"]})[0] == 400
        status, payload = export({"format": "json", "result_id": result["result_id"]})
        assert status == 200
        assert json.loads(payload["content"]) == result
        assert export({"format": "json", "analysis": result})[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2)


def test_ui_uses_text_nodes_for_untrusted_content():
    html = Path(studio.UI_HTML_PATH).read_text()
    assert "innerHTML" not in html
    assert "textContent" in html and "createTextNode" in html
    assert "result_id: LAST_ANALYSIS.result_id" in html
