"""Opt-in, offline Engineering Studio companion for the Phase 6F archive.

Static read-only HTML. No web server, scripts, network requests, runtime state
access or advice/actuation. The original Studio is unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
from html import escape
import json
import math
from pathlib import Path
from typing import Sequence

SCHEMA = "kinetic-mesh.phase6f.qualification.1"
SCOPE = "OFFLINE_SYNTHETIC_NONCRITICAL_CIVILIAN_WEARABLE_RESEARCH"
MAX_BYTES = 1_000_000


class StudioReportError(ValueError):
    """Malformed/unbound archived qualification data."""


def _unique(pairs):
    result={}
    for k,v in pairs:
        if k in result:
            raise StudioReportError("Duplicate JSON key")
        result[k]=v
    return result


def _bad_constant(value):
    raise StudioReportError(f"Nonfinite JSON constant: {value}")


def _finite(value):
    x=float(value)
    if not math.isfinite(x):
        raise StudioReportError("Nonfinite JSON number")
    return x


def _canonical(value) -> bytes:
    return json.dumps(value,sort_keys=True,separators=(",",":"),
                      ensure_ascii=True,allow_nan=False).encode("utf-8")


def _number(value) -> float:
    if type(value) not in (int,float) or not 0 <= value <= 10**15:
        raise StudioReportError("Invalid bounded numeric metric")
    return float(value)


def _count(value) -> int:
    if type(value) is not int or not 0 <= value <= 10**9:
        raise StudioReportError("Invalid count metric")
    return value


def _text(value) -> str:
    if type(value) is not str or not value or len(value)>256:
        raise StudioReportError("Invalid bounded text")
    return escape(value,quote=True)


def read_report(raw: bytes) -> dict:
    if type(raw) is not bytes or not 0<len(raw)<=MAX_BYTES:
        raise StudioReportError("Invalid report bytes")
    try:
        r=json.loads(raw.decode("utf-8"),object_pairs_hook=_unique,
                     parse_constant=_bad_constant,parse_float=_finite)
        if type(r) is not dict:
            raise StudioReportError("Expected JSON object")
        if (r.get("schema")!=SCHEMA or r.get("scope")!=SCOPE or
            r.get("authority")!="NONE" or
            r.get("qualification_status")!="SYNTHETIC_EVIDENCE_REPLAY_VERIFIED"):
            raise StudioReportError("Unsupported or ineligible report")
        digest=r.get("report_sha256")
        if type(digest) is not str or digest!=hashlib.sha256(
            _canonical({k:v for k,v in r.items() if k!="report_sha256"})
        ).hexdigest():
            raise StudioReportError("Report digest mismatch")
        return r
    except (UnicodeDecodeError,json.JSONDecodeError,TypeError,RecursionError,ValueError) as exc:
        raise StudioReportError(f"Report rejected: {exc}") from exc


def render_html(raw: bytes) -> str:
    """Render only explicit, typed metrics; untrusted text is escaped."""
    r=read_report(raw)
    try:
        hist=r["history"]; rep=r["replay"]
        b=rep["phase6b"]; c=rep["phase6c"]; d=rep["phase6d"]; e=rep["phase6e"]
        totals=d["totals"]
        count=_count(totals["evaluated"]); veto=_count(totals["advisory_positive_core_veto"])
        withheld=_count(totals["core_eligible_advisory_withheld"])
        core=_count(totals["core_allow"])
        joint=_count(totals["core_and_advisory"])
        positives=_count(totals["advisory_eligible"])
        if core!=joint+withheld or positives!=joint+veto or max(core,positives)>count:
            raise StudioReportError("Contradictory advisory totals")
        grid_rows=_count(c["cases_evaluated"])
        if (sum(_count(v) for v in c["observed_recommendations"].values())!=grid_rows or
            sum(_count(v) for v in d["advisory_dispositions"].values())!=count or
            sum(_count(v) for v in d["core_decisions"].values())!=count):
            raise StudioReportError("Inconsistent disposition counts")
        # A self-consistent SHA-256 does not authenticate content. Still refuse
        # internally contradictory claims of replay verification.
        if (_count(c["eligibility_mismatches"]) != 0
                or _count(d["oracle_mismatches"]) != 0
                or _count(d["state_or_semantic_changes"]) != 0
                or e["current_full_reference_prepared_byte_identical"] is not True
                or e["timing_reexecuted_in_6f"] is not False):
            raise StudioReportError("Replay status contradicts qualification findings")
        if (grid_rows == 0 or count == 0
                or _count(c["oracle_expected_allow"]) != _count(c["observed_recommendations"]["RECOMMEND_ALLOW"])
                or _count(d["advisory_dispositions"]["RECOMMEND_ALLOW"]) != positives
                or _count(d["core_decisions"]["ALLOW"]) != core
                or _count(d["hidden_bias_positive_core_veto"]) > veto
                or _count(e["recorded_pairs"]) == 0):
            raise StudioReportError("Replay denominators or positive counts contradict")
        phases_data = hist["historical_phases"]
        if (type(phases_data) is not list or [p["phase"] for p in phases_data] != ["6A","6B","6C","6D","6E"]
                or sum(_count(p["verified_entries"]) for p in phases_data) != _count(hist["historical_entries_verified"])
                or _count(hist["latest_unique_entries_verified"]) > _count(hist["historical_entries_verified"])):
            raise StudioReportError("Inconsistent historical phase ledger")
        zero_control = b["zero_charge_zero_harvest_control"]
        if (_number(zero_control["initial_buffer_soc"]) != 0
                or _count(zero_control["fixed_completed"]) != 0
                or _count(zero_control["adaptive_completed"]) != 0
                or _count(zero_control["arrived"]) == 0):
            raise StudioReportError("Zero-energy control contradicts the reported boundary")
        # Actual archival timing values, not present-time measured performance.
        t_ref=_number(e["recorded_host_median_reference_ns"])/1e9
        t_opt=_number(e["recorded_host_median_prepared_ns"])/1e9
        ratio=_number(e["recorded_host_median_ratio"])
        if t_opt<=0 or not math.isclose(t_ref/t_opt,ratio,rel_tol=1e-12):
            raise StudioReportError("Inconsistent archival timing ratio")
        def card(label,value,detail):
            return f'<article class="card"><span>{escape(label)}</span><strong>{escape(str(value))}</strong><small>{escape(detail)}</small></article>'
        cards="".join((
            card("Reset snapshots",count,"No task dispatch"),
            card("Finite eligibility cases",grid_rows,"Phase 6C declared-evidence oracle"),
            card("Advisory positives vetoed",veto,"Original core decision still required"),
            card("Recorded host median ratio",f"{ratio:.2f}×","Historical host only; no MCU or GPU claim"),
        ))
        source_rows="".join(
            f'<tr><td>{_text(x["profile"])}</td><td>{_count(x["energy_nj"])/1_000_000:.6g}</td><td>{_count(x["complete_window_jobs"])}</td></tr>'
            for x in b["scenarios"]
        )
        zero=b["zero_charge_zero_harvest_control"]
        grid="".join(f'<tr><td>{_text(k)}</td><td>{_count(v)}</td></tr>'
                     for k,v in sorted(c["observed_recommendations"].items()))
        risk_rows="".join(f'<tr><td>{_text(k)}</td><td>{_count(v)}</td></tr>'
                          for k,v in sorted(d["advisory_dispositions"].items()))
        phases="".join(f'<tr><td>{_text(p["phase"])}</td><td class="mono">{_text(p["commit"])}</td><td>{_count(p["verified_entries"])}</td></tr>'
                       for p in hist["historical_phases"])
        limitations="".join(f'<li>{_text(x)}</li>' for x in r["limitations"])
        # Explicitly display both positive and negative evidence. No unescaped
        # values are used in URLs, scripts, CSS, attributes, or HTML markup.
        return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Kinetic Mesh | Aerospace Assurance Studio report</title>
<style>
:root{{--bg:#0c1622;--panel:#142537;--ink:#edf4f7;--muted:#a3b7c5;--accent:#68e6cf;--warn:#ffca85}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}}
main{{max-width:1120px;margin:auto;padding:35px 22px 60px}} h1{{font-size:clamp(26px,4vw,44px);margin:10px 0}} h2{{font-size:22px;color:var(--accent);margin-top:32px}}
.kicker{{color:var(--accent);font-size:13px;letter-spacing:2px;font-weight:700;text-transform:uppercase}}
.notice{{padding:16px 20px;border-left:4px solid var(--warn);background:#252b35;color:var(--warn);margin:20px 0}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:14px}}
.card{{display:flex;flex-direction:column;min-height:120px;border:1px solid #304759;background:var(--panel);border-radius:10px;padding:17px}}
.card span,.card small{{color:var(--muted)}} .card strong{{font-size:34px;line-height:1.3;color:var(--accent);margin:7px 0}}
table{{border-collapse:collapse;width:100%;background:var(--panel);overflow-wrap:anywhere}}
th,td{{text-align:left;padding:10px 13px;border-bottom:1px solid #304759}} th{{color:var(--muted)}} .mono{{font:13px ui-monospace,monospace;overflow-wrap:anywhere}}
section{{padding:0 0 6px}} .pair{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:20px}}
footer{{margin-top:36px;color:var(--muted)}} p{{margin:10px 0}} li{{margin-bottom:7px}}
</style></head><body><main>
<div class="kicker">Kinetic Mesh | Optional Engineering Studio companion</div>
<h1>Aerospace Assurance — Synthetic Evidence</h1>
<p>Immutable archive report. Civilian noncritical wearable research only. <strong>Authority: NONE</strong>.</p>
<div class="notice">No spacecraft, device, clinical or operational certification. All workload and environment profiles are synthetic. No physical hardware, flight-control, life-support or task execution.</div>
<div class="grid">{cards}</div>
<h2>Synthetic input fixtures</h2>
<table><thead><tr><th>Profile</th><th>Supplied energy (mJ)</th><th>Complete-window jobs</th></tr></thead><tbody>{source_rows}</tbody></table>
<p>Zero charge + zero harvest control: {_count(zero["fixed_completed"])} fixed and {_count(zero["adaptive_completed"])} adaptive completions from {_count(zero["arrived"])} modeled arrivals. Precharged completion alone is not energy autonomy.</p>
<div class="pair"><section><h2>Phase 6C finite screen</h2><table><thead><tr><th>Disposition</th><th>Count</th></tr></thead><tbody>{grid}</tbody></table><p>Eligibility mismatches: {_count(c["eligibility_mismatches"])}.</p></section>
<section><h2>Phase 6D reset comparisons</h2><table><thead><tr><th>Disposition</th><th>Count</th></tr></thead><tbody>{risk_rows}</tbody></table><p>Oracle mismatches: {_count(d["oracle_mismatches"])}; core state or semantic changes: {_count(d["state_or_semantic_changes"])}.</p></section></div>
<h2>Conservative screening tradeoff</h2>
<p>Core-eligible: {core}. Hypothetical core AND advisory: {joint}. Core-eligible but advisory withheld: {withheld}. Advisory positive/core veto: {veto}, including {_count(d["hidden_bias_positive_core_veto"])} hidden-common-bias cases. These are reset-snapshot comparisons and hypothetical conjunctions, not measured completions or a reliability rate.</p>
<h2>Host performance observation</h2><p>Reference median {t_ref:.3f} s; prepared median {t_opt:.3f} s. {_count(e["recorded_pairs"])} recorded matched pairs. Current reference/prepared full reports matched byte-for-byte; archived timing was not rerun for 6F.</p>
<h2>Historical evidence traceability</h2><table><thead><tr><th>Phase</th><th>Immutable commit</th><th>Verified file entries</th></tr></thead><tbody>{phases}</tbody></table>
<p>Original V5 manifest: {_count(hist["baseline_manifest"]["source_inputs"])} source and {_count(hist["baseline_manifest"]["outputs"])} output hashes checked. Latest additive file entries verified: {_count(hist["latest_unique_entries_verified"])}.</p>
<h2>Scientific boundaries</h2><ul>{limitations}</ul>
<footer>Report SHA-256: <span class="mono">{_text(r["report_sha256"])}</span><br>Digest identifies the supplied report, not authenticated hardware or independent peer review. Static local view; no network or controls.</footer>
</main></body></html>'''
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise StudioReportError(f"Malformed report metrics: {exc}") from exc


def main(argv: Sequence[str] | None=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True,help="New HTML file (never overwrite)")
    args=parser.parse_args(argv)
    try:
        with args.report.open("rb") as f:
            content=render_html(f.read(MAX_BYTES+1))
        with args.output.open("x",encoding="utf-8") as f:
            f.write(content)
    except (StudioReportError,OSError) as exc:
        parser.exit(2,f"Studio report rejected: {exc}\n")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
