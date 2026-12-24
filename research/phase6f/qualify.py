"""Final reproducibility reconciliation (requires local Git history).

No download, hardware, operational authority or timing rerun. Each historical
manifest is checked against its immutable phase commit; current source checks
select the latest digest for intentionally superseded paths.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import runpy
import subprocess

from kinetic_mesh.plugins.aerospace_assurance import observe_baseline
from kinetic_mesh.plugins.aerospace_fault_lab import run_campaign

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "f654874fd497057092829d467590844a93198b57"
PHASES = {
    "6A": "7aae5a689dca8cb15c054975dab3affef4ba7bbf",
    "6B": "50b6800d67c32fc9539e39d5acddd32734adedb6",
    "6C": "13748820245556c55c757bba2648d82eb0c88d03",
    "6D": "f9d5eab8946045bcea181b84b40d966857105b9e",
    "6E": "5583fe7f57c8a7a936ce0557fef71bb24c1afb71",
}
PHASE6A_FILES = (
    "docs/PHASE6A_AEROSPACE_ASSURANCE.md",
    "research/phase6a/baseline_isolation.json",
    "research/phase6a/observed_baseline_record.json",
    "src/kinetic_mesh/plugins/__init__.py",
    "src/kinetic_mesh/plugins/aerospace_assurance.py",
    "tests/test_aerospace_phase6a.py",
)
SCHEMA = "kinetic-mesh.phase6f.qualification.1"
ORIGINAL_6F = "71f91011aef59f6f2d251bef33d6d6239755bfc2"
HARDENED_PATHS = {"src/kinetic_mesh/plugins/aerospace_scenarios.py"}


def canonical(value) -> bytes:
    return json.dumps(value,sort_keys=True,separators=(",",":"),
                      ensure_ascii=True,allow_nan=False).encode("utf-8")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_relative(path: str) -> str:
    p=PurePosixPath(path)
    if p.is_absolute() or not p.parts or ".." in p.parts or "\\" in path:
        raise ValueError(f"Invalid manifest path: {path}")
    return path


def git_blob(commit: str,path: str) -> bytes:
    process=subprocess.run(["git","show",f"{commit}:{_safe_relative(path)}"],
                           cwd=ROOT,capture_output=True)
    if process.returncode:
        raise RuntimeError(f"Missing historical blob {commit}:{path}; full Git history required")
    return process.stdout


def current_blob(path: str) -> bytes:
    path=_safe_relative(path)
    target=(ROOT/path).resolve(strict=True)
    if not target.is_relative_to(ROOT):
        raise ValueError(f"Path outside repository: {path}")
    return target.read_bytes()


def require_equal(observed,expected,label):
    # Not a bare assert: check remains enabled under python -O.
    if observed!=expected:
        raise RuntimeError(f"Qualification discrepancy: {label}")


def verify_history() -> dict:
    baseline_manifest="outputs/v5_evidence_manifest.json"
    raw=git_blob(BASELINE,baseline_manifest)
    require_equal(current_blob(baseline_manifest),raw,"baseline manifest identity")
    base=json.loads(raw)
    base_counts={}
    for group in ("source_inputs","outputs"):
        files=base[group]
        for path,digest in files.items():
            require_equal(sha(git_blob(BASELINE,path)),digest,f"historical baseline {path}")
            require_equal(sha(current_blob(path)),digest,f"current baseline {path}")
        base_counts[group]=len(files)

    latest={}
    historical=[]
    superseded=[]
    for phase,commit in PHASES.items():
        if phase=="6A":
            # No original 6A manifest; independently identify the six committed files.
            declared={p:sha(git_blob(commit,p)) for p in PHASE6A_FILES}
            manifest_path=None
        else:
            manifest_path=f"research/phase{phase.lower()}/manifest.json"
            manifest_raw=git_blob(commit,manifest_path)
            require_equal(current_blob(manifest_path),manifest_raw,f"{phase} manifest identity")
            declared=json.loads(manifest_raw)["sha256"]
        for p,digest in declared.items():
            require_equal(sha(git_blob(commit,p)),digest,f"historical {phase} {p}")
            if p in latest and latest[p]["digest"]!=digest:
                superseded.append({"path":p,"historical_phase":latest[p]["phase"],
                                   "replacement_phase":phase})
            latest[p]={"phase":phase,"digest":digest}
        historical.append({"phase":phase,"commit":commit,"verified_entries":len(declared),
                           "manifest_present":manifest_path is not None})

    # Verify deliberate 6F hardening against the old 6F immutable commit
    # and the newest current manifest, rather than changing previous manifests.
    current_manifest=json.loads(current_blob("research/phase6f/manifest.json"))
    hardening_paths=[]
    for path,record in latest.items():
        if path in HARDENED_PATHS:
            require_equal(sha(git_blob(ORIGINAL_6F,path)),record["digest"],
                          f"original 6F superseded source {path}")
            replacement=current_manifest["sha256"][path]
            require_equal(sha(current_blob(path)),replacement,f"current hardened source {path}")
            if replacement==record["digest"]:
                raise RuntimeError("Expected hardening replacement not present")
            hardening_paths.append({"path":path,"historical_phase":record["phase"],
                                    "checkpoint":ORIGINAL_6F,"replacement":"6F-hardening"})
        else:
            require_equal(sha(current_blob(path)),record["digest"],f"latest source {path}")

    return {"baseline_commit":BASELINE,"baseline_manifest":base_counts,
            "historical_phases":historical,
            "historical_entries_verified":sum(x["verified_entries"] for x in historical),
            "latest_unique_entries_verified":len(latest),
            "historical_manifest_files_unchanged":4,
            "superseded_paths":superseded,
            "hardening_superseded_paths":hardening_paths}


def replay() -> dict:
    original=observe_baseline(current_blob("outputs/v5_walkthrough_report.json")).report()
    archived_a=json.loads(current_blob("research/phase6a/observed_baseline_record.json"))
    require_equal(canonical(original),canonical(archived_a),"6A observation")
    isolation=json.loads(current_blob("research/phase6a/baseline_isolation.json"))
    require_equal(all(r["before_sha256"]==r["after_sha256"] and r["byte_identical"]
                      for r in isolation["comparison_rows"]),True,"6A recorded baseline profile matches")

    observed_b=runpy.run_path(str(ROOT/"research/phase6b/replay.py"))["run"]()
    archive_b=json.loads(current_blob("research/phase6b/scenario_evidence.json"))
    require_equal(canonical(observed_b),canonical(archive_b),"6B fixture/core smoke")
    observed_c=runpy.run_path(str(ROOT/"research/phase6c/replay.py"))["run"]()
    archive_c=json.loads(current_blob("research/phase6c/advisory_evidence.json"))
    require_equal(canonical(observed_c),canonical(archive_c),"6C finite oracle")

    reference=run_campaign(use_prepared=False)
    prepared=run_campaign(use_prepared=True)
    require_equal(canonical(prepared),canonical(reference),"6D whole reference/prepared")
    compact={k:v for k,v in prepared.items() if k!="rows"}
    archived_d=json.loads(current_blob("research/phase6d/fault_lab_summary.json"))
    require_equal(canonical(compact),canonical(archived_d),"6D compact archive")
    perf=json.loads(current_blob("research/phase6e/host_performance_observation.json"))
    require_equal(perf["entire_report_sha256"],sha(canonical(prepared)),"6E full report digest")
    for pair in perf["paired_runs"]:
        require_equal(pair["rows_sha256"],prepared["rows_sha256"],"6E historical row digest")
        require_equal(pair["entire_report_byte_identical"],True,"6E recorded full correspondence")
        require_equal(pair["archived_phase6d_summary_identical"],True,"6E recorded summary match")

    return {
        "phase6a_record_sha256":original["record_sha256"],
        "phase6a_historical_profile_matches":len(isolation["comparison_rows"]),
        "phase6b": {
            "scenarios":[{"profile":x["profile"],"energy_nj":x["input_budget"]["supplied_harvest_energy_nj"],
                          "complete_window_jobs":x["input_budget"]["complete_deadline_window_jobs"],
                          "scenario_sha256":x["scenario_sha256"]} for x in observed_b["scenarios"]],
            "zero_charge_zero_harvest_control":observed_b["zero_charge_zero_harvest_control"],
        },
        "phase6c":observed_c["finite_grid"],
        "phase6d":{
            "totals":compact["totals"],"core_decisions":compact["core_decisions"],
            "advisory_dispositions":compact["advisory_dispositions"],
            "hidden_bias_positive_core_veto":compact["hidden_bias_positive_core_veto"],
            "oracle_mismatches":compact["oracle_mismatches"],
            "state_or_semantic_changes":compact["state_or_semantic_changes"],
            "rows_sha256":compact["rows_sha256"],
            "fault_cardinality_summary":compact["fault_cardinality_summary"],
        },
        "phase6e":{
            "recorded_host_median_reference_ns":perf["median_reference_ns"],
            "recorded_host_median_prepared_ns":perf["median_prepared_ns"],
            "recorded_host_median_ratio":perf["median_ratio_reference_over_prepared"],
            "recorded_pairs":len(perf["paired_runs"]),
            "full_report_sha256":sha(canonical(prepared)),
            "timing_reexecuted_in_6f":False,
            "current_full_reference_prepared_byte_identical":True,
        }
    }


def run() -> dict:
    report={
        "schema":SCHEMA,
        "scope":"OFFLINE_SYNTHETIC_NONCRITICAL_CIVILIAN_WEARABLE_RESEARCH",
        "qualification_status":"SYNTHETIC_EVIDENCE_REPLAY_VERIFIED",
        "authority":"NONE",
        "history":verify_history(),
        "replay":replay(),
        "limitations":[
            "No aerospace hardware, flight-control, life-support or measured device qualification.",
            "No task dispatch by the plugin or 6D reset snapshot experiment.",
            "Declared dependency roots do not establish physical independence.",
            "Hypothetical advisory conjunctions do not measure task completion or actual availability.",
            "Host timing is archival telemetry, not MCU, GPU or physical power evidence.",
        ]
    }
    report["report_sha256"]=sha(canonical(report))
    return report


if __name__=="__main__":
    print(json.dumps(run(),indent=2,sort_keys=True,allow_nan=False))
