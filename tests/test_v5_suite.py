"""Comprehensive V5 integration, C17 differential, HAL recovery, lab schema, and Studio tests."""

from __future__ import annotations

import csv
import ctypes
import json
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from kinetic_mesh import (
    DEFAULT_V4_WORKLOAD,
    CertificationBounds,
    HILReplayAdapter,
    LabValidationError,
    compare_pointwise_conservative_bounds,
    generate_example_lab_fixtures,
    list_lab_qualification_templates,
    load_and_validate_lab_bundle,
    load_profile,
    measure_c17_host_footprint_and_latency,
    replay_workload_differential,
    run_v5_end_to_end_walkthrough,
)
from kinetic_mesh.embedded_bridge import (
    KM_CONTRACT_MAGIC,
    KM_SCHEMA_MAJOR,
    KM_SCHEMA_MINOR,
    KmCert,
    KmHal,
    KmHostMockCtx,
    KmJournal,
    load_c17_library,
    new_c_journal,
    to_c_bounds,
    to_c_job,
    to_c_task_spec,
)
from kinetic_mesh.models import ElectricalBufferConfig
from kinetic_mesh.pulse import HarvestPulseEvent, build_wearable_harvest_events
from kinetic_mesh.scheduler import _JobArrival
from kinetic_mesh.studio_server import start_studio_server


# ---------------------------------------------------------------------------
# Phase 5A: Portable C17 Runtime, Checked Arithmetic, HAL & Differential Replay
# ---------------------------------------------------------------------------


def test_c17_footprint_schema_version_overflow_and_tampering_guards() -> None:
    """Verify C17 struct footprint, schema checks, overflow bounds, authority forgery, and unpayable overhead."""
    lib = load_c17_library(force_rebuild=True)
    fp = measure_c17_host_footprint_and_latency()
    assert fp["host_ns_per_admission"] > 0.0
    assert fp["ram_sizeof_kernel_state_bytes"] == ctypes.sizeof(KmJournal)
    assert fp["ram_sizeof_cert_bytes"] == ctypes.sizeof(KmCert)
    assert fp["shlib_file_bytes"] > 1000
    assert fp["hal_mode"] == "HOST_ONLY_MOCK_HAL"
    assert "UNAVAILABLE" in fp["mcu_timing_benchmark"]
    assert "UNAVAILABLE" in fp["mcu_energy_benchmark"]

    buf = ElectricalBufferConfig(0.008, 5.0, 1.8, 2.5, 40.0, 0.86, 0.012)
    bnds = CertificationBounds.from_buffer(buf)
    cb = to_c_bounds(buf, bnds)
    assert lib.km_validate_bounds(ctypes.byref(cb)) == 0

    # 1. Unknown schema version & bad magic fail closed cleanly
    cb_bad_ver = to_c_bounds(buf, bnds)
    cb_bad_ver.schema_major = 99
    assert lib.km_validate_bounds(ctypes.byref(cb_bad_ver)) == 1  # KM_REASON_UNKNOWN_SCHEMA_VERSION

    # 2. Missing / zero efficiency fails closed (never divide by zero!)
    cb_zero_eff = to_c_bounds(buf, bnds)
    cb_zero_eff.reg_eff_lower_ppm = 0
    assert lib.km_validate_bounds(ctypes.byref(cb_zero_eff)) == 3  # KM_REASON_MISSING_OR_INCOMPLETE_BOUNDS

    spec = DEFAULT_V4_WORKLOAD[1]  # ble_beacon
    job = _JobArrival(job_id=10, spec=spec, arrival_s=0.0, abs_deadline_s=0.20)
    cjob = to_c_job(job, {spec.task_id: 1})
    ck = new_c_journal(e_cap_nj=45_000_000, is_on=True)

    # 3. Overflow check on time_us + certificate_ttl_us -> returns KM_REASON_INVALID_INPUT_OR_OVERFLOW (2)
    ck_ovf = new_c_journal(e_cap_nj=45_000_000, is_on=True)
    ck_ovf.time_us = (1 << 64) - 500
    cert_ovf = KmCert()
    rc_ovf = lib.km_certify_admission(ctypes.byref(ck_ovf), ctypes.byref(cb), ctypes.byref(cjob), ctypes.byref(cert_ovf))
    assert rc_ovf == 2
    assert cert_ovf.decision == 0  # INSUFFICIENT_EVIDENCE

    # 4. Unreleased job check (time_us < release_us)
    cjob_future = to_c_job(_JobArrival(job_id=11, spec=spec, arrival_s=0.5, abs_deadline_s=0.8), {spec.task_id: 1})
    cert_fut = KmCert()
    rc_fut = lib.km_certify_admission(ctypes.byref(ck), ctypes.byref(cb), ctypes.byref(cjob_future), ctypes.byref(cert_fut))
    assert rc_fut == 4  # KM_REASON_JOB_NOT_YET_RELEASED
    assert cert_fut.decision == 2  # DEFER

    # 5. Valid cert -> forged decision / altered reserved energy / swapped spec / replay / unpayable overhead
    cert_ok = KmCert()
    assert lib.km_certify_admission(ctypes.byref(ck), ctypes.byref(cb), ctypes.byref(cjob), ctypes.byref(cert_ok)) == 0
    assert cert_ok.decision == 1  # ALLOW

    # Forged reserved_energy_nj
    cert_forged = KmCert()
    ctypes.memmove(ctypes.byref(cert_forged), ctypes.byref(cert_ok), ctypes.sizeof(KmCert))
    cert_forged.reserved_energy_nj += 100
    assert lib.km_revalidate_and_authorize(ctypes.byref(ck), ctypes.byref(cb), ctypes.byref(cert_forged), ctypes.byref(cjob)) == 13

    # Same-ID swapped task spec
    job_swapped = _JobArrival(job_id=10, spec=replace(spec, energy_j=spec.energy_j * 2.0), arrival_s=0.0, abs_deadline_s=0.20)
    cjob_swapped = to_c_job(job_swapped, {spec.task_id: 1})
    assert lib.km_revalidate_and_authorize(ctypes.byref(ck), ctypes.byref(cb), ctypes.byref(cert_ok), ctypes.byref(cjob_swapped)) == 15

    # Authorize once legitimately, then replay fails
    assert lib.km_revalidate_and_authorize(ctypes.byref(ck), ctypes.byref(cb), ctypes.byref(cert_ok), ctypes.byref(cjob)) == 0
    assert lib.km_revalidate_and_authorize(ctypes.byref(ck), ctypes.byref(cb), ctypes.byref(cert_ok), ctypes.byref(cjob)) == 14

    # Unpayable overhead fails closed (KM_REASON_OVERHEAD_UNPAYABLE_FAIL_CLOSED = 18)
    ck_tight = new_c_journal(e_cap_nj=10_000, is_on=True)
    assert lib.km_deduct_scheduler_overhead(ctypes.byref(ck_tight), ctypes.byref(cb), ctypes.byref(cjob.spec)) == 18


def test_c17_pointwise_conservative_rounding_and_randomized_differential_harness() -> None:
    """Verify fixed-point rounding conservatively bounds float64 across thresholds & randomized traces."""
    buf = ElectricalBufferConfig(0.008, 5.0, 1.8, 2.5, 40.0, 0.86, 0.012)
    bnds = CertificationBounds.from_buffer(buf)

    # Pointwise rounding envelope checks (including tight boundary energies near startup & cutoff)
    for soc in (0.10, 0.215, 0.25, 0.50, 0.85):
        e_cap = soc * 0.5 * buf.capacitance_f * (buf.v_max_v ** 2)
        for spec in DEFAULT_V4_WORKLOAD[:3]:
            pw = compare_pointwise_conservative_bounds(e_cap_j=e_cap, is_on=False, buf=buf, bounds=bnds, spec=spec)
            assert pw["rc"] == 0
            assert pw["c17_never_underestimates_demand"] is True
            assert pw["c17_voc_low_uv"] <= pw["python_voc_low_uv"] + 1.0

    # Randomized differential traces comparing Python V4.1 vs C17 across seeds
    rng = np.random.default_rng(501)
    for seed_i in range(4):
        events: list[HarvestPulseEvent] = []
        t = 0.0
        while t < 8.0:
            dur = float(rng.uniform(0.02, 0.06))
            p_mw = float(rng.uniform(0.05, 1.60))
            events.append(HarvestPulseEvent(start_s=t, end_s=min(8.0, t + dur), power_mw=p_mw))
            t += float(rng.uniform(0.25, 0.70))

        diff = replay_workload_differential(
            tasks=DEFAULT_V4_WORKLOAD[:3],
            duration_s=8.0,
            harvest_events=events,
            buf=buf,
            bounds=bnds,
            initial_buffer_soc=0.22 + 0.02 * seed_i,
            precharged_already_awake=False,
        )
        dc = diff["differential_comparison"]
        assert dc["c17_at_least_as_safe_brownouts"] is True
        assert dc["c17_never_exceeds_python_optimism"] is True
        assert abs(diff["c17_portable_runtime"]["conservation_residual_j"]) < 1e-10


def test_c17_host_hal_execution_and_power_failure_journal_recovery(tmp_path: Path) -> None:
    """Exercise C17 host-only HAL mock execution, brownout handling, and binary NVM journal recovery."""
    lib = load_c17_library()
    buf = ElectricalBufferConfig(0.02, 5.0, 1.8, 1.5, 40.0, 0.86, 0.012)
    bnds = CertificationBounds.from_buffer(buf)
    cb = to_c_bounds(buf, bnds)
    spec = DEFAULT_V4_WORKLOAD[1]
    job = _JobArrival(job_id=30, spec=spec, arrival_s=0.0, abs_deadline_s=0.30)
    cjob = to_c_job(job, {spec.task_id: 1})

    jfile = tmp_path / "c17_hal_journal.bin"
    ctx = KmHostMockCtx(
        now_us=0,
        v_bus_uv=3_400_000,
        i_sense_ua=5_000,
        c_nom_uf=20_000,
        e_cap_nj=55_000_000,
        esr_mohm=1500,
        reg_eff_ppm=860_000,
        leakage_uw=12,
        v_min_cutoff_uv=1_800_000,
        inject_midburst_brownout=False,
        brownout_waste_pct=50,
    )
    hal = KmHal()
    lib.km_hal_init_host_mock(ctypes.byref(hal), ctypes.byref(ctx), str(jfile).encode("utf-8"))
    assert hal.is_host_mock is True

    # 1. Nominal execution via HAL writes COMMITTED_COMPLETE journal
    ck = new_c_journal(e_cap_nj=55_000_000, is_on=True)
    cert = KmCert()
    assert lib.km_certify_admission(ctypes.byref(ck), ctypes.byref(cb), ctypes.byref(cjob), ctypes.byref(cert)) == 0
    comp = ctypes.c_bool(False)
    inter = ctypes.c_bool(False)
    assert (
        lib.km_execute_certified_job_with_hal(
            ctypes.byref(ck), ctypes.byref(cb), ctypes.byref(cert), ctypes.byref(cjob), ctypes.byref(hal),
            ctypes.byref(comp), ctypes.byref(inter),
        )
        == 0
    )
    assert comp.value is True and inter.value is False
    assert ck.journal_phase == 4  # COMMITTED_COMPLETE
    assert ck.useful_by_category_nj[cjob.spec.category] == cjob.spec.energy_nj

    # 2. Simulate dirty crash during RESERVED phase across fresh journal recovery
    job2 = _JobArrival(job_id=31, spec=spec, arrival_s=0.05, abs_deadline_s=0.40)
    cjob2 = to_c_job(job2, {spec.task_id: 1})
    ck.time_us = 50_000
    ctx.now_us = 50_000
    cert2 = KmCert()
    assert lib.km_certify_admission(ctypes.byref(ck), ctypes.byref(cb), ctypes.byref(cjob2), ctypes.byref(cert2)) == 0
    assert lib.km_revalidate_and_authorize(ctypes.byref(ck), ctypes.byref(cb), ctypes.byref(cert2), ctypes.byref(cjob2)) == 0
    # Write RESERVED dirty state directly to NVM and recover cleanly
    rec_fp = tmp_path / "dirty_reserved.bin"
    ctx_rec = KmHostMockCtx()
    hal_rec = KmHal()
    lib.km_hal_init_host_mock(ctypes.byref(hal_rec), ctypes.byref(ctx_rec), str(rec_fp).encode("utf-8"))
    rec_fp.write_bytes(ctypes.string_at(ctypes.byref(ck), ctypes.sizeof(KmJournal)))

    recovered = KmJournal()
    crashed_phase = ctypes.c_int(0)
    assert (
        lib.km_recover_journal_with_hal(
            ctypes.byref(hal_rec), ctypes.byref(cb), 500_000, 10_000,
            ctypes.byref(recovered), ctypes.byref(crashed_phase),
        )
        == 0
    )
    assert crashed_phase.value == 2  # KM_PHASE_RESERVED
    assert recovered.mode == 1  # KM_MODE_DEGRADED_RECOVERY
    assert recovered.active_reservation_nj == 0
    assert recovered.wasted_interrupted_nj >= 500_000
    assert recovered.useful_by_category_nj[cjob.spec.category] == cjob.spec.energy_nj  # Uncorrupted!


# ---------------------------------------------------------------------------
# Phase 5B: Laboratory Bundle Validation, Immutability & HIL Adapter Tests
# ---------------------------------------------------------------------------


def test_lab_bundle_immutable_validation_and_malformed_rejections(tmp_path: Path) -> None:
    """Verify immutable SHA-256 lineage and strict rejection of clipping, drift, gaps, duplicates, NaNs, and bad provenance."""
    paths = generate_example_lab_fixtures(tmp_path / "fixtures")
    clean_dir = paths["clean_fixture"]
    bundle = load_and_validate_lab_bundle(clean_dir)
    assert bundle.is_raw_immutable is True
    assert bundle.manifest.is_synthetic is True
    assert len(bundle.raw_files_sha256) == 7
    assert bundle.row_counts["harvested_vi"] == 14

    # Faulted prebuilt fixture fails cleanly without repairing clipping
    with pytest.raises(LabValidationError, match="SENSOR_CLIPPING"):
        load_and_validate_lab_bundle(paths["faulted_fixture"])

    def _clone(name: str) -> Path:
        dst = tmp_path / name
        shutil.copytree(clean_dir, dst)
        return dst

    # 1. Contradictory provenance: is_synthetic=True + measured_lab
    d1 = _clone("bad_prov")
    m1 = json.loads((d1 / "manifest.json").read_text())
    m1["data_classification"] = "measured_lab"
    (d1 / "manifest.json").write_text(json.dumps(m1))
    with pytest.raises(LabValidationError, match="CONTRADICTORY_PROVENANCE"):
        load_and_validate_lab_bundle(d1)

    # 2. Clock drift exceeding tolerance
    d2 = _clone("bad_drift")
    h_txt = (d2 / "harvested_vi.csv").read_text().splitlines()
    parts = h_txt[1].split(",")
    parts[2] = "0.50045"
    h_txt[1] = ",".join(parts)
    (d2 / "harvested_vi.csv").write_text("\n".join(h_txt) + "\n")
    with pytest.raises(LabValidationError, match="CLOCK_DRIFT"):
        load_and_validate_lab_bundle(d2)

    # 3. Duplicate row
    d3 = _clone("bad_dup")
    h_lines = (d3 / "harvested_vi.csv").read_text().splitlines()
    h_lines.append(h_lines[1])
    (d3 / "harvested_vi.csv").write_text("\n".join(h_lines) + "\n")
    with pytest.raises(LabValidationError, match="DUPLICATE_ROW"):
        load_and_validate_lab_bundle(d3)

    # 4. Non-finite NaN entry
    d4 = _clone("bad_nan")
    h_lines4 = (d4 / "harvested_vi.csv").read_text().splitlines()
    p4 = h_lines4[2].split(",")
    p4[8] = "NaN"
    h_lines4[2] = ",".join(p4)
    (d4 / "harvested_vi.csv").write_text("\n".join(h_lines4) + "\n")
    with pytest.raises(LabValidationError, match="NON_FINITE"):
        load_and_validate_lab_bundle(d4)

    # 5. Force/harvester alignment mismatch
    d5 = _clone("bad_align")
    fd_lines = (d5 / "force_displacement.csv").read_text().splitlines()
    fd_p = fd_lines[1].split(",")
    fd_p[2] = "0.600"
    fd_lines[1] = ",".join(fd_p)
    (d5 / "force_displacement.csv").write_text("\n".join(fd_lines) + "\n")
    with pytest.raises(LabValidationError, match="ALIGNMENT_MISMATCH"):
        load_and_validate_lab_bundle(d5)

    # 6. HIL Replay Adapter & Proposed Protocols Check
    hil = HILReplayAdapter()
    hil_res = hil.run_qualification(bundle)
    assert hil_res["physical_hardware_integrated"] is False
    assert hil_res["held_out_validation"]["out_of_domain_points"] >= 1
    assert hil_res["differential_replay"]["differential_comparison"]["c17_at_least_as_safe_brownouts"] is True

    templates = list_lab_qualification_templates()
    assert len(templates) == 6
    assert all(t["protocol_status"] == "PROPOSED_PROTOCOL_NOT_EXECUTED" for t in templates)


# ---------------------------------------------------------------------------
# Phase 5C & 5D: Live Local Studio Server, Exports & End-to-End Walkthrough
# ---------------------------------------------------------------------------


def test_studio_live_http_endpoints_lab_import_and_exports() -> None:
    """Exercise live ephemeral localhost HTTP server endpoints, strict JSON/CSV/summary export, and error handling."""
    srv = start_studio_server(host="127.0.0.1", port=0, open_browser=False)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base_url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        # 1. Serve index HTML
        with urllib.request.urlopen(base_url + "/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "Kinetic-Mesh-Sim V5" in html

        # 2. Bootstrap config & C17 footprint
        with urllib.request.urlopen(base_url + "/api/bootstrap") as resp:
            boot = json.loads(resp.read().decode("utf-8"))
        assert boot["host_mode"] == "LOCAL_ONLY_127_0_0_1_NO_CLOUD"
        assert len(boot["zones"]) == 13

        def _post(path: str, payload: dict) -> tuple[int, dict]:
            req = urllib.request.Request(
                base_url + path,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req) as r:
                    return r.status, json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read().decode("utf-8"))

        # 3. Run analysis twice on identical params -> identical config_hash & metrics
        st1, a1 = _post("/api/analyze", boot["default_request"])
        st2, a2 = _post("/api/analyze", boot["default_request"])
        assert st1 == 200 and st2 == 200
        assert a1["config_hash"] == a2["config_hash"]
        assert a1["qualification_badge"] == "SHORT_HORIZON_INITIAL_CHARGE_DRAINED"

        # 4. Require harvest sustainability -> explicitly shows NO_FEASIBLE_DESIGN never approved!
        st3, a_sust = _post("/api/analyze", {**boot["default_request"], "require_harvest_sustainable": True})
        assert st3 == 200
        assert a_sust["qualification_badge"] == "NO_FEASIBLE_DESIGN"

        # 5. Lab import clean (200) vs faulted (400)
        st_l1, lab_ok = _post("/api/lab/import", {"fixture_id": "synthetic_walking_fixture"})
        assert st_l1 == 200
        assert lab_ok["physical_hardware_integrated"] is False
        st_l2, lab_err = _post("/api/lab/import", {"fixture_id": "faulted_clipping_fixture"})
        assert st_l2 == 400
        assert "SENSOR_CLIPPING" in lab_err["error"]

        # 6. Export CSV / Summary / Strict JSON
        for fmt in ("summary", "csv", "json"):
            st_e, ex_d = _post("/api/export", {"format": fmt, "analysis": a1})
            assert st_e == 200 and len(ex_d["content"]) > 50
            if fmt == "json":
                json.loads(ex_d["content"])
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_v5_end_to_end_walkthrough_and_cli_outputs(tmp_path: Path) -> None:
    """Verify full V5 CLI walkthrough produces deterministic strict JSON, CSV, and summary files."""
    cmd = [
        sys.executable,
        "-m",
        "kinetic_mesh.cli",
        "--v5-walkthrough",
        "--v3-output-dir",
        str(tmp_path),
        "--seed",
        "42",
        "--json",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    wk = json.loads(proc.stdout)
    assert wk["v5_study_version"] == "0.5.0"
    assert wk["license"] == "PolyForm-Noncommercial-1.0.0"
    assert wk["physical_hardware_integrated"] is False
    assert "UNAVAILABLE" in wk["mcu_benchmark_status"]
    assert "SENSOR_CLIPPING" in wk["lab_integration"]["faulted_fixture_rejected"]
    assert wk["v4_1_uncertainty_study_summary"]["strict_harvest_sustainable_status"] == "NO_FEASIBLE_DESIGN"
    assert wk["parameter_provenance"]["counts"]["measured"] == 0

    for fname in (
        "v5_walkthrough_report.json",
        "v5_studio_export.json",
        "v5_studio_metrics.csv",
        "v5_studio_summary.md",
    ):
        assert (tmp_path / fname).exists() and (tmp_path / fname).stat().st_size > 100
