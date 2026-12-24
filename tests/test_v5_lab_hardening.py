"""Reject inconsistent lab inputs before calibration or synthetic HIL replay."""
import csv
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from kinetic_mesh import lab_integration as lab


@pytest.fixture
def bundle_dir(tmp_path):
    source = Path(__file__).resolve().parents[1] / "examples/lab/synthetic_walking_fixture"
    return Path(shutil.copytree(source, tmp_path / "lab"))


def change_csv(bundle, table, edit):
    p = bundle / f"{table}.csv"
    with p.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    fields = tuple(rows[0])
    edit(rows)
    with p.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fields)
        w.writeheader()
        w.writerows(rows)


@pytest.mark.parametrize(("table", "column", "value", "reason"), [
    ("harvested_vi", "channel", "unknown", "INVALID_CHANNEL"),
    ("harvested_vi", "v_load_v", "0", "INCONSISTENT_VI_ENERGY"),
    ("harvested_vi", "i_load_ma", "0", "INCONSISTENT_VI_ENERGY"),
    ("rail_vi", "v_rail_v", "0", "INCONSISTENT_VI_ENERGY"),
    ("rail_vi", "i_rail_ma", "0", "INCONSISTENT_VI_ENERGY"),
    ("storage_state", "split", "unknown", "INVALID_SPLIT"),
    ("environmental_exposure", "split", "validation", "ALIGNMENT_MISMATCH"),
    ("rail_vi", "rail", "board", "missing wearable row"),
    ("harvested_vi", "dt_s", "0.9", "DURATION_MISMATCH"),
    ("force_displacement", "duration_s", "0.9", "DURATION_MISMATCH"),
    ("rail_vi", "dt_s", "0.9", "DURATION_MISMATCH"),
    ("task_outcomes", "observed_energy_j", "-0.01", "INVALID_TASK_OUTCOME"),
    ("task_outcomes", "deadline_s", "-1", "INVALID_TASK_OUTCOME"),
    ("task_outcomes", "observed_decision", "DENY", "INCONSISTENT_TASK_DECISION"),
    ("task_outcomes", "observed_decision", "DEFER", "INCONSISTENT_TASK_DECISION"),
])
def test_mutations_rejected(bundle_dir, table, column, value, reason):
    change_csv(bundle_dir, table, lambda rows: rows[0].update({column: value}))
    with pytest.raises(lab.LabValidationError, match=reason):
        lab.load_and_validate_lab_bundle(bundle_dir)


@pytest.mark.parametrize("table", ["force_displacement", "harvested_vi",
                                  "rail_vi", "environmental_exposure", "storage_state"])
def test_duplicate_location_rejected_even_with_distinct_id(bundle_dir, table):
    change_csv(bundle_dir, table, lambda rows: rows.append(dict(rows[0], record_id="new_id")))
    with pytest.raises(lab.LabValidationError, match="DUPLICATE_ROW"):
        lab.load_and_validate_lab_bundle(bundle_dir)


def test_missing_channel_is_not_imputed(bundle_dir):
    change_csv(bundle_dir, "harvested_vi", lambda rows: rows.pop(0))
    with pytest.raises(lab.LabValidationError, match="missing harvest channel"):
        lab.load_and_validate_lab_bundle(bundle_dir)


def test_board_cannot_overwrite_valid_wearable(bundle_dir):
    clean = lab.load_and_validate_lab_bundle(bundle_dir)
    def add_board(rows):
        rows.append(dict(rows[0], record_id="board-extra", rail="board", energy_j="99"))
    change_csv(bundle_dir, "rail_vi", add_board)
    with_board = lab.load_and_validate_lab_bundle(bundle_dir)
    assert with_board.experimental_dataset.harvester_records == clean.experimental_dataset.harvester_records
    assert with_board.row_counts["rail_vi"] == clean.row_counts["rail_vi"] + 1


def test_paths_confined_and_bytes_hashed(bundle_dir):
    p = bundle_dir / "manifest.json"
    man = json.loads(p.read_bytes())
    b = lab.load_and_validate_lab_bundle(bundle_dir)
    assert b.raw_files_sha256["manifest.json"] == hashlib.sha256(p.read_bytes()).hexdigest()
    for table, rel in man["raw_files"].items():
        assert b.raw_files_sha256[table] == hashlib.sha256((bundle_dir / rel).read_bytes()).hexdigest()
    for value in ("../elsewhere.csv", "/tmp/elsewhere.csv", "ABC\\elsewhere.csv", "force_displacement.csv"):
        man["raw_files"]["harvested_vi"] = value
        p.write_text(json.dumps(man))
        with pytest.raises(lab.LabValidationError, match="INVALID_RAW_PATH"):
            lab.load_and_validate_lab_bundle(bundle_dir)


def test_rejected_fit_is_not_qualified(bundle_dir, monkeypatch):
    b = lab.load_and_validate_lab_bundle(bundle_dir)
    monkeypatch.setattr(lab, "calibrate_parameters", lambda *a, **k: SimpleNamespace(solver_success=False))
    with pytest.raises(lab.LabValidationError, match="CALIBRATION_NOT_QUALIFIED"):
        lab.HILReplayAdapter().run_qualification(b)


def test_no_measured_replay_intervals_means_no_harvest(bundle_dir, monkeypatch):
    b = lab.load_and_validate_lab_bundle(bundle_dir)
    orig = lab.replay_workload_differential
    seen = []
    def capture(**kw):
        seen.extend(kw["harvest_events"])
        return orig(**kw)
    monkeypatch.setattr(lab, "replay_workload_differential", capture)
    # First recorded wearable interval begins at 0.5 seconds.
    lab.HILReplayAdapter().run_qualification(b, replay_duration_s=0.25)
    assert seen == []


def test_truncated_replay_keeps_recorded_interval_power(bundle_dir, monkeypatch):
    b = lab.load_and_validate_lab_bundle(bundle_dir)
    orig = lab.replay_workload_differential
    seen = []
    def capture(**kw):
        seen.extend(kw["harvest_events"])
        return orig(**kw)
    monkeypatch.setattr(lab, "replay_workload_differential", capture)
    lab.HILReplayAdapter().run_qualification(b, replay_duration_s=0.75)
    assert len(seen) == 1
    row = b.rail_vi[0]
    assert seen[0].start_s == row["timestamp_s"]
    assert seen[0].end_s == 0.75
    assert seen[0].power_mw == pytest.approx(row["energy_j"] / row["dt_s"] * 1000)


def test_replay_uses_an_admitted_candidate_not_diagnostic_nominal(bundle_dir, monkeypatch):
    b = lab.load_and_validate_lab_bundle(bundle_dir)
    original_calibrate = lab.calibrate_parameters
    original_replay = lab.replay_workload_differential
    seen = {}
    def calibrate(*args, **kwargs):
        fit = original_calibrate(*args, **kwargs)
        seen["admitted"] = fit.admissible_vectors[0]
        fit.parameter_intervals["esr_ohm"]["nominal"] = 9999
        fit.parameter_intervals["regulator_eff"]["nominal"] = -1
        return fit
    def replay(**kwargs):
        seen["buffer"] = kwargs["buf"]
        return original_replay(**kwargs)
    monkeypatch.setattr(lab, "calibrate_parameters", calibrate)
    monkeypatch.setattr(lab, "replay_workload_differential", replay)
    lab.HILReplayAdapter().run_qualification(b, replay_duration_s=0.25)
    assert seen["buffer"].esr_ohm == seen["admitted"].esr_ohm
    assert seen["buffer"].regulator_efficiency == seen["admitted"].regulator_eff
