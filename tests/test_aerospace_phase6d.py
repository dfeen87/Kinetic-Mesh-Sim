"""Compound-fault comparison tests over reset snapshots, not live execution."""
from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from kinetic_mesh.plugins.aerospace_fault_lab import (
    FAULTS, CHARGE_REGIMES, BOUND_REGIMES, run_campaign, _prefix_energy,
)
from kinetic_mesh.plugins.aerospace_scenarios import PROFILES, generate_scenario

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def report():
    return run_campaign(seed=42)


def test_full_factorial_nonvacuity(report):
    rows = report["rows"]
    expected = len(PROFILES)*3*len(CHARGE_REGIMES)*len(BOUND_REGIMES)*2*(2**len(FAULTS))
    assert len(rows) == expected == 3072
    identities = {(r["scenario"],r["job_id"],r["charge_regime"],r["core_bound_regime"],
                   r["hidden_common_bias"],r["fault_mask"]) for r in rows}
    assert len(identities) == expected
    assert report["oracle_mismatches"] == 0
    assert report["state_or_semantic_changes"] == 0
    assert report["authority"] == "NONE"
    assert report["totals"]["evaluated"] == expected
    assert 0 < report["totals"]["core_allow"] < expected
    assert 0 < report["totals"]["advisory_eligible"] < expected
    assert report["hidden_bias_positive_core_veto"] > 0


def test_each_declared_fault_combination_nonpositive(report):
    groups=defaultdict(list)
    for row in report["rows"]:
        groups[row["fault_mask"]].append(row)
    assert set(groups) == set(range(32))
    for mask,rows in groups.items():
        assert len(rows) == 96
        if mask:
            assert not any(r["advisory_eligible"] for r in rows)
    assert any(r["advisory_eligible"] for r in groups[0])


def test_core_invariant_to_shadow_fault_injection(report):
    groups=defaultdict(set)
    for row in report["rows"]:
        key = (row["scenario"],row["job_id"],row["charge_regime"],row["core_bound_regime"])
        groups[key].add((row["core_decision"],tuple(row["core_reason_codes"])))
        assert row["core_semantic_and_state_unchanged"]
    assert len(groups) == 48
    assert all(len(decisions)==1 for decisions in groups.values())


def test_hypothetical_conjunction_can_never_promote_core_denial(report):
    for row in report["rows"]:
        assert row["hypothetical_core_and_naive"] == (row["core_decision"]=="ALLOW"
                                                       and row["naive_single_source_eligible"])
        assert row["hypothetical_core_and_advisory"] == (row["core_decision"]=="ALLOW"
                                                          and row["advisory_eligible"])
    t=report["totals"]
    assert t["core_and_advisory"] <= t["core_allow"]
    assert t["core_and_advisory"] <= t["core_and_naive"]
    assert t["core_eligible_advisory_withheld"] == t["core_allow"]-t["core_and_advisory"]


def test_hidden_bias_limit_and_zero_harvest_control(report):
    rows = [r for r in report["rows"] if r["scenario"]=="rest_zero_harvest"
            and r["charge_regime"]=="ZERO_INITIAL_SNAPSHOT"
            and r["core_bound_regime"]=="COMPLETE_MODEL_BOUNDS"
            and r["fault_mask"]==0]
    assert len(rows)==6
    for r in rows:
        assert r["causal_prefix_harvest_nj"]==0
        assert r["snapshot_energy_nj"]==0
        assert r["advisory_eligible"] is r["hidden_common_bias"]
        assert r["core_decision"]!="ALLOW"
        assert not r["hypothetical_core_and_advisory"]


def test_missing_core_evidence_vetoes_even_positive_advisory(report):
    rows=[r for r in report["rows"] if r["core_bound_regime"]=="MISSING_LEAKAGE_BOUND"]
    assert rows
    assert all(r["core_decision"]=="INSUFFICIENT_EVIDENCE" for r in rows)
    assert any(r["advisory_eligible"] for r in rows)
    assert not any(r["hypothetical_core_and_advisory"] for r in rows)


def test_summary_from_observed_rows(report):
    metrics = ["naive_single_source_eligible","advisory_eligible",
               "hypothetical_core_and_naive","hypothetical_core_and_advisory",
               "advisory_positive_core_veto"]
    names = ["naive_eligible","advisory_eligible","core_and_naive",
             "core_and_advisory","advisory_positive_core_veto"]
    for metric,name in zip(metrics,names):
        assert report["totals"][name] == sum(r[metric] for r in report["rows"])
    assert report["advisory_dispositions"] == dict(Counter(r["advisory_recommendation"] for r in report["rows"]))
    assert sum(report["advisory_dispositions"].values())==3072
    digest = hashlib.sha256(json.dumps(report["rows"],sort_keys=True,ensure_ascii=True,
                                       separators=(",",":"),allow_nan=False).encode()).hexdigest()
    assert digest == report["rows_sha256"]


@pytest.mark.parametrize("profile",PROFILES)
@pytest.mark.parametrize("t",[0,1,249,250,251,4000])
def test_prefix_excludes_all_future_harvest(profile,t):
    scene=generate_scenario(profile)
    # Independent per-millisecond prefix oracle (not the interval formula).
    oracle=sum(next(i.power_uw for i in scene.intervals if i.start_ms<=ms<i.end_ms)
               for ms in range(t))
    assert _prefix_energy(scene,t)==oracle


def test_bounded_subset_replays_exactly():
    kwargs={"profiles":["steady_wearable"],"fault_masks":[0,3,31]}
    a,b=run_campaign(**kwargs),run_campaign(**kwargs)
    assert a == b
    assert a["totals"]["evaluated"] == 72


@pytest.mark.parametrize("kwargs", [
    {"profiles":[]},{"profiles":["unknown"]},{"profiles":["steady_wearable","steady_wearable"]},
    {"fault_masks":[]},{"fault_masks":[True]},{"fault_masks":[-1]},{"fault_masks":[32]},
    {"fault_masks":[0,0]},
])
def test_invalid_campaign_selector(kwargs):
    with pytest.raises(ValueError):
        run_campaign(**kwargs)


def test_core_default_does_not_load_lab():
    code = ("import kinetic_mesh; import kinetic_mesh.cli; import sys;"
            "assert 'kinetic_mesh.plugins.aerospace_fault_lab' not in sys.modules")
    subprocess.run([sys.executable,"-c",code],cwd=ROOT,check=True)


def test_witnesses_are_observed_rows_and_cardinality_counts(report):
    assert all(r is not None and r in report["rows"] for r in report["witnesses"].values())
    rows=report["rows"]
    for group in report["fault_cardinality_summary"]:
        selected=[r for r in rows if len(r["faults"])==group["injected_fault_count"]]
        assert group["evaluated"]==len(selected)
        assert group["advisory_eligible"]==sum(r["advisory_eligible"] for r in selected)
    assert sum(g["evaluated"] for g in report["fault_cardinality_summary"])==3072
