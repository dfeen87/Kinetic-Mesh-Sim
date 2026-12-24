"""Finite, synthetic advisory-policy tests. No physical or runtime authority."""
from dataclasses import FrozenInstanceError, replace
from itertools import product
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from kinetic_mesh.plugins.aerospace_governance import assess, demo, policy, synthetic_evidence
from kinetic_mesh.plugins.aerospace_scenarios import generate_scenario

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def scene():
    return generate_scenario("steady_wearable", seed=42, horizon_ms=2000)


@pytest.fixture
def good(scene):
    return synthetic_evidence(scene, observed_at_ms=100, lower_nj=300_000, upper_nj=350_000)


def check(scene, evidence, t=100, job=0):
    return assess(scene, job_id=job, evaluation_ms=t, evidence=evidence)


def test_positive_nonvacuous_and_no_authority(scene, good):
    record = check(scene, good)
    assert record.recommendation == "RECOMMEND_ALLOW"
    assert record.reason == "ELIGIBLE_FOR_CORE_CHECK"
    assert record.minimum_screen_energy_nj == 214_000
    assert record.authority == "NONE"
    assert record.core_admission_required
    assert record.future_harvest_credit_nj == 0
    assert record.report()["record_sha256"] == hashlib.sha256(record.canonical_json()).hexdigest()
    with pytest.raises(FrozenInstanceError):
        record.authority = "ALLOW"


def test_order_and_replay_determinism(scene, good):
    a = check(scene, good)
    b = check(scene, tuple(reversed(good)))
    assert a.report() == b.report()
    assert a.canonical_json() == b.canonical_json()
    assert a.policy_sha256 == hashlib.sha256(
        json.dumps(policy(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@pytest.mark.parametrize("mutate,reason", [
    (lambda e: e[:1], "MISSING_OR_EXTRA_EVIDENCE"),
    (lambda e: (e[0], e[0]), "DUPLICATE_OR_MISSING_SOURCE"),
    (lambda e: (e[0], replace(e[1], source_id="unregistered")), "MALFORMED_OR_UNBOUND_EVIDENCE"),
    (lambda e: (e[0], replace(e[1], scenario_sha256="bad")), "MALFORMED_OR_UNBOUND_EVIDENCE"),
    (lambda e: (e[0], replace(e[1], dependency_roots=())), "MALFORMED_OR_UNBOUND_EVIDENCE"),
    (lambda e: (e[0], replace(e[1], dependency_roots=("Shared",))), "MALFORMED_OR_UNBOUND_EVIDENCE"),
    (lambda e: (e[0], replace(e[1], dependency_roots=("d","d"))), "MALFORMED_OR_UNBOUND_EVIDENCE"),
    (lambda e: (e[0], replace(e[1], dependency_roots=e[0].dependency_roots)), "SHARED_DECLARED_DEPENDENCY"),
    (lambda e: (e[0], replace(e[1], healthy=False)), "UNHEALTHY_SOURCE"),
    (lambda e: (e[0], replace(e[1], healthy=1)), "MALFORMED_OR_UNBOUND_EVIDENCE"),
    (lambda e: (e[0], replace(e[1], available_lower_nj=-1)), "MALFORMED_OR_UNBOUND_EVIDENCE"),
    (lambda e: (e[0], replace(e[1], available_upper_nj=1)), "MALFORMED_OR_UNBOUND_EVIDENCE"),
    (lambda e: (e[0], replace(e[1], available_lower_nj=True)), "MALFORMED_OR_UNBOUND_EVIDENCE"),
    (lambda e: (e[0], replace(e[1], available_upper_nj=float("inf"))), "MALFORMED_OR_UNBOUND_EVIDENCE"),
    (lambda e: (e[0], replace(e[1], observed_at_ms=101)), "FUTURE_OBSERVATION"),
    (lambda e: (e[0], replace(e[1], observed_at_ms=99)), "UNALIGNED_OBSERVATIONS"),
    (lambda e: (e[0], replace(e[1], available_lower_nj=350_001,
                              available_upper_nj=370_000)), "DISJOINT_ENERGY_INTERVALS"),
    (lambda e: (e[0], replace(e[1], available_lower_nj=250_000,
                              available_upper_nj=400_001)), "EXCESSIVE_UNCERTAINTY"),
])
def test_faults_fail_closed(scene, good, mutate, reason):
    record = check(scene, mutate(good))
    assert record.recommendation == "INSUFFICIENT_EVIDENCE"
    assert record.reason == reason
    assert record.authority == "NONE"
    assert record.core_admission_required


@pytest.mark.parametrize("lo,hi,decision,reason", [
    (214_000, 214_000, "RECOMMEND_ALLOW", "ELIGIBLE_FOR_CORE_CHECK"),
    (213_999, 214_000, "RECOMMEND_DEFER", "SCREEN_ENERGY_UNCERTAIN"),
    (213_999, 213_999, "RECOMMEND_DEFER", "SCREEN_ENERGY_INSUFFICIENT"),
    (214_000, 314_000, "RECOMMEND_ALLOW", "ELIGIBLE_FOR_CORE_CHECK"),
    (214_000, 314_001, "INSUFFICIENT_EVIDENCE", "EXCESSIVE_UNCERTAINTY"),
])
def test_exact_screen_boundaries(scene, lo, hi, decision, reason):
    ev = synthetic_evidence(scene, observed_at_ms=100, lower_nj=lo, upper_nj=hi)
    record = check(scene, ev)
    assert (record.recommendation, record.reason) == (decision, reason)


def test_union_not_optimistic_intersection(scene, good):
    e = (replace(good[0], available_lower_nj=210_000, available_upper_nj=260_000),
         replace(good[1], available_lower_nj=220_000, available_upper_nj=270_000))
    result = check(scene, e)
    assert result.observed_lower_nj == 210_000
    assert result.observed_upper_nj == 270_000
    assert result.recommendation == "RECOMMEND_DEFER"


def test_time_boundaries_and_truncation(scene, good):
    assert check(scene, good, t=196).recommendation == "RECOMMEND_ALLOW"
    assert check(scene, good, t=197).reason == "DEADLINE_IMPOSSIBLE"
    low = synthetic_evidence(scene, observed_at_ms=196, lower_nj=1, upper_nj=2)
    assert check(scene, low, t=196).recommendation == "RECOMMEND_DENY"
    later = next(j for j in scene.arrivals if j.release_ms == 500)
    assert check(scene, good, t=499, job=later.job_id).reason == "NOT_RELEASED"
    b = synthetic_evidence(scene, observed_at_ms=250, lower_nj=300_000, upper_nj=350_000)
    assert check(scene, b, t=500, job=later.job_id).recommendation == "RECOMMEND_ALLOW"
    assert check(scene, b, t=501, job=later.job_id).reason == "STALE_OBSERVATION"
    cut = generate_scenario("steady_wearable", horizon_ms=100)
    failed = check(cut, (), t=99)
    assert failed.reason == "TRUNCATED_DEADLINE_WINDOW"
    assert failed.recommendation == "INSUFFICIENT_EVIDENCE"


@pytest.mark.parametrize("job,t", [(True,100),(-1,100),(999,100),(0,True),(0,-1),(0,2001)])
def test_invalid_context_rejected(scene, good, job,t):
    with pytest.raises(ValueError):
        check(scene, good, t=t, job=job)


def test_mutated_scenario_fails(scene, good):
    with pytest.raises(ValueError):
        check(replace(scene, authority="ALLOW"), good)


def test_independent_bounded_policy_oracle(scene):
    # Cross product over valid shape, shared dependency, health, fresh/future/
    # stale, alignment, energy intervals and temporal position. The oracle
    # defines eligibility independently as a conjunction; no core calls.
    later = next(j for j in scene.arrivals if j.release_ms == 500)
    total = 0
    positive = 0
    for shared, healthy, freshness, aligned, energy, t in product(
        [False, True], [False, True], ["fresh","stale","future"], [False, True],
        ["enough","below","straddle","conflict","wide"], [499,500,696,697]):
        observed = t if freshness=="fresh" else (t-251 if freshness=="stale" else t+1)
        lo, hi = {"enough":(300000,350000), "below":(100000,150000),
                  "straddle":(200000,230000), "conflict":(300000,350000),
                  "wide":(300000,400001)}[energy]
        e1, e2 = synthetic_evidence(scene, observed_at_ms=observed, lower_nj=lo, upper_nj=hi)
        if not aligned:
            e2 = replace(e2, observed_at_ms=observed-1)
        if shared:
            e2 = replace(e2, dependency_roots=e1.dependency_roots)
        if not healthy:
            e2 = replace(e2, healthy=False)
        if energy=="conflict":
            e2 = replace(e2, available_lower_nj=360000, available_upper_nj=370000)
        result = check(scene, (e1,e2), t=t, job=later.job_id)
        eligible = (500 <= t <= 696 and not shared and healthy and freshness=="fresh"
                    and aligned and energy=="enough")
        assert (result.recommendation=="RECOMMEND_ALLOW") == eligible
        assert result.authority == "NONE" and result.core_admission_required
        total += 1
        positive += eligible
    assert total == 480
    assert positive == 2


def test_demo_named_cases_and_cli():
    result = demo()
    cases = {x["case"]: x["record"]["recommendation"] for x in result["cases"]}
    assert len(cases) == 13
    assert cases["fresh_disjoint"] == "RECOMMEND_ALLOW"
    assert cases["stale_sample"] == "INSUFFICIENT_EVIDENCE"
    assert cases["missed_latest_start"] == "RECOMMEND_DENY"
    cmd = [sys.executable, "-m", "kinetic_mesh.plugins.aerospace_governance", "--demo"]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, check=True)
    assert json.loads(proc.stdout) == json.loads(json.dumps(result))
    assert b"AdmissionCertificate" not in proc.stdout


def test_original_entry_point_never_loads_advisory():
    code = ("import kinetic_mesh; import kinetic_mesh.cli; import sys;"
            "assert 'kinetic_mesh.plugins.aerospace_governance' not in sys.modules")
    subprocess.run([sys.executable,"-c",code],cwd=ROOT,check=True)
