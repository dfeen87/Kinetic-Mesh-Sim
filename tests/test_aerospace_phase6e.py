"""Prepared fixture correspondence; timing is diagnostic, not a test gate."""
from dataclasses import replace
import json
from pathlib import Path

import pytest

from kinetic_mesh.plugins.aerospace_governance import (
    assess, prepare_advisory, synthetic_evidence,
)
from kinetic_mesh.plugins.aerospace_scenarios import PROFILES, generate_scenario
from kinetic_mesh.plugins.aerospace_fault_lab import run_campaign

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("profile",PROFILES)
@pytest.mark.parametrize("seed",[0,42])
def test_reference_prepared_record_correspondence(profile,seed):
    scene=generate_scenario(profile,seed=seed,horizon_ms=2000)
    prepared=prepare_advisory(scene)
    fresh=synthetic_evidence(scene,observed_at_ms=100,lower_nj=300000,upper_nj=350000)
    assert prepared.synthetic_evidence(observed_at_ms=100,lower_nj=300000,
                                       upper_nj=350000)==fresh
    cases=(
        fresh, fresh[:1], (fresh[0],fresh[0]),
        (fresh[0],replace(fresh[1],healthy=False)),
        (fresh[0],replace(fresh[1],dependency_roots=fresh[0].dependency_roots)),
        (fresh[0],replace(fresh[1],observed_at_ms=101)),
        (fresh[0],replace(fresh[1],available_lower_nj=370001,available_upper_nj=380000)),
        tuple(replace(x,available_lower_nj=100000,available_upper_nj=200000) for x in fresh),
    )
    for t in [100,196,197]:
        for e in cases:
            direct=assess(scene,job_id=0,evaluation_ms=t,evidence=e)
            faster=prepared.assess(job_id=0,evaluation_ms=t,evidence=e)
            assert direct.canonical_json()==faster.canonical_json()
            assert direct.report()==faster.report()
            assert faster.authority=="NONE" and faster.core_admission_required


def test_no_decision_cache_across_mutations():
    scene=generate_scenario("steady_wearable",horizon_ms=2000)
    session=prepare_advisory(scene)
    e=session.synthetic_evidence(observed_at_ms=100,lower_nj=300000,upper_nj=350000)
    a=session.assess(job_id=0,evaluation_ms=100,evidence=e)
    b=session.assess(job_id=0,evaluation_ms=100,evidence=e[:1])
    c=session.assess(job_id=0,evaluation_ms=100,evidence=e)
    assert a.recommendation=="RECOMMEND_ALLOW"
    assert b.recommendation=="INSUFFICIENT_EVIDENCE"
    assert a.canonical_json()==c.canonical_json()
    assert a.report()["record_sha256"]!=b.report()["record_sha256"]


def test_prepared_binding_and_owned_context():
    scene=generate_scenario("steady_wearable",seed=42,horizon_ms=2000)
    other=generate_scenario("steady_wearable",seed=43,horizon_ms=2000)
    session=prepare_advisory(scene)
    e=session.synthetic_evidence(observed_at_ms=100,lower_nj=300000,upper_nj=350000)
    cross=prepare_advisory(other).assess(job_id=0,evaluation_ms=100,evidence=e)
    assert cross.reason=="MALFORMED_OR_UNBOUND_EVIDENCE"
    with pytest.raises(ValueError):
        prepare_advisory(replace(scene,authority="ALLOW"))
    before=session.assess(job_id=0,evaluation_ms=100,evidence=e)
    # Intentionally bypass caller's frozen dataclass using Python introspection.
    # The prepared closure holds a freshly generated snapshot, not this object.
    object.__setattr__(scene,"authority","ALLOW")
    after=session.assess(job_id=0,evaluation_ms=100,evidence=e)
    assert before.canonical_json()==after.canonical_json()
    with pytest.raises(ValueError):
        assess(scene,job_id=0,evaluation_ms=100,evidence=e)


@pytest.mark.parametrize("job,t",[(True,100),(-1,100),(999,100),(0,True),(0,-1),(0,2001)])
def test_prepared_validates_each_context(job,t):
    s=prepare_advisory(generate_scenario("steady_wearable",horizon_ms=2000))
    with pytest.raises(ValueError):
        s.assess(job_id=job,evaluation_ms=t,evidence=())


def test_full_campaign_reference_and_archived_correspondence():
    reference=run_campaign(use_prepared=False)
    prepared=run_campaign(use_prepared=True)
    assert reference==prepared
    archived=json.loads((ROOT/"research/phase6d/fault_lab_summary.json").read_text())
    assert {k:v for k,v in prepared.items() if k!="rows"}==archived
    assert len(prepared["rows"])==3072
    assert prepared["state_or_semantic_changes"]==0
    assert prepared["oracle_mismatches"]==0


def test_mode_rejects_nonboolean():
    with pytest.raises(ValueError):
        run_campaign(use_prepared=1)
