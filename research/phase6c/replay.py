"""Named witnesses and independent finite eligibility grid (offline fixtures)."""
from collections import Counter
from dataclasses import replace
from itertools import product
import json

from kinetic_mesh.plugins.aerospace_governance import assess, demo, synthetic_evidence
from kinetic_mesh.plugins.aerospace_scenarios import generate_scenario


def run() -> dict:
    scene = generate_scenario("steady_wearable", seed=42, horizon_ms=2000)
    later = next(j for j in scene.arrivals if j.release_ms == 500)
    observed = Counter()
    mismatch = []
    allows = 0
    for shared, healthy, freshness, aligned, energy, t in product(
        [False, True], [False, True], ["fresh","stale","future"], [False,True],
        ["enough","below","straddle","conflict","wide"], [499,500,696,697]
    ):
        sample = t if freshness=="fresh" else (t-251 if freshness=="stale" else t+1)
        lo, hi = {"enough":(300000,350000), "below":(100000,150000),
                  "straddle":(200000,230000), "conflict":(300000,350000),
                  "wide":(300000,400001)}[energy]
        e1, e2 = synthetic_evidence(scene, observed_at_ms=sample, lower_nj=lo, upper_nj=hi)
        e2 = replace(e2, observed_at_ms=sample if aligned else sample-1,
                     dependency_roots=e1.dependency_roots if shared else e2.dependency_roots,
                     healthy=healthy)
        if energy=="conflict":
            e2 = replace(e2, available_lower_nj=360000, available_upper_nj=370000)
        r = assess(scene, job_id=later.job_id, evaluation_ms=t, evidence=(e1,e2))
        expected = (500 <= t <= 696 and not shared and healthy and freshness=="fresh"
                    and aligned and energy=="enough")
        actual = r.recommendation == "RECOMMEND_ALLOW"
        observed[r.recommendation] += 1
        if expected:
            allows += 1
        if expected != actual or r.authority != "NONE" or not r.core_admission_required:
            mismatch.append({"case":[shared,healthy,freshness,aligned,energy,t],
                             "expected_eligible":expected,"observed":r.report()})
    if mismatch:
        raise RuntimeError(f"Eligibility mismatches: {len(mismatch)}")
    payload = demo()
    return {
        "schema":"kinetic-mesh.phase6c.advisory-evidence.1",
        "scope":"FINITE_SYNTHETIC_INPUT_SCREEN_ONLY",
        "authority":"NONE",
        "policy":payload["policy"],
        "named_cases":payload["cases"],
        "finite_grid":{
            "dimensions":{"shared_root":2,"healthy":2,"freshness":3,
                          "aligned":2,"energy_regime":5,"time_position":4},
            "cases_evaluated":sum(observed.values()),
            "oracle_expected_allow":allows,
            "observed_recommendations":dict(observed),
            "eligibility_mismatches":len(mismatch),
            "note":"Independent conjunction oracle for eligibility within enumerated cases only; no core execution or physical clearance."
        }
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
