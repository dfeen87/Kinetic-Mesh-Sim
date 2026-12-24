"""Phase 6C: non-authoritative evidence screening for offline wearable fixtures.

Every positive result means eligible for *consideration*, never permission to
run a task. The plugin cannot dispatch, reserve energy, change core state, or
issue an AdmissionCertificate. All quantities are synthetic advisory inputs.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import re
from typing import Callable, Sequence

from kinetic_mesh.plugins.aerospace_assurance import PLUGIN_ID, SCOPE
from kinetic_mesh.plugins.aerospace_scenarios import Scenario, generate_scenario

SCHEMA = "kinetic-mesh.aerospace-advisory.1"
POLICY_VERSION = "6C.1"
MAX_AGE_MS = 250
MAX_ENVELOPE_WIDTH_NJ = 100_000
MAX_ENERGY_NJ = 10**12
SOURCES = ("buffer_estimate", "ledger_estimate")
_IDENTIFIER = re.compile(r"[a-z][a-z0-9_-]{0,63}\Z")


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def policy() -> dict:
    return {
        "policy_version": POLICY_VERSION,
        "max_age_ms": MAX_AGE_MS,
        "max_envelope_width_nj": MAX_ENVELOPE_WIDTH_NJ,
        "required_sources": list(SOURCES),
        "declared_dependency_rule": "DISJOINT_DECLARED_ROOTS_NOT_PHYSICAL_PROOF",
        "energy_screen": "ACTIVE_PLUS_STARTUP_PLUS_EXECUTION_OVERHEAD_ONLY",
        "future_harvest_credit_nj": 0,
        "authority": "NONE",
        "core_admission_required": True,
    }


@dataclass(frozen=True, slots=True)
class EnergyEvidence:
    scenario_sha256: str
    source_id: str
    dependency_roots: tuple[str, ...]
    observed_at_ms: int
    available_lower_nj: int
    available_upper_nj: int
    healthy: bool


@dataclass(frozen=True, slots=True)
class AdvisoryRecord:
    schema: str
    plugin_id: str
    scope: str
    policy_version: str
    policy_sha256: str
    scenario_sha256: str
    job_id: int
    task_id: str
    evaluation_ms: int
    release_ms: int
    latest_start_ms: int
    deadline_ms: int
    minimum_screen_energy_nj: int
    observed_lower_nj: int | None
    observed_upper_nj: int | None
    evidence: tuple[EnergyEvidence, ...]
    evidence_count: int | None
    recommendation: str
    reason: str
    authority: str = "NONE"
    core_admission_required: bool = True
    future_harvest_credit_nj: int = 0
    classification: str = "SYNTHETIC_ADVISORY_ONLY"

    def canonical_json(self) -> bytes:
        return _canonical(asdict(self))

    def report(self) -> dict:
        result = asdict(self)
        result["record_sha256"] = hashlib.sha256(self.canonical_json()).hexdigest()
        return result


def _strict_int(value: object, lower: int, upper: int) -> bool:
    return type(value) is int and lower <= value <= upper


def _validated_scenario(scenario: Scenario) -> Scenario:
    if type(scenario) is not Scenario:
        raise ValueError("Expected a generated synthetic scenario")
    try:
        expected = generate_scenario(
            scenario.profile.scenario_id, seed=scenario.seed, horizon_ms=scenario.horizon_ms)
        if expected.canonical_json() != scenario.canonical_json():
            raise ValueError("Modified synthetic scenario")
        return expected
    except (AttributeError, TypeError, OverflowError) as exc:
        raise ValueError("Malformed synthetic scenario") from exc


def _validate_observations(
    evidence: Sequence[EnergyEvidence], scenario_hash: str, horizon_ms: int
) -> tuple[tuple[EnergyEvidence, ...], str | None, int | None]:
    # Require a bounded concrete immutable/copyable container, no arbitrary
    # iterators that might execute code or yield unbounded records.
    if type(evidence) not in (tuple, list):
        return (), "MALFORMED_EVIDENCE_CONTAINER", None
    if len(evidence) != len(SOURCES):
        return (), "MISSING_OR_EXTRA_EVIDENCE", len(evidence)
    valid = []
    for e in evidence:
        if type(e) is not EnergyEvidence:
            return (), "MALFORMED_EVIDENCE", len(evidence)
        if (type(e.scenario_sha256) is not str or e.scenario_sha256 != scenario_hash
                or type(e.source_id) is not str or e.source_id not in SOURCES
                or type(e.dependency_roots) is not tuple
                or not 1 <= len(e.dependency_roots) <= 8
                or any(type(root) is not str or not _IDENTIFIER.fullmatch(root)
                       for root in e.dependency_roots)
                or len(set(e.dependency_roots)) != len(e.dependency_roots)
                or type(e.healthy) is not bool
                or not _strict_int(e.observed_at_ms, 0, horizon_ms)
                or not _strict_int(e.available_lower_nj, 0, MAX_ENERGY_NJ)
                or not _strict_int(e.available_upper_nj, 0, MAX_ENERGY_NJ)
                or e.available_lower_nj > e.available_upper_nj):
            return (), "MALFORMED_OR_UNBOUND_EVIDENCE", len(evidence)
        # Root order has no semantics; canonicalize it.
        valid.append(replace(e, dependency_roots=tuple(sorted(e.dependency_roots))))
    valid.sort(key=lambda e: e.source_id)
    if tuple(e.source_id for e in valid) != SOURCES:
        return tuple(valid), "DUPLICATE_OR_MISSING_SOURCE", len(valid)
    return tuple(valid), None, len(valid)


def assess(
    scenario: Scenario, *, job_id: int, evaluation_ms: int,
    evidence: Sequence[EnergyEvidence],
) -> AdvisoryRecord:
    """Pure recommendation for a complete-deadline-window synthetic job.

    Sampled energy is not projected into the future; no harvest forecast is
    added. Observations may be inaccurate and declared roots may hide common
    dependencies. Always revalidate in the unchanged core before any simulated
    execution. No behavior in this function is a physical safety guarantee.
    """
    scene = _validated_scenario(scenario)
    return _assess_validated(
        scene, hashlib.sha256(scene.canonical_json()).hexdigest(),
        job_id=job_id, evaluation_ms=evaluation_ms, evidence=evidence,
    )


def _assess_validated(
    scene: Scenario, scenario_hash: str, *, job_id: int, evaluation_ms: int,
    evidence: Sequence[EnergyEvidence],
) -> AdvisoryRecord:
    """Private evaluator; only regenerated canonical contexts reach this path."""
    if not _strict_int(job_id, 0, len(scene.arrivals)-1):
        raise ValueError("Unknown job_id")
    if not _strict_int(evaluation_ms, 0, scene.horizon_ms):
        raise ValueError("Evaluation must lie within synthetic horizon")
    job = scene.arrivals[job_id]
    task = next(t for t in scene.tasks if t.task_id == job.task_id)
    latest = job.absolute_deadline_ms - task.active_ms
    minimum = task.active_energy_nj + task.startup_nj + task.overhead_nj
    observations, invalid, count = _validate_observations(
        evidence, scenario_hash, scene.horizon_ms)

    def result(decision: str, reason: str, low: int | None = None,
               high: int | None = None) -> AdvisoryRecord:
        return AdvisoryRecord(
            SCHEMA, PLUGIN_ID, SCOPE, POLICY_VERSION, _digest(policy()),
            scenario_hash, job_id, task.task_id, evaluation_ms, job.release_ms,
            latest, job.absolute_deadline_ms, minimum, low, high, observations,
            count, decision, reason,
        )

    # Time guards refer only to the modeled release/deadline, not wall clocks.
    if not job.complete_deadline_window:
        return result("INSUFFICIENT_EVIDENCE", "TRUNCATED_DEADLINE_WINDOW")
    if evaluation_ms < job.release_ms:
        return result("RECOMMEND_DEFER", "NOT_RELEASED")
    if evaluation_ms > latest:
        return result("RECOMMEND_DENY", "DEADLINE_IMPOSSIBLE")
    if invalid:
        return result("INSUFFICIENT_EVIDENCE", invalid)
    first, second = observations
    if any(not e.healthy for e in observations):
        return result("INSUFFICIENT_EVIDENCE", "UNHEALTHY_SOURCE")
    if any(e.observed_at_ms > evaluation_ms for e in observations):
        return result("INSUFFICIENT_EVIDENCE", "FUTURE_OBSERVATION")
    if any(evaluation_ms - e.observed_at_ms > MAX_AGE_MS for e in observations):
        return result("INSUFFICIENT_EVIDENCE", "STALE_OBSERVATION")
    if first.observed_at_ms != second.observed_at_ms:
        return result("INSUFFICIENT_EVIDENCE", "UNALIGNED_OBSERVATIONS")
    if set(first.dependency_roots) & set(second.dependency_roots):
        return result("INSUFFICIENT_EVIDENCE", "SHARED_DECLARED_DEPENDENCY")
    # Compare at the same observation epoch only. Contradictory reports cannot
    # be made plausible by taking their union without noting disagreement.
    if max(first.available_lower_nj, second.available_lower_nj) > min(
        first.available_upper_nj, second.available_upper_nj
    ):
        return result("INSUFFICIENT_EVIDENCE", "DISJOINT_ENERGY_INTERVALS")
    # Union envelope intentionally does NOT assert both observations are true.
    # A lower bound is no stronger than the weakest supplied lower bound.
    low = min(first.available_lower_nj, second.available_lower_nj)
    high = max(first.available_upper_nj, second.available_upper_nj)
    if high - low > MAX_ENVELOPE_WIDTH_NJ:
        return result("INSUFFICIENT_EVIDENCE", "EXCESSIVE_UNCERTAINTY", low, high)
    if low >= minimum:
        return result("RECOMMEND_ALLOW", "ELIGIBLE_FOR_CORE_CHECK", low, high)
    if evaluation_ms == latest:
        return result("RECOMMEND_DENY", "BOUND_NOT_MET_AT_LATEST_START", low, high)
    if high < minimum:
        return result("RECOMMEND_DEFER", "SCREEN_ENERGY_INSUFFICIENT", low, high)
    return result("RECOMMEND_DEFER", "SCREEN_ENERGY_UNCERTAIN", low, high)


def synthetic_evidence(scenario: Scenario, *, observed_at_ms: int,
                       lower_nj: int, upper_nj: int) -> tuple[EnergyEvidence, EnergyEvidence]:
    """Create explicitly synthetic declaration fixtures, not measure energy."""
    scene = _validated_scenario(scenario)
    return _synthetic_evidence_for_hash(
        hashlib.sha256(scene.canonical_json()).hexdigest(),
        observed_at_ms=observed_at_ms, lower_nj=lower_nj, upper_nj=upper_nj,
    )


def _synthetic_evidence_for_hash(
    sha: str, *, observed_at_ms: int, lower_nj: int, upper_nj: int,
) -> tuple[EnergyEvidence, EnergyEvidence]:
    return (
        EnergyEvidence(sha, SOURCES[0], ("declared_buffer_root",), observed_at_ms,
                       lower_nj, upper_nj, True),
        EnergyEvidence(sha, SOURCES[1], ("declared_ledger_root",), observed_at_ms,
                       lower_nj, upper_nj, True),
    )


@dataclass(frozen=True, slots=True)
class PreparedAdvisory:
    """Bound pure callbacks; not an authority token or a result cache."""
    assess: Callable[..., AdvisoryRecord]
    synthetic_evidence: Callable[..., tuple[EnergyEvidence, EnergyEvidence]]


def prepare_advisory(scenario: Scenario) -> PreparedAdvisory:
    """Validate and regenerate once for multiple assessments of one fixture.

    The closure owns a newly generated frozen canonical scenario, not the
    caller's object. Only static scenario data/digest are retained. Every call
    still validates job identity, time, observation binding, freshness, health,
    dependency roots and uncertainty, and recomputes the recommendation.
    No certificate, eligibility decision, or mutable runtime state is cached.
    This is an optimization for trusted in-process research code, not a
    security boundary against Python introspection or monkeypatching.
    """
    scene = _validated_scenario(scenario)
    sha = hashlib.sha256(scene.canonical_json()).hexdigest()

    def evaluate(*, job_id: int, evaluation_ms: int,
                 evidence: Sequence[EnergyEvidence]) -> AdvisoryRecord:
        return _assess_validated(scene, sha, job_id=job_id,
                                 evaluation_ms=evaluation_ms, evidence=evidence)

    def fixture(*, observed_at_ms: int, lower_nj: int,
                upper_nj: int) -> tuple[EnergyEvidence, EnergyEvidence]:
        return _synthetic_evidence_for_hash(sha, observed_at_ms=observed_at_ms,
                                           lower_nj=lower_nj, upper_nj=upper_nj)

    return PreparedAdvisory(evaluate, fixture)


def demo() -> dict:
    """Deterministic, named synthetic policy witnesses; no policy performance claim."""
    scene = generate_scenario("steady_wearable", seed=42, horizon_ms=20_000)
    e = synthetic_evidence(scene, observed_at_ms=100, lower_nj=300_000, upper_nj=350_000)
    low = synthetic_evidence(scene, observed_at_ms=100, lower_nj=100_000, upper_nj=120_000)
    uncertain = synthetic_evidence(scene, observed_at_ms=100, lower_nj=200_000, upper_nj=230_000)
    stale = synthetic_evidence(scene, observed_at_ms=0, lower_nj=300_000, upper_nj=350_000)
    latest = synthetic_evidence(scene, observed_at_ms=196, lower_nj=100_000, upper_nj=120_000)
    next_job = next(j for j in scene.arrivals if j.release_ms == 500)
    cases = (
        ("fresh_disjoint", 0, 100, e),
        ("insufficient_charge", 0, 100, low),
        ("uncertain_charge", 0, 100, uncertain),
        ("shared_dependency", 0, 100, (e[0], replace(e[1], dependency_roots=e[0].dependency_roots))),
        ("sensor_unhealthy", 0, 100, (e[0], replace(e[1], healthy=False))),
        ("missing_source", 0, 100, e[:1]),
        ("future_sample", 0, 100, tuple(replace(x, observed_at_ms=101) for x in e)),
        ("stale_sample", next_job.job_id, 550, stale),
        ("contradictory_intervals", 0, 100, (e[0], replace(e[1], available_lower_nj=400_000,
                                                        available_upper_nj=450_000))),
        ("too_uncertain", 0, 100, (e[0], replace(e[1], available_lower_nj=250_000,
                                               available_upper_nj=400_001))),
        ("not_released", next_job.job_id, 100, e),
        ("latest_start_no_charge", 0, 196, latest),
        ("missed_latest_start", 0, 197, e),
    )
    return {
        "schema": SCHEMA, "policy": policy(),
        "scope": SCOPE, "authority": "NONE",
        "cases": [{"case": tag, "record": assess(scene, job_id=jid, evaluation_ms=t,
                                                  evidence=obs).report()}
                  for tag, jid, t, obs in cases],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", required=True)
    parser.parse_args(argv)
    print(json.dumps(demo(), sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
