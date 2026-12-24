"""Phase 6D: matched independent synthetic snapshot comparisons.

No task is dispatched. The core certifier is queried on an isolated modeled
snapshot, then its decision is compared to advisory and hypothetical conjunctions.
This is not a trajectory, workload completion, or aerospace qualification.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import hashlib
from itertools import product
import json
from typing import Sequence

from kinetic_mesh.certified_runtime import (
    CertificationBounds, RuntimeKernelState, certify_admission,
)
from kinetic_mesh.models import DEFAULT_WEARABLE_BUFFER
from kinetic_mesh.scheduler import _CircuitExecutor, _JobArrival
from kinetic_mesh.plugins.aerospace_assurance import SCOPE
from kinetic_mesh.plugins.aerospace_governance import (
    assess, synthetic_evidence, prepare_advisory,
)
from kinetic_mesh.plugins.aerospace_scenarios import PROFILES, core_inputs, generate_scenario

SCHEMA = "kinetic-mesh.aerospace-fault-lab.1"
FAULTS = ("STALE_SAMPLE", "SHARED_DECLARED_ROOT", "UNHEALTHY_SECOND",
          "CONTRADICTORY_SECOND", "MISSING_SECOND")
CHARGE_REGIMES = ("PRECHARGED_SNAPSHOT", "ZERO_INITIAL_SNAPSHOT")
BOUND_REGIMES = ("COMPLETE_MODEL_BOUNDS", "MISSING_LEAKAGE_BOUND")
REPORT_MARGIN_NJ = 5_000
HIDDEN_COMMON_BIAS_NJ = 20_000_000
CONFLICT_OFFSET_NJ = 1_000_000
CAPACITY_NJ = round(DEFAULT_WEARABLE_BUFFER.max_energy_j * 1e9)


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def _hash(value: object) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _core_snapshot(spec, job, timestamp_ms, energy_nj, bound_regime):
    """Fresh independent snapshot: not derived from prior job execution."""
    buf = DEFAULT_WEARABLE_BUFFER
    bounds = CertificationBounds.from_buffer(buf)
    if bound_regime == "MISSING_LEAKAGE_BOUND":
        bounds = replace(bounds, leakage_upper_mw=None)
    ex = _CircuitExecutor(
        buf=buf, initial_buffer_soc=energy_nj/CAPACITY_NJ,
        harvest_slices=(), precharged_already_awake=False,
        base_v_min_v=spec.min_operating_voltage_v,
        base_v_start_v=spec.startup_voltage_v,
        base_startup_cost_j=spec.startup_cost_j,
        idle_power_w=spec.idle_power_w, record_trace=False,
    )
    return RuntimeKernelState(executor=ex, bounds=bounds, time_s=timestamp_ms/1000), _JobArrival(
        job.job_id, spec, job.release_ms/1000, job.absolute_deadline_ms/1000
    )


def _state_digest(kernel):
    # Capture all mutable state and executor ledger values (not private key).
    return _hash({
        "executor": {**vars(kernel.executor), "buf": asdict(kernel.executor.buf)},
        "bounds": asdict(kernel.bounds),
        "snapshot": kernel.snapshot_dict(),
        "checkpoints": {k: asdict(v) for k,v in kernel.checkpoints.items()},
        "consumed_certificates": sorted(kernel.consumed_certificates),
        "reserved_certificate_id": kernel.reserved_certificate_id,
        "journal_phase": kernel.journal_phase,
        "in_flight_job_id": kernel.in_flight_job_id,
        "in_flight_expected_energy_loss_j": kernel.in_flight_expected_energy_loss_j,
        "scheduler_overhead_j": kernel.scheduler_overhead_j,
        "useful_by_category_j": kernel.useful_by_category_j,
        "degraded_recoveries_left": kernel.degraded_recoveries_left,
        "journal_path": str(kernel.journal_path) if kernel.journal_path else None,
    })


def _core_semantics(cert):
    # Certificate nonce and authority digest intentionally vary; never export
    # certificates, tokens, keys, or use them to authorize anything here.
    return {"decision": cert.decision,
            "reason_codes": list(cert.reason_codes),
            "binding_constraints": list(cert.binding_constraints),
            "reserved_energy_j": cert.reserved_energy_j,
            "evidence_complete": cert.evidence_complete}


def _prefix_energy(scene, t_ms: int) -> int:
    return sum(max(0, min(t_ms, i.end_ms) - i.start_ms) * i.power_uw
               for i in scene.intervals if i.start_ms < t_ms)


def _fault_evidence(evidence_factory, *, t_ms, energy_nj, fault_names, hidden_bias):
    # A hidden common-mode bias is an explicit synthetic counterexample:
    # both sources are wrong yet claim different roots; the oracle alone
    # knows the bias. No empirical fault probability is implied.
    center = energy_nj + (HIDDEN_COMMON_BIAS_NJ if hidden_bias else 0)
    lo, hi = max(0, center - REPORT_MARGIN_NJ), center + REPORT_MARGIN_NJ
    sample = t_ms - 251 if "STALE_SAMPLE" in fault_names else t_ms
    first, second = evidence_factory(observed_at_ms=sample,
                                     lower_nj=lo, upper_nj=hi)
    if "SHARED_DECLARED_ROOT" in fault_names:
        second = replace(second, dependency_roots=first.dependency_roots)
    if "UNHEALTHY_SECOND" in fault_names:
        second = replace(second, healthy=False)
    if "CONTRADICTORY_SECOND" in fault_names:
        second = replace(second, available_lower_nj=lo+CONFLICT_OFFSET_NJ,
                         available_upper_nj=hi+CONFLICT_OFFSET_NJ)
    if "MISSING_SECOND" in fault_names:
        return (first,)
    return first, second


def run_campaign(*, seed: int = 42, profiles: Sequence[str] = tuple(PROFILES),
                 fault_masks: Sequence[int] = tuple(range(2**len(FAULTS))),
                 use_prepared: bool = True) -> dict:
    if type(use_prepared) is not bool:
        raise ValueError("use_prepared must be boolean")
    if (type(profiles) not in (tuple,list) or not profiles
            or any(type(p) is not str or p not in PROFILES for p in profiles)
            or len(set(profiles)) != len(profiles)):
        raise ValueError("Select distinct known synthetic profiles")
    if (type(fault_masks) not in (tuple,list) or not fault_masks
            or any(type(m) is not int or not 0 <= m < 2**len(FAULTS) for m in fault_masks)
            or len(set(fault_masks)) != len(fault_masks)):
        raise ValueError("Select distinct bounded fault masks")
    rows = []
    by_mask = defaultdict(Counter)
    for profile in profiles:
        scene = generate_scenario(profile, seed=seed, horizon_ms=20_000)
        _, specs = core_inputs(scene)
        if use_prepared:
            prepared = prepare_advisory(scene)
            evidence_factory = prepared.synthetic_evidence
            advisory_evaluator = prepared.assess
        else:
            # Reference path regenerates and validates on each invocation.
            evidence_factory = lambda **kwargs: synthetic_evidence(scene, **kwargs)
            advisory_evaluator = lambda **kwargs: assess(scene, **kwargs)
        # One representative complete-window arrival per task type after 500ms.
        jobs = [next(j for j in scene.arrivals
                     if j.task_id == spec.task_id and j.release_ms >= 500
                     and j.complete_deadline_window) for spec in specs]
        for spec, job, charge_regime, bound_regime, hidden_bias, mask in (
            (spec, job, c, b, h, m)
            for spec, job in zip(specs, jobs)
            for c,b,h,m in product(CHARGE_REGIMES, BOUND_REGIMES, (False, True), fault_masks)
        ):
            t_ms = job.release_ms
            prefix = _prefix_energy(scene,t_ms)
            initial_nj = CAPACITY_NJ//2 if charge_regime == "PRECHARGED_SNAPSHOT" else 0
            energy_nj = min(CAPACITY_NJ, initial_nj+prefix)
            fault_names = tuple(f for index,f in enumerate(FAULTS) if mask & (1<<index))
            evidence = _fault_evidence(evidence_factory,t_ms=t_ms,energy_nj=energy_nj,
                                       fault_names=fault_names,hidden_bias=hidden_bias)

            # Core-only reference, fresh isolated state; capture semantic
            # decision only, not the randomized authorization certificate.
            kernel, core_job = _core_snapshot(spec,job,t_ms,energy_nj,bound_regime)
            before_digest = _state_digest(kernel)
            core_before = _core_semantics(certify_admission(kernel,core_job))
            if _state_digest(kernel) != before_digest:
                raise AssertionError("Core certification changed snapshot state")
            advisory = advisory_evaluator(job_id=job.job_id, evaluation_ms=t_ms, evidence=evidence)
            core_after = _core_semantics(certify_admission(kernel,core_job))
            if _state_digest(kernel) != before_digest or core_after != core_before:
                raise AssertionError("Semantic core decision/state changed in shadow comparison")

            # Independent analytic eligibility oracle for *these* generated
            # fixtures: no injected declared evidence faults, and the first
            # reported lower energy includes active + overhead + startup.
            task = next(x for x in scene.tasks if x.task_id == job.task_id)
            minimum = task.active_energy_nj + task.startup_nj + task.overhead_nj
            report_center = energy_nj + (HIDDEN_COMMON_BIAS_NJ if hidden_bias else 0)
            expected_advisory = mask == 0 and max(0,report_center-REPORT_MARGIN_NJ) >= minimum
            eligible = advisory.recommendation == "RECOMMEND_ALLOW"
            naive = evidence[0].available_lower_nj >= minimum
            core_allow = core_before["decision"] == "ALLOW"
            if expected_advisory != eligible:
                raise AssertionError("Independent finite eligibility oracle mismatch")
            if advisory.authority != "NONE" or not advisory.core_admission_required:
                raise AssertionError("Advisory authority boundary violated")
            row = {
                "scenario": profile, "job_id": job.job_id, "task_id": job.task_id,
                "evaluation_ms": t_ms, "charge_regime": charge_regime,
                "core_bound_regime": bound_regime, "hidden_common_bias": hidden_bias,
                "fault_mask": mask, "faults": list(fault_names),
                "causal_prefix_harvest_nj": prefix, "snapshot_energy_nj": energy_nj,
                "requested_active_energy_nj": task.active_energy_nj,
                "minimum_advisory_screen_nj": minimum,
                "first_observed_lower_nj": evidence[0].available_lower_nj,
                "core_decision": core_before["decision"],
                "core_reason_codes": core_before["reason_codes"],
                "core_semantic_and_state_unchanged": True,
                "naive_single_source_eligible": naive,
                "advisory_recommendation": advisory.recommendation,
                "advisory_reason": advisory.reason,
                "advisory_eligible": eligible,
                "oracle_eligible": expected_advisory,
                "hypothetical_core_and_naive": core_allow and naive,
                "hypothetical_core_and_advisory": core_allow and eligible,
                "advisory_positive_core_veto": eligible and not core_allow,
                "record_sha256": advisory.report()["record_sha256"],
            }
            rows.append(row)
            g=by_mask[mask]
            g["evaluated"] += 1
            for metric, yes in (
                ("core_allow",core_allow), ("naive_eligible",naive),
                ("advisory_eligible",eligible), ("core_and_naive",core_allow and naive),
                ("core_and_advisory",core_allow and eligible),
                ("advisory_positive_core_veto",eligible and not core_allow),
                ("naive_positive_core_veto",naive and not core_allow),
                ("core_eligible_advisory_withheld",core_allow and not eligible),
            ):
                g[metric] += int(yes)
    totals=Counter()
    for g in by_mask.values():
        totals.update(g)
    # Aggregate only from observed rows; strata are not probabilities.
    by_cardinality=defaultdict(Counter)
    for r in rows:
        g=by_cardinality[len(r["faults"])]
        g["evaluated"]+=1
        g["core_allow"]+=int(r["core_decision"]=="ALLOW")
        g["naive_eligible"]+=int(r["naive_single_source_eligible"])
        g["advisory_eligible"]+=int(r["advisory_eligible"])
        g["core_and_advisory"]+=int(r["hypothetical_core_and_advisory"])
    witnesses = {
        "clean_joint_positive": next((r for r in rows if not r["hidden_common_bias"] and r["hypothetical_core_and_advisory"]),None),
        "compound_advisory_withhold_core_positive": next((r for r in rows if len(r["faults"])>=2 and r["core_decision"]=="ALLOW" and not r["advisory_eligible"]),None),
        "hidden_bias_core_veto_zero_harvest": next((r for r in rows if r["scenario"]=="rest_zero_harvest" and r["snapshot_energy_nj"]==0 and r["hidden_common_bias"] and r["advisory_positive_core_veto"]),None),
        "missing_core_bound_veto": next((r for r in rows if r["core_decision"]=="INSUFFICIENT_EVIDENCE" and r["advisory_eligible"]),None),
    }
    disposition = Counter(row["advisory_recommendation"] for row in rows)
    core_decisions = Counter(row["core_decision"] for row in rows)
    return {
        "schema":SCHEMA,"scope":SCOPE,"authority":"NONE","seed":seed,
        "comparison":"INDEPENDENT_RESET_SNAPSHOTS_NO_DISPATCH_NO_TRAJECTORY",
        "profiles":list(profiles),"fault_catalog":list(FAULTS),
        "fault_masks":list(fault_masks),"totals":dict(totals),
        "advisory_dispositions":dict(disposition),"core_decisions":dict(core_decisions),
        "oracle_mismatches":sum(r["advisory_eligible"]!=r["oracle_eligible"] for r in rows),
        "state_or_semantic_changes":sum(not r["core_semantic_and_state_unchanged"] for r in rows),
        "hidden_bias_positive_core_veto":sum(r["hidden_common_bias"] and
                                            r["advisory_positive_core_veto"] for r in rows),
        "mask_summary":[{"mask":m,**g} for m,g in sorted(by_mask.items())],
        "fault_cardinality_summary":[{"injected_fault_count":n,**g} for n,g in sorted(by_cardinality.items())],
        "witnesses":witnesses,
        "rows_sha256":_hash(rows),"rows":rows,
        "limitations": [
            "Advisory and naive screens are not core authorization or measured safety.",
            "Core-only decision is not independent physical truth or job execution.",
            "Hypothetical conjunction is post-hoc, never consumed by runtime.",
            "Declared roots can omit hidden common causes; explicitly biased fixture demonstrates this.",
            "Each snapshot resets; causal prefix enters without prior consumption; no actual completion, work or energy expenditure inferred.",
        ],
    }


def main(argv: Sequence[str] | None=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--summary",action="store_true",help="Omit detailed rows")
    parser.add_argument("--reference",action="store_true",help="Revalidate static scenario per row (unoptimized reference)")
    args=parser.parse_args(argv)
    try:
        report=run_campaign(seed=args.seed,use_prepared=not args.reference)
        if args.summary:
            report.pop("rows")
        print(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))
    except ValueError as exc:
        parser.exit(2,f"Campaign rejected: {exc}\n")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
