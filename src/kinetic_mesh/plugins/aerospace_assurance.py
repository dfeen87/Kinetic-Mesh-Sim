"""Phase 6A: offline, evidence-only civilian wearable research extension.

The core simulator and runtime neither import this module nor consume its
reports. This module does not issue admission certificates, change commands,
or interact with hardware. The name denotes a prospective research setting,
not aerospace qualification.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

PLUGIN_ID = "kinetic-mesh-aerospace-assurance"
CONTRACT_VERSION = "1.0.0"
BASELINE_VERSION = "0.5.0"
SCOPE = "offline_synthetic_civilian_noncritical_wearable_telemetry"
MAX_INPUT_BYTES = 2_000_000


class EvidenceError(ValueError):
    """Input is outside the supported evidence contract."""


def _reject_constant(value: str) -> None:
    raise EvidenceError(f"Non-finite JSON constant: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EvidenceError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise EvidenceError(f"Non-finite JSON number: {value}")
    return result


def _object(parent: dict[str, Any], name: str) -> dict[str, Any]:
    value = parent.get(name)
    if type(value) is not dict:
        raise EvidenceError(f"Expected object: {name}")
    return value


def _text(parent: dict[str, Any], name: str) -> str:
    value = parent.get(name)
    if type(value) is not str or not value or len(value) > 128:
        raise EvidenceError(f"Expected nonempty bounded string: {name}")
    return value


def _count(parent: dict[str, Any], name: str) -> int:
    value = parent.get(name)
    if type(value) is not int or not 0 <= value <= 10**9:
        raise EvidenceError(f"Expected bounded nonnegative integer: {name}")
    return value


def _number(parent: dict[str, Any], name: str, *, lower: float,
            upper: float) -> float:
    value = parent.get(name)
    if type(value) not in (int, float) or not lower <= value <= upper:
        raise EvidenceError(f"Expected number in [{lower}, {upper}]: {name}")
    return float(value)


@dataclass(frozen=True, slots=True)
class BaselineObservation:
    """Immutable summary of a supplied synthetic release artifact.

    SHA-256 identifies the bytes supplied; it does not authenticate the
    producer, prove facts in the artifact, or authorize runtime execution.
    """
    artifact_sha256: str
    study_version: str
    seed: int
    observation_horizon_s: float
    initial_buffer_soc: float
    realizations_evaluated: int
    realizations_passed: int
    realizations_failed: int
    mass_g: float
    worst_sampled_average_mw: float
    sustainability_classification: str
    strict_harvest_status: str


@dataclass(frozen=True, slots=True)
class AssuranceRecord:
    """Versioned evidence envelope; intentionally no ALLOW/dispatch field."""
    plugin_id: str
    contract_version: str
    scope: str
    qualification_status: str
    authority: str
    evidence_classification: str
    baseline: BaselineObservation

    def canonical_json(self) -> bytes:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"),
                          ensure_ascii=True, allow_nan=False).encode("utf-8")

    def report(self) -> dict[str, Any]:
        result = asdict(self)
        result["record_sha256"] = hashlib.sha256(self.canonical_json()).hexdigest()
        return result


def contract() -> dict[str, Any]:
    """Static plugin manifest; no discovery/import of arbitrary code."""
    return {
        "plugin_id": PLUGIN_ID,
        "contract_version": CONTRACT_VERSION,
        "baseline_version": BASELINE_VERSION,
        "scope": SCOPE,
        "phase": "6A",
        "default_enabled": False,
        "authority": "NONE",
        "qualification_status": "PENDING_QUALIFICATION",
        "supported_artifact": "outputs/v5_walkthrough_report.json",
        "physical_hardware_integrated": False,
    }


def read_baseline(raw: bytes) -> BaselineObservation:
    """Parse a bounded, explicit synthetic V5 walkthrough evidence snapshot."""
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_INPUT_BYTES:
        raise EvidenceError("Expected bounded nonempty bytes")
    try:
        root = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                          parse_constant=_reject_constant, parse_float=_finite_float)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise EvidenceError(f"Invalid evidence JSON: {exc}") from exc
    if type(root) is not dict:
        raise EvidenceError("Expected top-level object")
    if root.get("v5_study_version") != BASELINE_VERSION:
        raise EvidenceError("Unsupported baseline version")
    if root.get("physical_hardware_integrated") is not False:
        raise EvidenceError("Only explicitly non-hardware artifacts are supported")
    lab = _object(root, "lab_integration")
    if lab.get("is_synthetic") is not True or lab.get("data_classification") not in (
        "synthetic_noisy", "synthetic"
    ):
        raise EvidenceError("Synthetic laboratory provenance is required")
    study = _object(root, "v4_1_uncertainty_study_summary")
    selected = _object(study, "recommended_uncertainty_aware")
    evaluated = _count(selected, "realizations_evaluated")
    passed = _count(selected, "realizations_passed")
    failed = _count(selected, "realizations_failed")
    if evaluated == 0 or passed + failed != evaluated:
        raise EvidenceError("Inconsistent or empty realization counts")
    classification = _text(selected, "sustainability_classification")
    strict = _text(study, "strict_harvest_sustainable_status")
    # Status is a reported historical label, never promoted into a plugin verdict.
    if classification not in ("SHORT_HORIZON_INITIAL_CHARGE_DRAINED",
                              "HARVEST_SUSTAINABLE", "INSUFFICIENT_FOR_CONTRACT"):
        raise EvidenceError("Unsupported sustainability classification")
    if strict not in ("NO_FEASIBLE_DESIGN", "FEASIBLE"):
        raise EvidenceError("Unsupported strict harvest status")
    sustainable = selected.get("harvest_sustainable")
    if type(sustainable) is not bool:
        raise EvidenceError("Missing boolean harvest_sustainable")
    if sustainable != (classification == "HARVEST_SUSTAINABLE"):
        raise EvidenceError("Contradictory sustainability labels")
    return BaselineObservation(
        artifact_sha256=hashlib.sha256(raw).hexdigest(),
        study_version=BASELINE_VERSION,
        seed=_count(root, "seed"),
        observation_horizon_s=_number(selected, "observation_horizon_s", lower=1e-9, upper=1e9),
        initial_buffer_soc=_number(selected, "initial_buffer_soc", lower=0.0, upper=1.0),
        realizations_evaluated=evaluated, realizations_passed=passed,
        realizations_failed=failed,
        mass_g=_number(selected, "total_mass_g", lower=0.0, upper=1e9),
        worst_sampled_average_mw=_number(selected, "worst_case_wearable_avg_mw",
                                         lower=0.0, upper=1e9),
        sustainability_classification=classification, strict_harvest_status=strict,
    )


def observe_baseline(raw: bytes) -> AssuranceRecord:
    """Return an inert report; no simulation state or authority is passed in."""
    return AssuranceRecord(
        plugin_id=PLUGIN_ID, contract_version=CONTRACT_VERSION,
        scope=SCOPE, qualification_status="PENDING_QUALIFICATION",
        authority="NONE", evidence_classification="SUPPLIED_SYNTHETIC_BASELINE",
        baseline=read_baseline(raw),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--describe", action="store_true")
    group.add_argument("--baseline-report", type=Path,
                       help="Read-only V5 synthetic walkthrough JSON")
    args = parser.parse_args(argv)
    try:
        if args.describe:
            payload = contract()
        else:
            with args.baseline_report.open("rb") as stream:
                payload = observe_baseline(stream.read(MAX_INPUT_BYTES + 1)).report()
        print(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False))
    except (OSError, EvidenceError) as exc:
        parser.exit(2, f"Evidence rejected: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
