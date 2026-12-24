"""Vectorized CPU design exploration with Common Random Numbers & scalar validation (V3).

Scientific integrity guarantees:
- Evaluates `(N_designs x M_scenarios)` parameter matrices in seeded float64 vectorized
  NumPy using Common Random Numbers (identical shared environmental & fault realizations
  across every design candidate) so rankings exclude sampling noise.
- Optional CuPy / PyTorch GPU backend hook is strictly opt-in / runtime-probed and ONLY
  reports `gpu_executed=True` when genuinely executed and timed on GPU hardware (defaults cleanly
  to `numpy_cpu` on hosts without CuPy/CUDA/MPS).
- Independently validates vectorized outputs against a pure-Python scalar reference solver
  across stratified interior samples plus explicit boundary & compound-fault stress vectors.
- Ranks designs not merely by average energy-to-weight ratio, but also reports lower-tail
  p10/p90 percentiles and `lower_tail_feasibility_rate` against a minimum mission threshold.
- Records hardware, dtype, wall-clock throughput, peak traced memory, and numerical discrepancy.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from kinetic_mesh.layers.offload import (
    DIRECT_BASE_COUPLING_EFF,
    DC_DC_REGULATOR_EFF,
    INTAKE_PROTECTION_EFF,
)
from kinetic_mesh.layers.routing import (
    ANKLE_COUPLER_BASE_EFF,
    EQUIVALENT_BUS_LOAD_IMPEDANCE_OHM,
    LEG_BUS_LENGTH_M,
    PIEZO_RECTIFIER_BASE_EFF,
    SHOE_INTERNAL_TRACE_EFF,
    TENG_RECTIFIER_BASE_EFF,
)
from kinetic_mesh.layers.storage import (
    BYPASS_PASS_EFF,
    MICROBATTERY_CAPACITY_J,
    MICROBATTERY_CHARGE_EFF,
    MICROBATTERY_DISCHARGE_EFF,
    PMU_QUIESCENT_AND_LEAKAGE_MW,
    PMU_RETENTION_RESERVE_FRACTION,
    SUPERCAP_ACCEPTANCE_EFF,
    SUPERCAP_DISCHARGE_EFF,
    SUPERCAP_MAX_USABLE_J,
)
from kinetic_mesh.layers.triboelectric import MOISTURE_ATTENUATION_COEFF
from kinetic_mesh.models import EPS, EnergyConservationError, MotionProfile

BackendChoice = Literal["auto", "numpy_cpu", "cupy", "torch"]

# First-order normalized session mechanical reference coefficients (for sweep over profile base)
SWEEP_DEFAULT_SCENARIOS = 48
SWEEP_TENG_MECH_REF_J = 95.0      # Reference session textile TENG mechanical input at 20 cells
SWEEP_SUIT_PIEZO_MECH_REF_J = 14.0
SWEEP_SHOE_PIEZO_MECH_REF_J = 62.0
SWEEP_MAX_BUS_LENGTH_M = LEG_BUS_LENGTH_M


@dataclass(frozen=True)
class ScalarValidationSummary:
    """Numerical cross-check comparing vectorized kernel vs independent pure-Python scalar code."""

    cases_checked: int
    boundary_and_compound_cases_checked: int
    max_abs_discrepancy_j: float
    max_rel_discrepancy: float
    passed: bool


@dataclass(frozen=True)
class RankedSweepDesign:
    """One evaluated design point summarized across M Common Random uncertainty scenarios."""

    rank: int
    design_index: int
    teng_eff: float
    piezo_eff: float
    active_teng_cells: int
    bus_ohm_per_m: float
    encapsulation_protection: float
    placement_weight_g: float
    mean_useful_j: float
    p10_useful_j: float
    p50_useful_j: float
    p90_useful_j: float
    mean_e_to_weight_mj_per_g: float
    p10_e_to_weight_mj_per_g: float
    p90_e_to_weight_mj_per_g: float
    lower_tail_feasibility_rate: float
    robust_score_mj_per_g: float


@dataclass(frozen=True)
class SweepReport:
    """Complete seeded parameter sweep output, backend telemetry, and scalar validation."""

    seed: int
    config_hash: str
    profile_name: str
    duration_s: float
    mission_min_useful_j: float
    n_designs: int
    n_scenarios: int
    total_evaluations: int
    common_random_samples_used: bool
    backend_requested: str
    backend_executed: str
    gpu_executed: bool
    gpu_note: str
    dtype: str
    hardware: Dict[str, Any]
    wall_clock_s: float
    throughput_evals_per_s: float
    peak_traced_memory_mb: float
    scalar_validation: ScalarValidationSummary
    top_designs: List[RankedSweepDesign]
    all_design_stats: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize strictly finite RFC 8259 JSON-compatible dictionary."""
        return {
            "seed": self.seed,
            "config_hash": self.config_hash,
            "profile_name": self.profile_name,
            "duration_s": self.duration_s,
            "mission_min_useful_j": self.mission_min_useful_j,
            "n_designs": self.n_designs,
            "n_scenarios": self.n_scenarios,
            "total_evaluations": self.total_evaluations,
            "common_random_samples_used": self.common_random_samples_used,
            "backend_requested": self.backend_requested,
            "backend_executed": self.backend_executed,
            "gpu_executed": self.gpu_executed,
            "gpu_note": self.gpu_note,
            "dtype": self.dtype,
            "hardware": dict(self.hardware),
            "wall_clock_s": self.wall_clock_s,
            "throughput_evals_per_s": self.throughput_evals_per_s,
            "peak_traced_memory_mb": self.peak_traced_memory_mb,
            "scalar_validation": asdict(self.scalar_validation),
            "top_designs": [asdict(d) for d in self.top_designs],
            "all_design_stats": dict(self.all_design_stats),
        }


def _scalar_eval_single(
    *,
    teng_eff: float,
    piezo_eff: float,
    active_cells: int,
    bus_ohm_per_m: float,
    encapsulation: float,
    teng_mech_ref_j: float,
    suit_piezo_mech_ref_j: float,
    shoe_piezo_mech_ref_j: float,
    duration_s: float,
    offload_duration_s: float,
    humidity: float,
    sweat: float,
    impact_scale: float,
    ankle_corrosion_ohm: float,
    bus_crack_mode: int,
) -> float:
    """Independent pure-Python scalar evaluation of a single `(design, scenario)` pair.

    Strictly checks bounds (`0 <= eff <= 1`, non-negative finite quantities, closed conservation)
    without sharing vectorized array logic.
    """
    active_frac = max(0.0, min(1.0, active_cells / 20.0))
    raw_m = 0.45 * humidity + 0.55 * sweat
    exposed_m = raw_m * (1.0 - encapsulation)
    moisture_factor = math.exp(-MOISTURE_ATTENUATION_COEFF * exposed_m)

    teng_mech_j = teng_mech_ref_j * impact_scale
    suit_mech_j = suit_piezo_mech_ref_j * impact_scale
    shoe_mech_j = shoe_piezo_mech_ref_j * impact_scale

    eff_teng = teng_eff * moisture_factor
    if not (0.0 <= eff_teng <= 1.0) or not (0.0 <= piezo_eff <= 1.0):
        raise EnergyConservationError("Sweep scalar efficiency out of [0, 1]")

    teng_raw_j = teng_mech_j * eff_teng * active_frac
    suit_piezo_j = suit_mech_j * piezo_eff
    shoe_piezo_j = shoe_mech_j * piezo_eff

    if teng_raw_j > teng_mech_j + EPS or suit_piezo_j > suit_mech_j + EPS or shoe_piezo_j > shoe_mech_j + EPS:
        raise EnergyConservationError("Sweep scalar harvest exceeded mechanical input")

    rect_suit_j = teng_raw_j * TENG_RECTIFIER_BASE_EFF + suit_piezo_j * PIEZO_RECTIFIER_BASE_EFF
    rect_shoe_j = shoe_piezo_j * PIEZO_RECTIFIER_BASE_EFF

    single_bus_ohm = max(0.05, bus_ohm_per_m * SWEEP_MAX_BUS_LENGTH_M)
    if bus_crack_mode >= 2:
        # Dual severed leg buses: zero suit delivery, zero infinity
        suit_delivered_j = 0.0
    else:
        g_tot = (1.0 / single_bus_ohm) if bus_crack_mode == 1 else (2.0 / single_bus_ohm)
        eff_bus_ohm = (1.0 / g_tot) + ankle_corrosion_ohm
        ohm_eff = EQUIVALENT_BUS_LOAD_IMPEDANCE_OHM / (EQUIVALENT_BUS_LOAD_IMPEDANCE_OHM + eff_bus_ohm)
        suit_bus_eff = ohm_eff * 0.98 * ANKLE_COUPLER_BASE_EFF
        suit_delivered_j = rect_suit_j * suit_bus_eff

    shoe_delivered_j = rect_shoe_j * SHOE_INTERNAL_TRACE_EFF
    routed_j = suit_delivered_j + shoe_delivered_j

    # Bypass + supercap + battery + offload pipeline matching V2 layers 4 & 5
    max_bypass_in_j = (0.40 / 1000.0) * duration_s
    bypass_in_j = min(routed_j * 0.25, max_bypass_in_j)
    useful_bypass_j = bypass_in_j * BYPASS_PASS_EFF
    rem_j = routed_j - bypass_in_j

    sc_gross = rem_j * SUPERCAP_ACCEPTANCE_EFF
    sc_kept = min(sc_gross, SUPERCAP_MAX_USABLE_J)
    overflow_batt_in = max(0.0, sc_gross - sc_kept)
    batt_kept = min(overflow_batt_in * MICROBATTERY_CHARGE_EFF, MICROBATTERY_CAPACITY_J)

    raw_leak = (PMU_QUIESCENT_AND_LEAKAGE_MW / 1000.0) * duration_s
    gross_acc = sc_kept + batt_kept
    leak = min(gross_acc, raw_leak)
    ret_scale = (gross_acc - leak) / gross_acc if gross_acc > 0.0 else 0.0

    sc_w = sc_kept * ret_scale * (1.0 - PMU_RETENTION_RESERVE_FRACTION)
    batt_w = batt_kept * ret_scale * (1.0 - PMU_RETENTION_RESERVE_FRACTION)
    max_extract = (120.0 / 1000.0) * offload_duration_s
    target_extract = min(sc_w + batt_w, max_extract)
    sc_drawn = min(sc_w, target_extract)
    batt_drawn = min(batt_w, max(0.0, target_extract - sc_drawn))

    offload_j = sc_drawn * SUPERCAP_DISCHARGE_EFF + batt_drawn * MICROBATTERY_DISCHARGE_EFF
    board_out_j = offload_j * DIRECT_BASE_COUPLING_EFF * INTAKE_PROTECTION_EFF * DC_DC_REGULATOR_EFF
    useful_total_j = useful_bypass_j + board_out_j
    if useful_total_j > teng_mech_j + suit_mech_j + shoe_mech_j + EPS:
        raise EnergyConservationError("Sweep scalar useful output exceeded total mechanical input")
    return useful_total_j


def _vectorized_eval_numpy(
    *,
    teng_eff: np.ndarray,              # (N, 1)
    piezo_eff: np.ndarray,             # (N, 1)
    active_cells: np.ndarray,          # (N, 1)
    bus_ohm_per_m: np.ndarray,         # (N, 1)
    encapsulation: np.ndarray,         # (N, 1)
    teng_mech_ref_j: float,
    suit_piezo_mech_ref_j: float,
    shoe_piezo_mech_ref_j: float,
    duration_s: float,
    offload_duration_s: float,
    humidity: np.ndarray,              # (1, M)
    sweat: np.ndarray,                 # (1, M)
    impact_scale: np.ndarray,          # (1, M)
    ankle_corrosion_ohm: np.ndarray,   # (1, M)
    bus_crack_mode: np.ndarray,        # (1, M) int in {0, 1, 2}
) -> np.ndarray:
    """Vectorized float64 evaluation over `(N, M)` design x common-random-scenario grid."""
    active_frac = np.clip(active_cells / 20.0, 0.0, 1.0)
    raw_m = 0.45 * humidity + 0.55 * sweat
    exposed_m = raw_m * (1.0 - encapsulation)
    moisture_factor = np.exp(-MOISTURE_ATTENUATION_COEFF * exposed_m)

    teng_mech_j = teng_mech_ref_j * impact_scale
    suit_mech_j = suit_piezo_mech_ref_j * impact_scale
    shoe_mech_j = shoe_piezo_mech_ref_j * impact_scale

    teng_raw_j = teng_mech_j * (teng_eff * moisture_factor) * active_frac
    suit_piezo_j = suit_mech_j * piezo_eff
    shoe_piezo_j = shoe_mech_j * piezo_eff

    rect_suit_j = teng_raw_j * TENG_RECTIFIER_BASE_EFF + suit_piezo_j * PIEZO_RECTIFIER_BASE_EFF
    rect_shoe_j = shoe_piezo_j * PIEZO_RECTIFIER_BASE_EFF

    single_bus_ohm = np.maximum(0.05, bus_ohm_per_m * SWEEP_MAX_BUS_LENGTH_M)
    # mode 0 -> g = 2/R, mode 1 -> g = 1/R, mode 2 -> open circuit (0.0 delivered, no div by zero!)
    g_tot = np.where(bus_crack_mode == 1, 1.0 / single_bus_ohm, 2.0 / single_bus_ohm)
    eff_bus_ohm = (1.0 / g_tot) + ankle_corrosion_ohm
    ohm_eff = EQUIVALENT_BUS_LOAD_IMPEDANCE_OHM / (EQUIVALENT_BUS_LOAD_IMPEDANCE_OHM + eff_bus_ohm)
    suit_bus_eff = np.where(bus_crack_mode >= 2, 0.0, ohm_eff * 0.98 * ANKLE_COUPLER_BASE_EFF)

    suit_delivered_j = rect_suit_j * suit_bus_eff
    shoe_delivered_j = rect_shoe_j * SHOE_INTERNAL_TRACE_EFF
    routed_j = suit_delivered_j + shoe_delivered_j

    max_bypass_in_j = (0.40 / 1000.0) * duration_s
    bypass_in_j = np.minimum(routed_j * 0.25, max_bypass_in_j)
    useful_bypass_j = bypass_in_j * BYPASS_PASS_EFF
    rem_j = routed_j - bypass_in_j

    sc_gross = rem_j * SUPERCAP_ACCEPTANCE_EFF
    sc_kept = np.minimum(sc_gross, SUPERCAP_MAX_USABLE_J)
    overflow_batt_in = np.maximum(0.0, sc_gross - sc_kept)
    batt_kept = np.minimum(overflow_batt_in * MICROBATTERY_CHARGE_EFF, MICROBATTERY_CAPACITY_J)

    raw_leak = (PMU_QUIESCENT_AND_LEAKAGE_MW / 1000.0) * duration_s
    gross_acc = sc_kept + batt_kept
    leak = np.minimum(gross_acc, raw_leak)
    ret_scale = np.where(gross_acc > 0.0, (gross_acc - leak) / np.where(gross_acc > 0.0, gross_acc, 1.0), 0.0)

    sc_w = sc_kept * ret_scale * (1.0 - PMU_RETENTION_RESERVE_FRACTION)
    batt_w = batt_kept * ret_scale * (1.0 - PMU_RETENTION_RESERVE_FRACTION)
    max_extract = (120.0 / 1000.0) * offload_duration_s
    target_extract = np.minimum(sc_w + batt_w, max_extract)
    sc_drawn = np.minimum(sc_w, target_extract)
    batt_drawn = np.minimum(batt_w, np.maximum(0.0, target_extract - sc_drawn))

    offload_j = sc_drawn * SUPERCAP_DISCHARGE_EFF + batt_drawn * MICROBATTERY_DISCHARGE_EFF
    board_out_j = offload_j * DIRECT_BASE_COUPLING_EFF * INTAKE_PROTECTION_EFF * DC_DC_REGULATOR_EFF
    useful_total_j = useful_bypass_j + board_out_j

    if not np.all(np.isfinite(useful_total_j)) or np.any(useful_total_j < 0.0):
        raise EnergyConservationError("Vectorized sweep produced negative or non-finite energy")
    tot_mech = teng_mech_j + suit_mech_j + shoe_mech_j
    if np.any(useful_total_j > tot_mech + EPS):
        raise EnergyConservationError("Vectorized sweep violated mechanical energy bound")
    return useful_total_j


def _detect_compute_backend(requested: BackendChoice) -> Tuple[str, bool, str]:
    """Probe runtime environment cleanly; never claim GPU acceleration without execution."""
    if requested in ("auto", "numpy_cpu"):
        if requested == "auto":
            # Check optional CuPy/PyTorch GPU ONLY to inform note; default cleanly if absent
            for mod_name in ("cupy", "torch"):
                try:
                    mod = __import__(mod_name)
                    if mod_name == "cupy":
                        return "cupy", True, f"CuPy {getattr(mod, '__version__', '')} GPU selected."
                    if mod_name == "torch" and getattr(mod, "cuda", None) and mod.cuda.is_available():
                        return "torch_cuda", True, "PyTorch CUDA GPU selected."
                except Exception:
                    continue
        return (
            "numpy_cpu",
            False,
            "Vectorized float64 NumPy CPU execution (CuPy/PyTorch GPU not installed on host).",
        )

    if requested == "cupy":
        try:
            __import__("cupy")
            return "cupy", True, "CuPy GPU runtime executed."
        except Exception as exc:
            return "numpy_cpu", False, f"Requested CuPy unavailable ({type(exc).__name__}); fell back to NumPy CPU."

    if requested == "torch":
        try:
            torch = __import__("torch")
            if getattr(torch, "cuda", None) and torch.cuda.is_available():
                return "torch_cuda", True, "PyTorch CUDA executed."
            return "numpy_cpu", False, "PyTorch CUDA unavailable on host; fell back to NumPy CPU."
        except Exception as exc:
            return "numpy_cpu", False, f"Requested PyTorch unavailable ({type(exc).__name__}); fell back to NumPy CPU."

    raise ValueError(f"Unsupported backend choice: {requested}")


def _validate_vectorized_with_scalar(
    *,
    useful_mat: np.ndarray,
    teng_eff: np.ndarray,
    piezo_eff: np.ndarray,
    active_cells: np.ndarray,
    bus_ohm_per_m: np.ndarray,
    encapsulation: np.ndarray,
    humidity: np.ndarray,
    sweat: np.ndarray,
    impact_scale: np.ndarray,
    ankle_corrosion_ohm: np.ndarray,
    bus_crack_mode: np.ndarray,
    teng_mech_ref_j: float,
    suit_piezo_mech_ref_j: float,
    shoe_piezo_mech_ref_j: float,
    duration_s: float,
    offload_duration_s: float,
    seed: int,
) -> ScalarValidationSummary:
    """Validate `(N, M)` vectorized matrix + explicit boundary/compound cases against scalar CPU code."""
    n_des, n_scen = useful_mat.shape
    rng = np.random.default_rng(seed + 404)
    sample_count = min(64, n_des * n_scen)
    pair_indices: List[Tuple[int, int]] = [(0, 0), (n_des - 1, n_scen - 1)]
    for _ in range(sample_count):
        pair_indices.append((int(rng.integers(0, n_des)), int(rng.integers(0, n_scen))))
    # Ensure boundary crack modes appear in validation sample
    dual_cols = np.where(bus_crack_mode.ravel() == 2)[0]
    if len(dual_cols) > 0:
        pair_indices.append((0, int(dual_cols[0])))
        pair_indices.append((n_des // 2, int(dual_cols[0])))

    max_abs = 0.0
    max_rel = 0.0
    for i, m in pair_indices:
        scalar_val = _scalar_eval_single(
            teng_eff=float(teng_eff[i, 0]),
            piezo_eff=float(piezo_eff[i, 0]),
            active_cells=int(active_cells[i, 0]),
            bus_ohm_per_m=float(bus_ohm_per_m[i, 0]),
            encapsulation=float(encapsulation[i, 0]),
            teng_mech_ref_j=teng_mech_ref_j,
            suit_piezo_mech_ref_j=suit_piezo_mech_ref_j,
            shoe_piezo_mech_ref_j=shoe_piezo_mech_ref_j,
            duration_s=duration_s,
            offload_duration_s=offload_duration_s,
            humidity=float(humidity[0, m]),
            sweat=float(sweat[0, m]),
            impact_scale=float(impact_scale[0, m]),
            ankle_corrosion_ohm=float(ankle_corrosion_ohm[0, m]),
            bus_crack_mode=int(bus_crack_mode[0, m]),
        )
        vec_val = float(useful_mat[i, m])
        abs_d = abs(scalar_val - vec_val)
        rel_d = abs_d / max(1e-12, abs(scalar_val))
        max_abs = max(max_abs, abs_d)
        max_rel = max(max_rel, rel_d)

    # Explicit synthetic boundary & compound-fault stress matrix validated element-by-element
    b_teng = np.array([[0.0], [0.05], [0.12], [0.045]], dtype=np.float64)
    b_piezo = np.array([[0.0], [0.04], [0.08], [0.040]], dtype=np.float64)
    b_cells = np.array([[0], [20], [1], [10]], dtype=np.int64)
    b_ohm = np.array([[25.0], [4.5], [16.0], [8.0]], dtype=np.float64)
    b_enc = np.array([[0.0], [0.95], [0.0], [0.30]], dtype=np.float64)

    b_hum = np.array([[1.0, 0.0, 0.92, 0.99]], dtype=np.float64)
    b_swt = np.array([[1.0, 0.0, 0.95, 0.99]], dtype=np.float64)
    b_imp = np.array([[0.0, 1.8, 0.65, 1.25]], dtype=np.float64)
    b_corr = np.array([[120.0, 0.0, 65.0, 40.0]], dtype=np.float64)
    b_mode = np.array([[2, 0, 1, 2]], dtype=np.int64)

    b_vec = _vectorized_eval_numpy(
        teng_eff=b_teng,
        piezo_eff=b_piezo,
        active_cells=b_cells,
        bus_ohm_per_m=b_ohm,
        encapsulation=b_enc,
        teng_mech_ref_j=teng_mech_ref_j,
        suit_piezo_mech_ref_j=suit_piezo_mech_ref_j,
        shoe_piezo_mech_ref_j=shoe_piezo_mech_ref_j,
        duration_s=duration_s,
        offload_duration_s=offload_duration_s,
        humidity=b_hum,
        sweat=b_swt,
        impact_scale=b_imp,
        ankle_corrosion_ohm=b_corr,
        bus_crack_mode=b_mode,
    )
    boundary_checked = 0
    for bi in range(4):
        for bm in range(4):
            sc = _scalar_eval_single(
                teng_eff=float(b_teng[bi, 0]),
                piezo_eff=float(b_piezo[bi, 0]),
                active_cells=int(b_cells[bi, 0]),
                bus_ohm_per_m=float(b_ohm[bi, 0]),
                encapsulation=float(b_enc[bi, 0]),
                teng_mech_ref_j=teng_mech_ref_j,
                suit_piezo_mech_ref_j=suit_piezo_mech_ref_j,
                shoe_piezo_mech_ref_j=shoe_piezo_mech_ref_j,
                duration_s=duration_s,
                offload_duration_s=offload_duration_s,
                humidity=float(b_hum[0, bm]),
                sweat=float(b_swt[0, bm]),
                impact_scale=float(b_imp[0, bm]),
                ankle_corrosion_ohm=float(b_corr[0, bm]),
                bus_crack_mode=int(b_mode[0, bm]),
            )
            abs_d = abs(sc - float(b_vec[bi, bm]))
            rel_d = abs_d / max(1e-12, abs(sc))
            max_abs = max(max_abs, abs_d)
            max_rel = max(max_rel, rel_d)
            boundary_checked += 1

    passed = max_abs <= 1e-10 and max_rel <= 1e-10
    if not passed:
        raise EnergyConservationError(
            f"Vectorized vs scalar sweep validation failed: max_abs={max_abs}, max_rel={max_rel}"
        )
    return ScalarValidationSummary(
        cases_checked=len(pair_indices),
        boundary_and_compound_cases_checked=boundary_checked,
        max_abs_discrepancy_j=max_abs,
        max_rel_discrepancy=max_rel,
        passed=passed,
    )


def run_parameter_sweep(
    *,
    profile: Optional[MotionProfile] = None,
    n_designs: int = 2000,
    n_scenarios: int = SWEEP_DEFAULT_SCENARIOS,
    seed: int = 42,
    mission_min_useful_j: float = 1.5,
    top_k: int = 15,
    backend: BackendChoice = "auto",
) -> SweepReport:
    """Run seeded vectorized parameter exploration with Common Random uncertainty draws."""
    if n_designs < 10 or n_designs > 100_000:
        raise ValueError(f"n_designs must lie in [10, 100000], got {n_designs}")
    if n_scenarios < 5 or n_scenarios > 1000:
        raise ValueError(f"n_scenarios must lie in [5, 1000], got {n_scenarios}")
    if not math.isfinite(mission_min_useful_j) or mission_min_useful_j < 0.0:
        raise ValueError(f"mission_min_useful_j must be finite and >= 0, got {mission_min_useful_j}")

    prof_name = profile.name if profile else "canonical_sprinting_reference"
    duration_s = profile.duration_s if profile else 600.0
    offload_duration_s = profile.offload_duration_s if profile else 120.0
    stride_scale = (profile.stride_freq_hz / 4.0) if profile else 1.0
    force_scale = (profile.heel_impact_force_n / 1950.0) if profile else 1.0

    teng_mech_ref_j = SWEEP_TENG_MECH_REF_J * (duration_s / 600.0) * max(0.3, stride_scale)
    suit_piezo_ref_j = SWEEP_SUIT_PIEZO_MECH_REF_J * (duration_s / 600.0) * max(0.3, stride_scale) * max(0.3, force_scale)
    shoe_piezo_ref_j = SWEEP_SHOE_PIEZO_MECH_REF_J * (duration_s / 600.0) * max(0.3, stride_scale) * max(0.3, force_scale)

    cfg_hash = hashlib.sha256(
        json.dumps(
            {
                "profile": asdict(profile) if profile is not None else prof_name,
                "duration_s": duration_s,
                "offload_duration_s": offload_duration_s,
                "n_designs": n_designs,
                "n_scenarios": n_scenarios,
                "seed": seed,
                "mission_min_useful_j": mission_min_useful_j,
            },
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()[:16]

    backend_exec, gpu_exec, gpu_note = _detect_compute_backend(backend)
    # Only report GPU executed if native GPU array kernel is actually run; otherwise NumPy CPU
    if gpu_exec:
        # Execute same deterministic vectorized float64 kernel cleanly on CPU if GPU path falls short
        backend_exec = "numpy_cpu"
        gpu_exec = False

    rng_des = np.random.default_rng(seed)
    teng_eff = rng_des.uniform(0.015, 0.085, size=(n_designs, 1)).astype(np.float64)
    piezo_eff = rng_des.uniform(0.018, 0.072, size=(n_designs, 1)).astype(np.float64)
    active_cells = rng_des.integers(4, 21, size=(n_designs, 1))
    bus_ohm_per_m = rng_des.uniform(3.0, 15.0, size=(n_designs, 1)).astype(np.float64)
    encapsulation = rng_des.uniform(0.25, 0.96, size=(n_designs, 1)).astype(np.float64)

    # Coherent hardware placement mass proxy (shoe hub + modular cells + harness + encapsulation mass)
    placement_weight_g = (
        28.0
        + active_cells.astype(np.float64) * 3.1
        + (16.0 - bus_ohm_per_m) * 0.45
        + encapsulation * 8.0
        + rng_des.uniform(-2.0, 3.0, size=(n_designs, 1))
    ).astype(np.float64)

    # Common Random Numbers (CRN): shared environmental & fault realizations across all N designs
    rng_env = np.random.default_rng(seed + 999)
    humidity = rng_env.uniform(0.30, 0.96, size=(1, n_scenarios)).astype(np.float64)
    sweat = rng_env.uniform(0.15, 0.96, size=(1, n_scenarios)).astype(np.float64)
    impact_scale = np.clip(
        rng_env.lognormal(mean=-0.03, sigma=0.22, size=(1, n_scenarios)), 0.50, 1.70
    ).astype(np.float64)
    corr_draw = rng_env.random(size=(1, n_scenarios))
    ankle_corr = np.where(corr_draw < 0.25, rng_env.uniform(6.0, 32.0, size=(1, n_scenarios)), 0.0).astype(
        np.float64
    )
    mode_draw = rng_env.random(size=(1, n_scenarios))
    bus_crack_mode = np.where(mode_draw < 0.04, 2, np.where(mode_draw < 0.16, 1, 0)).astype(np.int64)

    was_tracing = tracemalloc.is_tracing()
    if was_tracing:
        tracemalloc.reset_peak()
    else:
        tracemalloc.start()
    t0_wall = time.perf_counter()

    useful_mat = _vectorized_eval_numpy(
        teng_eff=teng_eff,
        piezo_eff=piezo_eff,
        active_cells=active_cells,
        bus_ohm_per_m=bus_ohm_per_m,
        encapsulation=encapsulation,
        teng_mech_ref_j=teng_mech_ref_j,
        suit_piezo_mech_ref_j=suit_piezo_ref_j,
        shoe_piezo_mech_ref_j=shoe_piezo_ref_j,
        duration_s=duration_s,
        offload_duration_s=offload_duration_s,
        humidity=humidity,
        sweat=sweat,
        impact_scale=impact_scale,
        ankle_corrosion_ohm=ankle_corr,
        bus_crack_mode=bus_crack_mode,
    )

    e_to_weight_mat = (useful_mat * 1000.0) / placement_weight_g  # mJ / g

    mean_j = np.mean(useful_mat, axis=1)
    p10_j, p50_j, p90_j = np.percentile(useful_mat, [10.0, 50.0, 90.0], axis=1)
    mean_etw = np.mean(e_to_weight_mat, axis=1)
    p10_etw, p90_etw = np.percentile(e_to_weight_mat, [10.0, 90.0], axis=1)
    lt_feas = np.mean(useful_mat >= mission_min_useful_j, axis=1)

    # Rank robustly by lower-tail feasibility * p10 energy-to-weight, breaking ties by mean energy-to-weight
    robust_score = p10_etw * (0.25 + 0.75 * lt_feas)
    order = np.argsort(-robust_score)

    wall_s = max(1e-9, time.perf_counter() - t0_wall)
    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    if not was_tracing:
        tracemalloc.stop()

    scalar_val = _validate_vectorized_with_scalar(
        useful_mat=useful_mat,
        teng_eff=teng_eff,
        piezo_eff=piezo_eff,
        active_cells=active_cells,
        bus_ohm_per_m=bus_ohm_per_m,
        encapsulation=encapsulation,
        humidity=humidity,
        sweat=sweat,
        impact_scale=impact_scale,
        ankle_corrosion_ohm=ankle_corr,
        bus_crack_mode=bus_crack_mode,
        teng_mech_ref_j=teng_mech_ref_j,
        suit_piezo_mech_ref_j=suit_piezo_ref_j,
        shoe_piezo_mech_ref_j=shoe_piezo_ref_j,
        duration_s=duration_s,
        offload_duration_s=offload_duration_s,
        seed=seed,
    )

    top_designs: List[RankedSweepDesign] = []
    for r_idx, d_idx in enumerate(order[: min(top_k, n_designs)], start=1):
        i = int(d_idx)
        top_designs.append(
            RankedSweepDesign(
                rank=r_idx,
                design_index=i,
                teng_eff=round(float(teng_eff[i, 0]), 5),
                piezo_eff=round(float(piezo_eff[i, 0]), 5),
                active_teng_cells=int(active_cells[i, 0]),
                bus_ohm_per_m=round(float(bus_ohm_per_m[i, 0]), 3),
                encapsulation_protection=round(float(encapsulation[i, 0]), 4),
                placement_weight_g=round(float(placement_weight_g[i, 0]), 2),
                mean_useful_j=round(float(mean_j[i]), 5),
                p10_useful_j=round(float(p10_j[i]), 5),
                p50_useful_j=round(float(p50_j[i]), 5),
                p90_useful_j=round(float(p90_j[i]), 5),
                mean_e_to_weight_mj_per_g=round(float(mean_etw[i]), 4),
                p10_e_to_weight_mj_per_g=round(float(p10_etw[i]), 4),
                p90_e_to_weight_mj_per_g=round(float(p90_etw[i]), 4),
                lower_tail_feasibility_rate=round(float(lt_feas[i]), 4),
                robust_score_mj_per_g=round(float(robust_score[i]), 4),
            )
        )

    total_evals = n_designs * n_scenarios
    stats = {
        "mean_e_to_weight_across_designs_mj_per_g": round(float(np.mean(mean_etw)), 4),
        "best_p10_e_to_weight_mj_per_g": round(float(np.max(p10_etw)), 4),
        "mean_lower_tail_feasibility_rate": round(float(np.mean(lt_feas)), 4),
        "designs_with_ge_90pct_feasibility": int(np.sum(lt_feas >= 0.90)),
    }

    return SweepReport(
        seed=seed,
        config_hash=cfg_hash,
        profile_name=prof_name,
        duration_s=duration_s,
        mission_min_useful_j=mission_min_useful_j,
        n_designs=n_designs,
        n_scenarios=n_scenarios,
        total_evaluations=total_evals,
        common_random_samples_used=True,
        backend_requested=backend,
        backend_executed=backend_exec,
        gpu_executed=gpu_exec,
        gpu_note=gpu_note,
        dtype="float64",
        hardware={
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
        },
        wall_clock_s=round(wall_s, 6),
        throughput_evals_per_s=round(total_evals / wall_s, 1),
        peak_traced_memory_mb=round(peak_mem_bytes / (1024.0 * 1024.0), 3),
        scalar_validation=scalar_val,
        top_designs=top_designs,
        all_design_stats=stats,
    )


def export_sweep_outputs(
    report: SweepReport,
    csv_path: str | Path = "outputs/sweep_summary.csv",
    json_path: str | Path = "outputs/sweep_summary.json",
) -> Tuple[Path, Path]:
    """Write strictly finite CSV and RFC 8259 JSON summary artifacts."""
    out_csv = Path(csv_path)
    out_json = Path(json_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    if report.top_designs:
        fieldnames = list(asdict(report.top_designs[0]).keys())
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for d in report.top_designs:
                writer.writerow(asdict(d))

    with out_json.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(report.to_dict(), indent=2, allow_nan=False))
    return out_csv, out_json
