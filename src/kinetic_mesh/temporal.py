"""Discrete time-stepped temporal feasibility simulator with strict rail causality (V2.1).

Separates two causally isolated rails:
- Wearable / on-shoe rail (`rail="wearable"`): active ONLY during exercise `[0, duration_s)`
  and powered strictly from `useful_bypass_j` (0.0 J when `bypass_to_sense=False`).
- Ground transfer board rail (`rail="board"`): receives `0.0 mW` during exercise
  `[0, duration_s)` and receives `regulated_output_j` ONLY during the actual offload
  window `[duration_s, duration_s + offload_duration_s)`.

Enforces exact step-duration consistency (`len(trace) * dt_s == duration_s`) and
explicitly tracks buffer overflow, cold-boot startup energy, and leakage in a closed
millijoule ledger.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

from kinetic_mesh.layers.storage import (
    PMU_QUIESCENT_AND_LEAKAGE_MW,
    SUPERCAP_MAX_USABLE_J,
)
from kinetic_mesh.models import (
    EPS,
    EnergyConservationError,
    LoadTarget,
    MotionProfile,
    TemporalFeasibilityClass,
    TemporalLoadReport,
    validate_finite_non_negative,
)


def _validate_step_grid(duration_s: float, dt_s: float) -> int:
    """Validate finite positive duration_s and dt_s and exact integer step alignment."""
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError(f"dt_s must be finite and positive, got {dt_s}")
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError(f"duration_s must be finite and positive, got {duration_s}")
    n_steps = int(round(duration_s / dt_s))
    if n_steps < 1 or abs(n_steps * dt_s - duration_s) > 1e-9:
        raise ValueError(
            f"Requested duration_s ({duration_s}) must be a positive integer multiple of dt_s ({dt_s})"
        )
    return n_steps


def generate_harvest_timeseries(
    profile: MotionProfile,
    total_usable_energy_j: float,
    dt_s: float = 0.05,
    duration_s: Optional[float] = None,
) -> np.ndarray:
    """Synthesize a discrete intermittent exercise waveform (mW) matching exact duration_s."""
    target_duration = profile.duration_s if duration_s is None else duration_s
    if abs(target_duration - profile.duration_s) > 1e-9:
        raise ValueError(
            f"Requested duration_s ({target_duration}) does not match profile.duration_s "
            f"({profile.duration_s})."
        )
    n_steps = _validate_step_grid(target_duration, dt_s)
    total_j = validate_finite_non_negative(total_usable_energy_j, "temporal.total_usable_energy_j")

    power_mw = np.zeros(n_steps, dtype=float)
    if total_j == 0.0 or profile.stride_freq_hz + profile.jump_rate_hz <= 0.0:
        if total_j > EPS:
            raise EnergyConservationError(
                f"Cannot deliver {total_j} J across zero-motion wearable trace."
            )
        return power_mw

    rng = np.random.default_rng(profile.random_seed + 101)
    effective_rate_hz = max(0.05, profile.stride_freq_hz + 1.5 * profile.jump_rate_hz)
    period_steps = max(1, int(round((1.0 / effective_rate_hz) / dt_s)))
    pulse_width_steps = max(1, int(round(0.05 / dt_s)))

    idx = 0
    while idx < n_steps:
        amp = 1.0
        if profile.impact_variance > 0.0:
            sigma2 = math.log(1.0 + profile.impact_variance ** 2)
            sigma = math.sqrt(sigma2)
            amp = float(np.clip(rng.lognormal(mean=-0.5 * sigma2, sigma=sigma), 0.15, 4.5))
        end_idx = min(n_steps, idx + pulse_width_steps)
        power_mw[idx:end_idx] += amp

        jitter = 0
        if profile.impact_variance > 0.25 and period_steps > 2:
            jitter = int(rng.integers(-max(1, period_steps // 3), max(2, period_steps // 2)))
        idx += max(1, period_steps + jitter)

    raw_sum_j = float(np.sum(power_mw)) * 1e-3 * dt_s
    if raw_sum_j <= 0.0:
        power_mw[0] = 1.0
        raw_sum_j = 1e-3 * dt_s

    power_mw *= total_j / raw_sum_j

    check_j = float(np.sum(power_mw)) * 1e-3 * dt_s
    if not math.isfinite(check_j) or abs(check_j - total_j) > 1e-9:
        raise EnergyConservationError(
            f"Generated harvest trace energy {check_j} J drifted from target {total_j} J"
        )
    return power_mw


def generate_board_offload_timeseries(
    *,
    exercise_duration_s: float,
    offload_duration_s: float,
    board_regulated_energy_j: float,
    dt_s: float = 0.05,
    include_exercise_idle: bool = True,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Build a causal ground-board power trace active ONLY during the offload window.

    Returns (power_mw_array, (active_start_step, active_end_step)).
    During exercise `[0, exercise_duration_s)`, ground-board intake is strictly 0.0 mW.
    """
    board_j = validate_finite_non_negative(board_regulated_energy_j, "temporal.board_regulated_energy_j")
    n_ex = _validate_step_grid(exercise_duration_s, dt_s) if include_exercise_idle else 0

    if offload_duration_s == 0.0:
        if board_j > EPS:
            raise EnergyConservationError(
                f"Cannot offload {board_j} J over a 0.0 s offload window."
            )
        total_steps = n_ex if include_exercise_idle else 1
        return np.zeros(total_steps, dtype=float), (n_ex, n_ex)

    n_off = _validate_step_grid(offload_duration_s, dt_s)
    total_steps = n_ex + n_off
    power_mw = np.zeros(total_steps, dtype=float)
    if board_j > 0.0:
        window_power_mw = (board_j * 1000.0) / offload_duration_s
        power_mw[n_ex: n_ex + n_off] = window_power_mw

    check_j = float(np.sum(power_mw)) * 1e-3 * dt_s
    if not math.isfinite(check_j) or abs(check_j - board_j) > 1e-9:
        raise EnergyConservationError(
            f"Generated board trace energy {check_j} J drifted from target {board_j} J"
        )
    return power_mw, (n_ex, n_ex + n_off)


def simulate_timeseries(
    *,
    target: LoadTarget,
    duration_s: float,
    dt_s: float = 0.05,
    harvest_power_mw: Optional[Sequence[float]] = None,
    profile: Optional[MotionProfile] = None,
    total_usable_energy_j: Optional[float] = None,
    active_window_steps: Optional[Tuple[int, int]] = None,
    buffer_capacity_j: float = SUPERCAP_MAX_USABLE_J,
    initial_buffer_soc: float = 0.0,
    acceptance_eff: float = 1.0,
    pmu_leakage_mw: float = PMU_QUIESCENT_AND_LEAKAGE_MW,
) -> TemporalLoadReport:
    """Run a discrete time-stepped buffer SoC, cold-boot, overflow, and brownout simulation.

    Strictly requires `len(harvest_power_mw) * dt_s == duration_s` (within 1e-9 s) and
    enforces closed conservation of buffer energy:
        initial + harvested == final + load_consumed + startup_consumed + leakage + overflow
    """
    n_steps = _validate_step_grid(duration_s, dt_s)
    if not math.isfinite(buffer_capacity_j) or buffer_capacity_j <= 0.0:
        raise ValueError(f"buffer_capacity_j must be positive, got {buffer_capacity_j}")
    if not math.isfinite(initial_buffer_soc) or not (0.0 <= initial_buffer_soc <= 1.0):
        raise ValueError(f"initial_buffer_soc must lie in [0.0, 1.0], got {initial_buffer_soc}")
    if not math.isfinite(acceptance_eff) or not (0.0 <= acceptance_eff <= 1.0):
        raise ValueError(f"acceptance_eff must lie in [0.0, 1.0], got {acceptance_eff}")

    if harvest_power_mw is not None:
        trace_mw = np.asarray(harvest_power_mw, dtype=float)
        if trace_mw.ndim != 1 or len(trace_mw) == 0:
            raise ValueError("harvest_power_mw must be a non-empty 1D sequence")
        if len(trace_mw) != n_steps:
            actual_duration = len(trace_mw) * dt_s
            raise ValueError(
                f"Time-series duration ({actual_duration:.6g} s, {len(trace_mw)} steps) "
                f"does not match requested duration_s ({duration_s:.6g} s, {n_steps} steps)."
            )
        if not np.all(np.isfinite(trace_mw)) or np.any(trace_mw < 0.0):
            raise EnergyConservationError("harvest_power_mw contains negative or non-finite values")
    elif profile is not None and total_usable_energy_j is not None:
        trace_mw = generate_harvest_timeseries(
            profile,
            total_usable_energy_j,
            dt_s=dt_s,
            duration_s=duration_s,
        )
    else:
        raise ValueError("Provide either harvest_power_mw or (profile and total_usable_energy_j)")

    win_start, win_end = active_window_steps if active_window_steps is not None else (0, n_steps)
    win_start = max(0, min(n_steps, win_start))
    win_end = max(win_start, min(n_steps, win_end))
    active_window_steps_count = win_end - win_start
    active_window_s = active_window_steps_count * dt_s

    startup_cost_j = target.startup_cost_mj / 1000.0
    min_operating_j = target.min_operating_energy_mj / 1000.0
    startup_threshold_j = min_operating_j + startup_cost_j

    load_power_w = target.effective_power_mw / 1000.0
    leak_w = max(0.0, pmu_leakage_mw) / 1000.0
    load_step_j = load_power_w * dt_s
    leak_step_j = leak_w * dt_s

    initial_buffer_j = initial_buffer_soc * buffer_capacity_j
    buffer_j = initial_buffer_j
    is_on = False
    cold_boots = 0
    brownout_count = 0
    uptime_steps = 0
    active_window_uptime_steps = 0
    current_run_steps = 0
    max_run_steps = 0

    total_harvested_to_buffer_j = 0.0
    total_load_consumed_j = 0.0
    startup_energy_consumed_j = 0.0
    leakage_energy_j = 0.0
    buffer_overflow_j = 0.0
    peak_buffer_j = buffer_j
    min_buffer_j = buffer_j

    for step_idx in range(n_steps):
        e_in_j = float(trace_mw[step_idx]) * 1e-3 * dt_s * acceptance_eff
        total_harvested_to_buffer_j += e_in_j
        buffer_j += e_in_j
        if buffer_j > buffer_capacity_j:
            buffer_overflow_j += buffer_j - buffer_capacity_j
            buffer_j = buffer_capacity_j

        actual_leak_j = min(buffer_j, leak_step_j)
        buffer_j -= actual_leak_j
        leakage_energy_j += actual_leak_j

        if not is_on:
            if buffer_j >= startup_threshold_j and startup_threshold_j <= buffer_capacity_j:
                buffer_j -= startup_cost_j
                startup_energy_consumed_j += startup_cost_j
                is_on = True
                cold_boots += 1

        if is_on:
            if buffer_j - load_step_j >= min_operating_j:
                buffer_j -= load_step_j
                total_load_consumed_j += load_step_j
                uptime_steps += 1
                if win_start <= step_idx < win_end:
                    active_window_uptime_steps += 1
                current_run_steps += 1
                if current_run_steps > max_run_steps:
                    max_run_steps = current_run_steps
            else:
                brownout_count += 1
                is_on = False
                current_run_steps = 0

        if buffer_j > peak_buffer_j:
            peak_buffer_j = buffer_j
        if buffer_j < min_buffer_j:
            min_buffer_j = buffer_j

    # Closed temporal buffer ledger invariant
    lhs_j = initial_buffer_j + total_harvested_to_buffer_j
    rhs_j = (
        buffer_j
        + total_load_consumed_j
        + startup_energy_consumed_j
        + leakage_energy_j
        + buffer_overflow_j
    )
    if abs(lhs_j - rhs_j) > EPS:
        raise EnergyConservationError(
            f"Temporal buffer conservation violated for '{target.name}': "
            f"lhs={lhs_j:.12g} J vs rhs={rhs_j:.12g} J"
        )

    uptime_fraction = uptime_steps / n_steps
    active_window_uptime_fraction = (
        active_window_uptime_steps / active_window_steps_count
        if active_window_steps_count > 0
        else 0.0
    )
    max_continuous_runtime_s = max_run_steps * dt_s

    if cold_boots == 0 or (uptime_fraction < 0.05 and active_window_uptime_fraction < 0.05):
        classification: TemporalFeasibilityClass = "INSUFFICIENT"
        note = "Rail buffer never sustained startup + operating threshold reliably."
    elif brownout_count == 0 and uptime_fraction >= 0.95:
        classification = "CONTINUOUS"
        note = "Buffer sustained continuous operation without brownout after initial wake."
    else:
        classification = "DUTY_CYCLED"
        if target.rail == "board" and win_start > 0:
            note = (
                f"Offload-window operation ({active_window_uptime_fraction * 100:.1f}% uptime "
                f"inside {active_window_s:.0f} s offload; 0% during exercise)."
            )
        else:
            note = (
                f"Intermittent operation with {brownout_count} brownout(s) due to pulse gaps "
                "or startup energy draw."
            )

    return TemporalLoadReport(
        target_name=target.name,
        rail=target.rail,
        dt_s=dt_s,
        duration_s=duration_s,
        active_window_s=active_window_s,
        required_avg_power_mw=target.effective_power_mw,
        startup_cost_mj=target.startup_cost_mj,
        min_operating_energy_mj=target.min_operating_energy_mj,
        startup_threshold_mj=startup_threshold_j * 1000.0,
        brownout_count=brownout_count,
        cold_boots=cold_boots,
        uptime_fraction=uptime_fraction,
        active_window_uptime_fraction=active_window_uptime_fraction,
        max_continuous_runtime_s=max_continuous_runtime_s,
        initial_buffer_soc=initial_buffer_soc,
        final_buffer_soc=buffer_j / buffer_capacity_j,
        peak_buffer_soc=peak_buffer_j / buffer_capacity_j,
        min_buffer_soc=min_buffer_j / buffer_capacity_j,
        total_harvested_to_buffer_mj=total_harvested_to_buffer_j * 1000.0,
        total_load_consumed_mj=total_load_consumed_j * 1000.0,
        startup_energy_consumed_mj=startup_energy_consumed_j * 1000.0,
        leakage_energy_mj=leakage_energy_j * 1000.0,
        buffer_overflow_mj=buffer_overflow_j * 1000.0,
        classification=classification,
        notes=note,
    )
