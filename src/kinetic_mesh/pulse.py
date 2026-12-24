"""Pulse-resolved electrical circuit & event-driven load qualification engine (V2.2.1).

Replaces duty-cycle power averaging with an explicit capacitor + ESR + current-limit +
regulator circuit simulation resolved down to individual burst events.

Key corrective guarantees:
- Eliminates vacuous burst success: requires observed coverage of the full scheduled
  burst duration and delivered active energy before declaring success.
- Honors `ElectricalBufferConfig.v_min_cutoff_v` alongside `target.min_operating_voltage_v`.
- Includes leakage and all electrical losses in end-of-step voltage prediction.
- Uses cancellation-free rationalized quadratic formula for numerical stability at small ESR.
- Separates complete bursts, partial end-of-session bursts, cold-start misses,
  operational misses, and interrupted bursts, computing active-window rates over identical sets,
  and distinguishes `QUALIFIED_WITH_WARMUP` (cold-start misses only) from `PARTIAL_WINDOW`.
- Preserves `simulate_pulse_resolved_grid` explicitly as a discretization cross-check
  that splits cells across harvest, burst, and window boundaries to preserve strict causality
  (see `reference_solver.py` for independent analytical & ODE validation).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from kinetic_mesh.models import (
    DEFAULT_BOARD_BUFFER,
    DEFAULT_WEARABLE_BUFFER,
    EPS,
    ElectricalBufferConfig,
    EnergyConservationError,
    LoadTarget,
    MotionProfile,
    PulseQualificationClass,
    PulseResolvedReport,
    RailType,
    validate_finite_non_negative,
)


@dataclass(frozen=True)
class HarvestPulseEvent:
    """Piecewise-constant harvested power interval [start_s, end_s) arriving at a rail buffer."""

    start_s: float
    end_s: float
    power_mw: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.start_s) or not math.isfinite(self.end_s):
            raise ValueError("HarvestPulseEvent start_s and end_s must be finite")
        if self.start_s < 0.0:
            raise ValueError(f"HarvestPulseEvent start_s must be >= 0, got {self.start_s}")
        if self.end_s < self.start_s:
            raise ValueError(f"Pulse end_s ({self.end_s}) < start_s ({self.start_s})")
        if not math.isfinite(self.power_mw) or self.power_mw < 0.0:
            raise EnergyConservationError(f"Invalid pulse power_mw: {self.power_mw}")


@dataclass(frozen=True)
class PulseTraceData:
    """Recorded time-series telemetry for plotting and reproducible CSV export."""

    times_s: List[float]
    harvest_power_mw: List[float]
    load_demand_mw: List[float]
    v_oc_v: List[float]
    v_term_v: List[float]
    soc: List[float]
    missed_burst_times_s: List[float]
    interrupted_burst_times_s: List[float]


@dataclass(frozen=True)
class _ElectricalPoint:
    feasible: bool
    reason: str
    current_a: float
    v_term_v: float
    sag_v: float
    esr_loss_w: float
    reg_loss_w: float
    p_term_w: float


def _validate_simulation_inputs(
    *,
    duration_s: float,
    initial_buffer_soc: float,
    active_window_s_range: Optional[Tuple[float, float]],
) -> Tuple[float, float]:
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError(f"duration_s must be finite and positive, got {duration_s}")
    if not math.isfinite(initial_buffer_soc) or not (0.0 <= initial_buffer_soc <= 1.0):
        raise ValueError(
            f"initial_buffer_soc must be finite and lie in [0.0, 1.0], got {initial_buffer_soc}"
        )
    if active_window_s_range is None:
        return 0.0, duration_s
    win_start, win_end = active_window_s_range
    if not math.isfinite(win_start) or not math.isfinite(win_end):
        raise ValueError("active_window_s_range bounds must be finite")
    if win_start < 0.0 or win_end > duration_s + 1e-12 or win_end < win_start:
        raise ValueError(
            f"Invalid active_window_s_range ({win_start}, {win_end}) for duration_s={duration_s}"
        )
    return float(win_start), min(duration_s, float(win_end))


def _solve_electrical_point(
    e_cap_j: float,
    load_power_w: float,
    buf: ElectricalBufferConfig,
    effective_v_min_v: float,
) -> _ElectricalPoint:
    """Solve capacitor + ESR + regulator operating point using cancellation-free quadratic.

    Uses the rationalized identity:
        I = 2 * P_term / (V_oc + sqrt(V_oc^2 - 4 * R_esr * P_term))
    which avoids subtractive catastrophic cancellation as R_esr -> 0.
    """
    v_oc = math.sqrt(max(0.0, 2.0 * e_cap_j / buf.capacitance_f))
    if v_oc < effective_v_min_v - 1e-12:
        if load_power_w <= 0.0:
            return _ElectricalPoint(False, "voltage_sag", 0.0, v_oc, 0.0, 0.0, 0.0, 0.0)
        p_term_w = load_power_w / buf.regulator_efficiency
        return _ElectricalPoint(
            False, "voltage_sag", 0.0, v_oc, 0.0, 0.0, p_term_w - load_power_w, p_term_w
        )

    if load_power_w <= 0.0:
        return _ElectricalPoint(True, "", 0.0, v_oc, 0.0, 0.0, 0.0, 0.0)

    p_term_w = load_power_w / buf.regulator_efficiency
    reg_loss_w = p_term_w - load_power_w
    i_max_a = buf.max_discharge_current_ma / 1000.0

    if v_oc <= 0.0:
        return _ElectricalPoint(False, "voltage_sag", 0.0, 0.0, 0.0, 0.0, reg_loss_w, p_term_w)

    disc = (v_oc ** 2) - 4.0 * buf.esr_ohm * p_term_w
    if disc < 0.0:
        return _ElectricalPoint(
            False, "voltage_sag", i_max_a, 0.0, v_oc, 0.0, reg_loss_w, p_term_w
        )

    sqrt_disc = math.sqrt(disc)
    denom = v_oc + sqrt_disc
    if denom <= 0.0:
        return _ElectricalPoint(False, "voltage_sag", 0.0, 0.0, v_oc, 0.0, reg_loss_w, p_term_w)

    current_a = (2.0 * p_term_w) / denom
    v_term = v_oc - current_a * buf.esr_ohm
    sag_v = max(0.0, v_oc - v_term)
    esr_loss_w = (current_a ** 2) * buf.esr_ohm

    if current_a > i_max_a + 1e-12:
        return _ElectricalPoint(
            False, "current_limit", current_a, v_term, sag_v, esr_loss_w, reg_loss_w, p_term_w
        )
    if v_term < effective_v_min_v - 1e-12:
        return _ElectricalPoint(
            False, "voltage_sag", current_a, v_term, sag_v, esr_loss_w, reg_loss_w, p_term_w
        )

    return _ElectricalPoint(True, "", current_a, v_term, sag_v, esr_loss_w, reg_loss_w, p_term_w)


def build_wearable_harvest_events(
    profile: MotionProfile,
    wearable_bypass_energy_j: float,
) -> List[HarvestPulseEvent]:
    """Build deterministic stride/jump harvest pulse events over [0, profile.duration_s)."""
    total_j = validate_finite_non_negative(wearable_bypass_energy_j, "pulse.wearable_bypass_energy_j")
    if total_j == 0.0 or (profile.stride_freq_hz + profile.jump_rate_hz) <= 0.0:
        if total_j > EPS:
            raise EnergyConservationError("Cannot schedule positive wearable energy without motion")
        return []

    rng = np.random.default_rng(profile.random_seed + 101)
    effective_rate_hz = max(0.05, profile.stride_freq_hz + 1.5 * profile.jump_rate_hz)
    period_s = 1.0 / effective_rate_hz
    pulse_width_s = min(0.050, 0.5 * period_s)

    raw_events: List[Tuple[float, float, float]] = []
    t = 0.0
    while t < profile.duration_s - 1e-12:
        amp = 1.0
        if profile.impact_variance > 0.0:
            sigma2 = math.log(1.0 + profile.impact_variance ** 2)
            sigma = math.sqrt(sigma2)
            amp = float(np.clip(rng.lognormal(mean=-0.5 * sigma2, sigma=sigma), 0.15, 4.5))
        t_end = min(profile.duration_s, t + pulse_width_s)
        if t_end > t + 1e-12:
            raw_events.append((t, t_end, amp))

        jitter_s = 0.0
        if profile.impact_variance > 0.25:
            jitter_s = float(rng.uniform(-0.25 * period_s, 0.35 * period_s))
        t += max(pulse_width_s * 1.1, period_s + jitter_s)

    raw_energy = sum(amp * (t1 - t0) for t0, t1, amp in raw_events)
    if raw_energy <= 0.0:
        return []

    scale_mw = (total_j * 1000.0) / raw_energy
    events = [HarvestPulseEvent(t0, t1, amp * scale_mw) for t0, t1, amp in raw_events]
    check_j = sum(ev.power_mw * 1e-3 * (ev.end_s - ev.start_s) for ev in events)
    if abs(check_j - total_j) > 1e-9:
        raise EnergyConservationError(f"Wearable pulse energy mismatch: {check_j} vs {total_j}")
    return events


def build_board_offload_events(
    *,
    exercise_duration_s: float,
    offload_duration_s: float,
    board_regulated_energy_j: float,
) -> List[HarvestPulseEvent]:
    """Build causal board offload event active ONLY during [exercise_s, exercise_s + offload_s)."""
    board_j = validate_finite_non_negative(board_regulated_energy_j, "pulse.board_regulated_energy_j")
    if offload_duration_s <= 0.0 or board_j == 0.0:
        if board_j > EPS and offload_duration_s <= 0.0:
            raise EnergyConservationError("Positive board energy cannot offload in 0 s")
        return []
    power_mw = (board_j * 1000.0) / offload_duration_s
    return [
        HarvestPulseEvent(
            start_s=exercise_duration_s,
            end_s=exercise_duration_s + offload_duration_s,
            power_mw=power_mw,
        )
    ]


def default_buffer_for_rail(rail: RailType) -> ElectricalBufferConfig:
    return DEFAULT_WEARABLE_BUFFER if rail == "wearable" else DEFAULT_BOARD_BUFFER


def _harvest_power_at_slices(
    events: Sequence[HarvestPulseEvent],
    duration_s: float,
) -> List[Tuple[float, float, float]]:
    """Convert harvest events into disjoint timeline slices in O(N log N) sweep-line time."""
    deltas: Dict[float, float] = {0.0: 0.0, duration_s: 0.0}
    for ev in events:
        s = max(0.0, min(duration_s, ev.start_s))
        e = max(0.0, min(duration_s, ev.end_s))
        if e - s <= 1e-12:
            continue
        deltas[s] = deltas.get(s, 0.0) + ev.power_mw
        deltas[e] = deltas.get(e, 0.0) - ev.power_mw

    sorted_pts = sorted(deltas.keys())
    slices: List[Tuple[float, float, float]] = []
    running_mw = 0.0
    for idx in range(len(sorted_pts) - 1):
        a = sorted_pts[idx]
        running_mw = max(0.0, running_mw + deltas[a])
        b = sorted_pts[idx + 1]
        if b - a > 1e-12:
            slices.append((a, b, running_mw))
    return slices


def _schedule_load_bursts(
    target: LoadTarget,
    duration_s: float,
) -> List[Tuple[float, float, bool]]:
    """Return scheduled burst intervals `(start_s, end_s, is_complete)` over `[0, duration_s)`."""
    burst_dt = target.resolved_burst_duration_s
    rep_dt = target.resolved_repetition_interval_s
    if burst_dt <= 0.0:
        return []
    bursts: List[Tuple[float, float, bool]] = []
    k = 0
    while True:
        t0 = k * rep_dt
        if t0 >= duration_s - 1e-12:
            break
        full_end = t0 + burst_dt
        is_complete = full_end <= duration_s + 1e-12
        t1 = min(duration_s, full_end)
        if t1 - t0 > 1e-12:
            bursts.append((t0, t1, is_complete))
        k += 1
    return bursts


def _build_event_timeline(
    harvest_slices: Sequence[Tuple[float, float, float]],
    bursts: Sequence[Tuple[float, float, bool]],
    duration_s: float,
    win_start: float,
    win_end: float,
) -> List[Tuple[float, float, float, int]]:
    """Merge harvest slices, active-window boundaries, and load bursts into atomic segments."""
    pts = {0.0, duration_s, win_start, win_end}
    for t0, t1, _ in harvest_slices:
        pts.add(t0)
        pts.add(t1)
    for b0, b1, _ in bursts:
        pts.add(b0)
        pts.add(b1)
    grid = sorted(pts)

    h_idx = 0
    b_idx = 0
    segments: List[Tuple[float, float, float, int]] = []
    for a, b in zip(grid[:-1], grid[1:]):
        if b - a <= 1e-12:
            continue
        mid = 0.5 * (a + b)
        while h_idx < len(harvest_slices) and harvest_slices[h_idx][1] <= mid + 1e-12:
            h_idx += 1
        p_harv = (
            harvest_slices[h_idx][2]
            if h_idx < len(harvest_slices)
            and harvest_slices[h_idx][0] - 1e-12 <= mid < harvest_slices[h_idx][1]
            else 0.0
        )
        while b_idx < len(bursts) and bursts[b_idx][1] <= mid + 1e-12:
            b_idx += 1
        burst_id = (
            b_idx
            if b_idx < len(bursts) and bursts[b_idx][0] - 1e-12 <= mid < bursts[b_idx][1]
            else -1
        )
        segments.append((a, b, p_harv, burst_id))
    return segments


class _PulseLedgerState:
    """Mutable circuit accumulator strictly enforcing closed energy balance at every boundary."""

    def __init__(
        self,
        *,
        target: LoadTarget,
        buf: ElectricalBufferConfig,
        initial_buffer_soc: float,
        precharged_already_awake: bool,
        record_trace: bool,
    ) -> None:
        self.target = target
        self.buf = buf
        self.precharged_already_awake = precharged_already_awake
        self.e_max_j = buf.max_energy_j

        # Honor buffer v_min_cutoff_v alongside target.min_operating_voltage_v
        self.v_min_effective_v = max(target.min_operating_voltage_v, buf.v_min_cutoff_v)
        self.v_start_effective_v = max(target.startup_voltage_v, self.v_min_effective_v)

        self.e_min_j = 0.5 * buf.capacitance_f * (self.v_min_effective_v ** 2)
        self.e_startup_cost_j = target.startup_cost_mj / 1000.0
        self.e_start_thresh_j = max(
            0.5 * buf.capacitance_f * (self.v_start_effective_v ** 2),
            self.e_min_j + self.e_startup_cost_j,
        )

        self.e_init_j = initial_buffer_soc * self.e_max_j
        self.e_cap_j = self.e_init_j
        # Explicit precharged semantics:
        # - precharged_already_awake=True: starts awake if E_init >= E_start (and >= E_min).
        # - precharged_already_awake=False: starts asleep and pays startup_cost_j on first wake.
        self.is_on = (
            precharged_already_awake
            and self.e_cap_j >= self.e_start_thresh_j - 1e-12
            and self.e_start_thresh_j <= self.e_max_j + 1e-12
        )
        self.ever_booted = self.is_on
        self.cold_boots = 0
        self.startup_failures = 0
        self.brownout_count = 0
        self.current_limit_events = 0
        self.voltage_sag_events = 0

        self.harvested_j = 0.0
        self.load_delivered_j = 0.0
        self.startup_energy_j = 0.0
        self.regulator_loss_j = 0.0
        self.esr_loss_j = 0.0
        self.leakage_j = 0.0
        self.overflow_j = 0.0

        self.max_sag_v = 0.0
        v0 = math.sqrt(max(0.0, 2.0 * self.e_cap_j / buf.capacitance_f))
        self.min_active_v_term: Optional[float] = v0 if self.is_on else None
        self.peak_v_term = v0
        self.peak_current_ma = 0.0

        self.uptime_s = 0.0
        self.active_window_uptime_s = 0.0

        self.record_trace = record_trace
        self.trace_times: List[float] = []
        self.trace_harv_mw: List[float] = []
        self.trace_load_mw: List[float] = []
        self.trace_voc: List[float] = []
        self.trace_vterm: List[float] = []
        self.trace_soc: List[float] = []
        self.missed_times: List[float] = []
        self.interrupted_times: List[float] = []

    def check_conservation(self, label: str) -> None:
        lhs = self.e_init_j + self.harvested_j
        rhs = (
            self.e_cap_j
            + self.load_delivered_j
            + self.startup_energy_j
            + self.regulator_loss_j
            + self.esr_loss_j
            + self.leakage_j
            + self.overflow_j
        )
        if abs(lhs - rhs) > 1e-10:
            raise EnergyConservationError(
                f"Pulse conservation mismatch at {label}: lhs={lhs:.12g} J vs rhs={rhs:.12g} J"
            )

    def _record(
        self,
        t_s: float,
        p_harv_mw: float,
        p_load_mw: float,
        v_oc: float,
        v_term: float,
    ) -> None:
        if not self.record_trace:
            return
        self.trace_times.append(t_s)
        self.trace_harv_mw.append(p_harv_mw)
        self.trace_load_mw.append(p_load_mw)
        self.trace_voc.append(v_oc)
        self.trace_vterm.append(v_term)
        self.trace_soc.append(self.e_cap_j / self.e_max_j)

    def _apply_off_harvest_leak(self, dt: float, p_harv_w: float, p_leak_w: float) -> None:
        if dt <= 0.0:
            return
        e_in = p_harv_w * dt
        self.harvested_j += e_in
        self.e_cap_j += e_in
        if self.e_cap_j > self.e_max_j:
            self.overflow_j += self.e_cap_j - self.e_max_j
            self.e_cap_j = self.e_max_j
        leak = min(self.e_cap_j, p_leak_w * dt)
        self.e_cap_j -= leak
        self.leakage_j += leak

    def _try_wake(self) -> bool:
        """Attempt cold boot if capacitor exceeds startup threshold and stays >= e_min_j."""
        if self.is_on:
            return True
        if (
            self.e_start_thresh_j <= self.e_max_j + 1e-12
            and self.e_cap_j >= self.e_start_thresh_j - 1e-12
            and (self.e_cap_j - self.e_startup_cost_j) >= self.e_min_j - 1e-12
        ):
            self.e_cap_j = max(0.0, self.e_cap_j - self.e_startup_cost_j)
            self.startup_energy_j += self.e_startup_cost_j
            self.is_on = True
            self.ever_booted = True
            self.cold_boots += 1
            return True
        return False

    def step_idle_or_off(
        self,
        t0: float,
        t1: float,
        p_harv_mw: float,
        in_active_window: bool,
    ) -> None:
        """Advance state over a non-burst interval [t0, t1)."""
        dt = t1 - t0
        if dt <= 0.0:
            return
        p_harv_w = p_harv_mw * 1e-3
        p_leak_w = self.buf.leakage_power_mw * 1e-3
        p_idle_w = self.target.idle_power_mw * 1e-3

        if not self.is_on:
            net_charge_w = p_harv_w - p_leak_w
            if (
                net_charge_w > 0.0
                and self.e_start_thresh_j <= self.e_max_j + 1e-12
                and self.e_cap_j < self.e_start_thresh_j
            ):
                dt_to_wake = (self.e_start_thresh_j - self.e_cap_j) / net_charge_w
                if 1e-9 < dt_to_wake < dt - 1e-9:
                    self._apply_off_harvest_leak(dt_to_wake, p_harv_w, p_leak_w)
                    self._try_wake()
                    t_mid = t0 + dt_to_wake
                    rem = dt - dt_to_wake
                    if self.is_on:
                        self.step_idle_or_off(t_mid, t1, p_harv_mw, in_active_window)
                    else:
                        self._apply_off_harvest_leak(rem, p_harv_w, p_leak_w)
                        self._try_wake()
                        v_oc = math.sqrt(max(0.0, 2.0 * self.e_cap_j / self.buf.capacitance_f))
                        self.peak_v_term = max(self.peak_v_term, v_oc)
                        self._record(t1, p_harv_mw, 0.0, v_oc, v_oc)
                    return

            self._apply_off_harvest_leak(dt, p_harv_w, p_leak_w)
            self._try_wake()
            v_oc = math.sqrt(max(0.0, 2.0 * self.e_cap_j / self.buf.capacitance_f))
            if self.is_on:
                self.min_active_v_term = (
                    v_oc if self.min_active_v_term is None else min(self.min_active_v_term, v_oc)
                )
            self.peak_v_term = max(self.peak_v_term, v_oc)
            self._record(t1, p_harv_mw, 0.0, v_oc, v_oc)
            return

        if p_idle_w <= 0.0:
            self._apply_off_harvest_leak(dt, p_harv_w, p_leak_w)
            v_oc = math.sqrt(max(0.0, 2.0 * self.e_cap_j / self.buf.capacitance_f))
            if v_oc < self.v_min_effective_v - 1e-12:
                self.is_on = False
                self.brownout_count += 1
                self.voltage_sag_events += 1
            else:
                self.uptime_s += dt
                if in_active_window:
                    self.active_window_uptime_s += dt
                self.min_active_v_term = (
                    v_oc if self.min_active_v_term is None else min(self.min_active_v_term, v_oc)
                )
            self.peak_v_term = max(self.peak_v_term, v_oc)
            self._record(
                t1, p_harv_mw, 0.0 if not self.is_on else self.target.idle_power_mw, v_oc, v_oc
            )
            return

        n_sub = max(1, min(16, int(math.ceil(dt / 0.25))))
        sub_dt = dt / n_sub
        for s_idx in range(n_sub):
            st_end = t0 + (s_idx + 1) * sub_dt
            if not self.is_on:
                self._apply_off_harvest_leak(sub_dt, p_harv_w, p_leak_w)
                self._try_wake()
                continue
            pt = _solve_electrical_point(
                self.e_cap_j, p_idle_w, self.buf, self.v_min_effective_v
            )
            if not pt.feasible:
                self.is_on = False
                self.brownout_count += 1
                if pt.reason == "current_limit":
                    self.current_limit_events += 1
                else:
                    self.voltage_sag_events += 1
                self._apply_off_harvest_leak(sub_dt, p_harv_w, p_leak_w)
                continue

            e_load = p_idle_w * sub_dt
            e_reg = pt.reg_loss_w * sub_dt
            e_esr = pt.esr_loss_w * sub_dt
            e_leak_proj = p_leak_w * sub_dt
            e_in = p_harv_w * sub_dt
            e_total_out = e_load + e_reg + e_esr + e_leak_proj
            e_after_raw = self.e_cap_j + e_in - e_total_out
            e_proj = min(self.e_max_j, max(0.0, e_after_raw))
            pt_end = _solve_electrical_point(
                e_proj, p_idle_w, self.buf, self.v_min_effective_v
            )

            if e_after_raw < self.e_min_j - 1e-12 or not pt_end.feasible:
                self.is_on = False
                self.brownout_count += 1
                if not pt_end.feasible and pt_end.reason == "current_limit":
                    self.current_limit_events += 1
                else:
                    self.voltage_sag_events += 1
                self._apply_off_harvest_leak(sub_dt, p_harv_w, p_leak_w)
                continue

            self.harvested_j += e_in
            self.load_delivered_j += e_load
            self.regulator_loss_j += e_reg
            self.esr_loss_j += e_esr
            self.e_cap_j += e_in - (e_load + e_reg + e_esr)
            if self.e_cap_j > self.e_max_j:
                self.overflow_j += self.e_cap_j - self.e_max_j
                self.e_cap_j = self.e_max_j
            leak = min(self.e_cap_j, e_leak_proj)
            self.e_cap_j -= leak
            self.leakage_j += leak

            self.uptime_s += sub_dt
            if in_active_window:
                self.active_window_uptime_s += sub_dt
            self.max_sag_v = max(self.max_sag_v, pt.sag_v, pt_end.sag_v)
            low_v = min(pt.v_term_v, pt_end.v_term_v)
            self.min_active_v_term = (
                low_v if self.min_active_v_term is None else min(self.min_active_v_term, low_v)
            )
            self.peak_v_term = max(self.peak_v_term, pt.v_term_v, pt_end.v_term_v)
            self.peak_current_ma = max(
                self.peak_current_ma, pt.current_a * 1000.0, pt_end.current_a * 1000.0
            )
            if s_idx == n_sub - 1:
                v_oc = math.sqrt(max(0.0, 2.0 * self.e_cap_j / self.buf.capacitance_f))
                self._record(st_end, p_harv_mw, self.target.idle_power_mw, v_oc, pt_end.v_term_v)

    def step_burst_segment(
        self,
        t0: float,
        t1: float,
        p_harv_mw: float,
        in_active_window: bool,
        burst_already_failed: bool,
        substep_max_s: Optional[float] = None,
    ) -> Tuple[bool, float, float, bool, bool]:
        """Integrate an active burst slice `[t0, t1)`.

        Returns `(completed_cleanly, observed_dt_s, delivered_j, failed_now, cold_miss)`.
        """
        dt = t1 - t0
        if dt <= 0.0:
            return True, 0.0, 0.0, False, False
        p_harv_w = p_harv_mw * 1e-3
        p_leak_w = self.buf.leakage_power_mw * 1e-3
        p_act_w = self.target.active_power_mw * 1e-3

        if burst_already_failed:
            self._apply_off_harvest_leak(dt, p_harv_w, p_leak_w)
            v_oc = math.sqrt(max(0.0, 2.0 * self.e_cap_j / self.buf.capacitance_f))
            self._record(t1, p_harv_mw, 0.0, v_oc, v_oc)
            return False, 0.0, 0.0, False, False

        effective_substep = (
            substep_max_s
            if substep_max_s is not None
            else max(0.0005, min(0.025, dt / 8.0))
        )
        n_sub = max(1, min(64, int(math.ceil(dt / effective_substep))))
        sub_dt = dt / n_sub
        observed_dt = 0.0
        delivered_j = 0.0

        for s_idx in range(n_sub):
            st_end = t0 + (s_idx + 1) * sub_dt
            if not self.is_on:
                was_ever_booted = self.ever_booted
                if not self._try_wake():
                    self.startup_failures += 1
                    rem_dt = (n_sub - s_idx) * sub_dt
                    self._apply_off_harvest_leak(rem_dt, p_harv_w, p_leak_w)
                    v_oc = math.sqrt(max(0.0, 2.0 * self.e_cap_j / self.buf.capacitance_f))
                    self._record(t1, p_harv_mw, 0.0, v_oc, v_oc)
                    return False, observed_dt, delivered_j, True, (not was_ever_booted)

            pt = _solve_electrical_point(
                self.e_cap_j, p_act_w, self.buf, self.v_min_effective_v
            )
            if not pt.feasible:
                self.is_on = False
                self.brownout_count += 1
                if pt.reason == "current_limit":
                    self.current_limit_events += 1
                else:
                    self.voltage_sag_events += 1
                rem_dt = (n_sub - s_idx) * sub_dt
                self._apply_off_harvest_leak(rem_dt, p_harv_w, p_leak_w)
                self.min_active_v_term = (
                    pt.v_term_v
                    if self.min_active_v_term is None
                    else min(self.min_active_v_term, pt.v_term_v)
                )
                self._record(
                    t1,
                    p_harv_mw,
                    0.0,
                    math.sqrt(max(0.0, 2.0 * self.e_cap_j / self.buf.capacitance_f)),
                    pt.v_term_v,
                )
                return False, observed_dt, delivered_j, True, False

            e_load = p_act_w * sub_dt
            e_reg = pt.reg_loss_w * sub_dt
            e_esr = pt.esr_loss_w * sub_dt
            e_leak_proj = p_leak_w * sub_dt
            e_in = p_harv_w * sub_dt
            e_total_out = e_load + e_reg + e_esr + e_leak_proj

            # Project end-of-substep energy INCLUDING leakage and all electrical losses
            e_after_raw = self.e_cap_j + e_in - e_total_out
            e_proj = min(self.e_max_j, max(0.0, e_after_raw))
            pt_end = _solve_electrical_point(
                e_proj, p_act_w, self.buf, self.v_min_effective_v
            )
            if e_after_raw < self.e_min_j - 1e-12 or not pt_end.feasible:
                self.is_on = False
                self.brownout_count += 1
                if not pt_end.feasible and pt_end.reason == "current_limit":
                    self.current_limit_events += 1
                else:
                    self.voltage_sag_events += 1
                rem_dt = (n_sub - s_idx) * sub_dt
                self._apply_off_harvest_leak(rem_dt, p_harv_w, p_leak_w)
                self.min_active_v_term = (
                    pt_end.v_term_v
                    if self.min_active_v_term is None
                    else min(self.min_active_v_term, pt_end.v_term_v)
                )
                self._record(
                    t1,
                    p_harv_mw,
                    0.0,
                    math.sqrt(max(0.0, 2.0 * self.e_cap_j / self.buf.capacitance_f)),
                    pt_end.v_term_v,
                )
                return False, observed_dt, delivered_j, True, False

            # Substep succeeded
            observed_dt += sub_dt
            delivered_j += e_load
            self.harvested_j += e_in
            self.load_delivered_j += e_load
            self.regulator_loss_j += e_reg
            self.esr_loss_j += e_esr
            self.e_cap_j += e_in - (e_load + e_reg + e_esr)
            if self.e_cap_j > self.e_max_j:
                self.overflow_j += self.e_cap_j - self.e_max_j
                self.e_cap_j = self.e_max_j
            leak = min(self.e_cap_j, e_leak_proj)
            self.e_cap_j -= leak
            self.leakage_j += leak

            self.uptime_s += sub_dt
            if in_active_window:
                self.active_window_uptime_s += sub_dt
            self.max_sag_v = max(self.max_sag_v, pt.sag_v, pt_end.sag_v)
            low_v = min(pt.v_term_v, pt_end.v_term_v)
            self.min_active_v_term = (
                low_v if self.min_active_v_term is None else min(self.min_active_v_term, low_v)
            )
            self.peak_v_term = max(self.peak_v_term, pt.v_term_v, pt_end.v_term_v)
            self.peak_current_ma = max(
                self.peak_current_ma, pt.current_a * 1000.0, pt_end.current_a * 1000.0
            )
            if s_idx == 0 or s_idx == n_sub - 1:
                v_oc = math.sqrt(max(0.0, 2.0 * self.e_cap_j / self.buf.capacitance_f))
                self._record(st_end, p_harv_mw, self.target.active_power_mw, v_oc, pt_end.v_term_v)

        return True, observed_dt, delivered_j, False, False


def _classify_and_finalize(
    *,
    state: _PulseLedgerState,
    solver_mode: Literal["event_driven", "fixed_grid"],
    duration_s: float,
    active_window_s: float,
    win_start: float,
    win_end: float,
    bursts: Sequence[Tuple[float, float, bool]],
    burst_failed: Sequence[bool],
    burst_observed_s: Sequence[float],
    burst_delivered_j: Sequence[float],
    burst_cold_miss: Sequence[bool],
) -> PulseResolvedReport:
    """Strictly verify observed coverage & energy per burst and compute bounded rates."""
    total_scheduled = len(bursts)
    complete_scheduled = 0
    successful_bursts = 0
    partial_end_bursts = 0
    missed_bursts = 0
    cold_start_missed_bursts = 0
    operational_missed_bursts = 0
    interrupted_bursts = 0

    active_win_scheduled = 0
    active_win_successful = 0
    active_win_op_missed = 0
    active_win_cold_missed = 0
    active_win_interrupted = 0
    active_win_partial = 0

    p_act_w = state.target.active_power_mw * 1e-3

    for idx, (b0, b1, is_complete) in enumerate(bursts):
        expected_len = b1 - b0
        expected_e_j = p_act_w * expected_len
        if is_complete:
            complete_scheduled += 1

        covered_full = (
            is_complete
            and (not burst_failed[idx])
            and (burst_observed_s[idx] >= expected_len - 1e-10)
            and (p_act_w == 0.0 or burst_delivered_j[idx] >= expected_e_j - 1e-10)
        )

        # Burst belongs to active window if its full scheduled interval lies inside [win_start, win_end]
        # (or starts inside [win_start, win_end), in which case straddling win_end is partial).
        starts_in_win = (win_start - 1e-12 <= b0 < win_end - 1e-12) and (active_window_s > 0.0)
        inside_win = starts_in_win and (b1 <= win_end + 1e-12) and is_complete

        if covered_full and (not starts_in_win or inside_win):
            outcome = "successful"
            successful_bursts += 1
        elif not is_complete or (starts_in_win and not inside_win):
            outcome = "partial_end"
            partial_end_bursts += 1
        elif burst_observed_s[idx] > 1e-12:
            outcome = "interrupted"
            interrupted_bursts += 1
        else:
            outcome = "missed"
            missed_bursts += 1
            if burst_cold_miss[idx]:
                cold_start_missed_bursts += 1
            else:
                operational_missed_bursts += 1

        if starts_in_win:
            active_win_scheduled += 1
            if outcome == "successful":
                active_win_successful += 1
            elif outcome == "partial_end":
                active_win_partial += 1
            elif outcome == "interrupted":
                active_win_interrupted += 1
            else:
                if burst_cold_miss[idx]:
                    active_win_cold_missed += 1
                else:
                    active_win_op_missed += 1

    if total_scheduled != successful_bursts + partial_end_bursts + missed_bursts + interrupted_bursts:
        raise EnergyConservationError("Burst accounting partition mismatch")

    state.check_conservation("final")

    burst_rate: Optional[float] = (
        successful_bursts / total_scheduled if total_scheduled > 0 else None
    )
    win_burst_rate: Optional[float] = (
        active_win_successful / active_win_scheduled if active_win_scheduled > 0 else None
    )
    if burst_rate is not None and not (0.0 <= burst_rate <= 1.0):
        raise EnergyConservationError(f"burst_success_rate out of [0,1]: {burst_rate}")
    if win_burst_rate is not None and not (0.0 <= win_burst_rate <= 1.0):
        raise EnergyConservationError(f"active_window_burst_success_rate out of [0,1]: {win_burst_rate}")

    uptime_frac = state.uptime_s / duration_s
    win_uptime_frac: Optional[float] = (
        state.active_window_uptime_s / active_window_s if active_window_s > 0.0 else None
    )

    if (
        win_burst_rate is None
        or active_win_scheduled == 0
        or active_win_successful == 0
        or win_burst_rate < 0.05
    ):
        classification: PulseQualificationClass = "INSUFFICIENT"
        note = "Buffer could not satisfy startup voltage, cutoff, current limit, or burst energy."
    elif (
        active_win_successful == active_win_scheduled
        and active_win_op_missed == 0
        and active_win_cold_missed == 0
        and active_win_interrupted == 0
        and active_win_partial == 0
        and state.brownout_count == 0
    ):
        classification = "QUALIFIED"
        note = "All active-window bursts succeeded without warmup misses, interruptions, or brownouts."
    elif (
        active_win_cold_missed > 0
        and active_win_partial == 0
        and active_win_op_missed == 0
        and active_win_interrupted == 0
        and state.brownout_count == 0
        and win_burst_rate >= 0.90
    ):
        classification = "QUALIFIED_WITH_WARMUP"
        note = (
            f"Passed after cold-start warmup ({active_win_successful}/{active_win_scheduled} active-window "
            f"bursts succeeded; {active_win_cold_missed} warmup miss(es), 0 operational failures)."
        )
    elif (
        active_win_partial > 0
        and active_win_cold_missed == 0
        and active_win_op_missed == 0
        and active_win_interrupted == 0
        and state.brownout_count == 0
    ):
        classification = "PARTIAL_WINDOW"
        note = (
            f"All {active_win_successful} complete active-window bursts succeeded with zero electrical misses; "
            f"{active_win_partial} burst(s) truncated at window/session boundary."
        )
    else:
        classification = "DEGRADED"
        note = (
            f"Degraded burst delivery: {active_win_successful}/{active_win_scheduled} active-window succeeded "
            f"(cold_miss={active_win_cold_missed}, op_miss={active_win_op_missed}, "
            f"int={active_win_interrupted}, partial={active_win_partial})."
        )

    final_v = math.sqrt(max(0.0, 2.0 * state.e_cap_j / state.buf.capacitance_f))
    return PulseResolvedReport(
        target_name=state.target.name,
        rail=state.target.rail,
        solver_mode=solver_mode,
        duration_s=duration_s,
        active_window_s=active_window_s,
        buffer_capacitance_f=state.buf.capacitance_f,
        buffer_esr_ohm=state.buf.esr_ohm,
        max_discharge_current_ma=state.buf.max_discharge_current_ma,
        regulator_efficiency=state.buf.regulator_efficiency,
        active_power_mw=state.target.active_power_mw,
        idle_power_mw=state.target.idle_power_mw,
        burst_duration_s=state.target.resolved_burst_duration_s,
        repetition_interval_s=state.target.resolved_repetition_interval_s,
        total_scheduled_bursts=total_scheduled,
        complete_scheduled_bursts=complete_scheduled,
        active_window_scheduled_bursts=active_win_scheduled,
        active_window_successful_bursts=active_win_successful,
        successful_bursts=successful_bursts,
        partial_end_bursts=partial_end_bursts,
        missed_bursts=missed_bursts,
        cold_start_missed_bursts=cold_start_missed_bursts,
        operational_missed_bursts=operational_missed_bursts,
        interrupted_bursts=interrupted_bursts,
        burst_success_rate=burst_rate,
        active_window_burst_success_rate=win_burst_rate,
        startup_failures=state.startup_failures,
        cold_boots=state.cold_boots,
        brownout_count=state.brownout_count,
        current_limit_events=state.current_limit_events,
        voltage_sag_events=state.voltage_sag_events,
        max_voltage_sag_v=state.max_sag_v,
        min_terminal_voltage_v=(
            state.min_active_v_term if state.min_active_v_term is not None else final_v
        ),
        peak_terminal_voltage_v=state.peak_v_term,
        peak_discharge_current_ma=state.peak_current_ma,
        initial_buffer_energy_mj=state.e_init_j * 1000.0,
        final_buffer_energy_mj=state.e_cap_j * 1000.0,
        total_harvested_to_buffer_mj=state.harvested_j * 1000.0,
        load_delivered_mj=state.load_delivered_j * 1000.0,
        startup_energy_mj=state.startup_energy_j * 1000.0,
        regulator_loss_mj=state.regulator_loss_j * 1000.0,
        esr_loss_mj=state.esr_loss_j * 1000.0,
        leakage_mj=state.leakage_j * 1000.0,
        overflow_mj=state.overflow_j * 1000.0,
        final_voltage_v=final_v,
        final_soc=state.e_cap_j / state.e_max_j,
        uptime_fraction=uptime_frac,
        active_window_uptime_fraction=win_uptime_frac,
        classification=classification,
        precharged_already_awake=state.precharged_already_awake,
        notes=note,
    )


def simulate_pulse_resolved_events(
    *,
    target: LoadTarget,
    duration_s: float,
    harvest_events: Sequence[HarvestPulseEvent],
    buffer_config: Optional[ElectricalBufferConfig] = None,
    initial_buffer_soc: float = 0.0,
    precharged_already_awake: bool = True,
    active_window_s_range: Optional[Tuple[float, float]] = None,
    record_trace: bool = False,
) -> Tuple[PulseResolvedReport, Optional[PulseTraceData]]:
    """Run exact event-driven electrical burst qualification over [0, duration_s)."""
    win_start, win_end = _validate_simulation_inputs(
        duration_s=duration_s,
        initial_buffer_soc=initial_buffer_soc,
        active_window_s_range=active_window_s_range,
    )
    active_window_s = win_end - win_start
    buf = buffer_config or default_buffer_for_rail(target.rail)

    harvest_slices = _harvest_power_at_slices(harvest_events, duration_s)
    bursts = _schedule_load_bursts(target, duration_s)
    segments = _build_event_timeline(harvest_slices, bursts, duration_s, win_start, win_end)

    state = _PulseLedgerState(
        target=target,
        buf=buf,
        initial_buffer_soc=initial_buffer_soc,
        precharged_already_awake=precharged_already_awake,
        record_trace=record_trace,
    )
    if record_trace:
        v0 = math.sqrt(max(0.0, 2.0 * state.e_cap_j / buf.capacitance_f))
        state._record(0.0, 0.0, 0.0, v0, v0)

    total_bursts = len(bursts)
    burst_failed = [False] * total_bursts
    burst_observed_s = [0.0] * total_bursts
    burst_delivered_j = [0.0] * total_bursts
    burst_cold_miss = [False] * total_bursts

    for t0, t1, p_harv_mw, burst_id in segments:
        mid = 0.5 * (t0 + t1)
        in_win = win_start <= mid < win_end
        if burst_id < 0:
            state.step_idle_or_off(t0, t1, p_harv_mw, in_win)
        else:
            ok, obs_dt, deliv_j, failed_now, cold_miss = state.step_burst_segment(
                t0,
                t1,
                p_harv_mw,
                in_win,
                burst_already_failed=burst_failed[burst_id],
            )
            burst_observed_s[burst_id] += obs_dt
            burst_delivered_j[burst_id] += deliv_j
            if failed_now or not ok:
                burst_failed[burst_id] = True
                if cold_miss:
                    burst_cold_miss[burst_id] = True
                if failed_now:
                    b_start = bursts[burst_id][0]
                    if burst_observed_s[burst_id] > 1e-12:
                        state.interrupted_times.append(t0)
                    else:
                        state.missed_times.append(b_start)
        state.check_conservation(f"segment({t0:.6f},{t1:.6f})")

    report = _classify_and_finalize(
        state=state,
        solver_mode="event_driven",
        duration_s=duration_s,
        active_window_s=active_window_s,
        win_start=win_start,
        win_end=win_end,
        bursts=bursts,
        burst_failed=burst_failed,
        burst_observed_s=burst_observed_s,
        burst_delivered_j=burst_delivered_j,
        burst_cold_miss=burst_cold_miss,
    )
    trace = (
        PulseTraceData(
            times_s=state.trace_times,
            harvest_power_mw=state.trace_harv_mw,
            load_demand_mw=state.trace_load_mw,
            v_oc_v=state.trace_voc,
            v_term_v=state.trace_vterm,
            soc=state.trace_soc,
            missed_burst_times_s=state.missed_times,
            interrupted_burst_times_s=state.interrupted_times,
        )
        if record_trace
        else None
    )
    return report, trace


def simulate_pulse_resolved_grid(
    *,
    target: LoadTarget,
    duration_s: float,
    dt_s: float,
    harvest_events: Sequence[HarvestPulseEvent],
    buffer_config: Optional[ElectricalBufferConfig] = None,
    initial_buffer_soc: float = 0.0,
    precharged_already_awake: bool = True,
    active_window_s_range: Optional[Tuple[float, float]] = None,
    require_fine_resolution: bool = False,
) -> PulseResolvedReport:
    """Fixed time-grid (`dt_s`) discretization cross-check sharing `_PulseLedgerState`.

    Note: This solver is a numerical discretization cross-check against `simulate_pulse_resolved_events`,
    NOT a fully independent physics implementation (for independent validation, see `reference_solver.py`).

    Splits each grid cell `[t0, t1)` across harvest slice, burst, and active-window boundaries so
    within-cell future harvest can never satisfy earlier bursts, and requires full observed burst coverage
    and delivered active energy before declaring success.
    """
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError(f"dt_s must be positive and finite, got {dt_s}")
    win_start, win_end = _validate_simulation_inputs(
        duration_s=duration_s,
        initial_buffer_soc=initial_buffer_soc,
        active_window_s_range=active_window_s_range,
    )
    n_steps = int(round(duration_s / dt_s))
    if n_steps < 1 or abs(n_steps * dt_s - duration_s) > 1e-9:
        raise ValueError(f"duration_s ({duration_s}) must be an integer multiple of dt_s ({dt_s})")

    burst_dt = target.resolved_burst_duration_s
    if require_fine_resolution:
        if burst_dt > 0.0 and dt_s > burst_dt + 1e-12:
            raise ValueError(
                f"Grid step dt_s ({dt_s} s) exceeds burst_duration_s ({burst_dt} s); "
                "cannot resolve burst edges on coarse grid."
            )
        for ev in harvest_events:
            ev_dt = min(duration_s, ev.end_s) - max(0.0, ev.start_s)
            if ev_dt > 1e-12 and dt_s > ev_dt + 1e-12:
                raise ValueError(
                    f"Grid step dt_s ({dt_s} s) exceeds harvest pulse duration ({ev_dt} s); "
                    "cannot resolve harvest edges at grid resolution."
                )

    active_window_s = win_end - win_start
    buf = buffer_config or default_buffer_for_rail(target.rail)
    harvest_slices = _harvest_power_at_slices(harvest_events, duration_s)
    bursts = _schedule_load_bursts(target, duration_s)
    total_bursts = len(bursts)

    burst_failed = [False] * total_bursts
    burst_observed_s = [0.0] * total_bursts
    burst_delivered_j = [0.0] * total_bursts
    burst_cold_miss = [False] * total_bursts

    state = _PulseLedgerState(
        target=target,
        buf=buf,
        initial_buffer_soc=initial_buffer_soc,
        precharged_already_awake=precharged_already_awake,
        record_trace=False,
    )

    h_ptr = 0
    b_ptr = 0

    for step in range(n_steps):
        t0 = step * dt_s
        t1 = (step + 1) * dt_s

        # Split [t0, t1) across overlapping window bounds, bursts, AND causal harvest slices
        while h_ptr < len(harvest_slices) and harvest_slices[h_ptr][1] <= t0 + 1e-12:
            h_ptr += 1
        while b_ptr < total_bursts and bursts[b_ptr][1] <= t0 + 1e-12:
            b_ptr += 1

        step_pts = {t0, t1}
        if t0 < win_start < t1:
            step_pts.add(win_start)
        if t0 < win_end < t1:
            step_pts.add(win_end)

        overlapping_slices: List[Tuple[float, float, float]] = []
        for j in range(h_ptr, len(harvest_slices)):
            h0, h1, hp_mw = harvest_slices[j]
            if h0 >= t1 - 1e-12:
                break
            if h1 > t0 + 1e-12:
                overlapping_slices.append((h0, h1, hp_mw))
                step_pts.add(max(t0, h0))
                step_pts.add(min(t1, h1))

        overlapping_bursts: List[int] = []
        for k in range(b_ptr, total_bursts):
            b0, b1, _ = bursts[k]
            if b0 >= t1 - 1e-12:
                break
            if b1 > t0 + 1e-12:
                overlapping_bursts.append(k)
                step_pts.add(max(t0, b0))
                step_pts.add(min(t1, b1))

        sorted_sub = sorted(step_pts)
        for a, b in zip(sorted_sub[:-1], sorted_sub[1:]):
            if b - a <= 1e-12:
                continue
            mid = 0.5 * (a + b)
            in_win = (win_start <= mid < win_end) and (active_window_s > 0.0)

            p_harv_mw = 0.0
            best_h_ov = 0.0
            for h0, h1, hp_mw in overlapping_slices:
                ov = min(b, h1) - max(a, h0)
                if ov > best_h_ov:
                    best_h_ov = ov
                    p_harv_mw = hp_mw

            active_bid = -1
            best_b_ov = 0.0
            for k in overlapping_bursts:
                b0, b1, _ = bursts[k]
                ov = min(b, b1) - max(a, b0)
                if ov > best_b_ov:
                    best_b_ov = ov
                    active_bid = k

            if active_bid < 0:
                state.step_idle_or_off(a, b, p_harv_mw, in_win)
            else:
                ok, obs_dt, deliv_j, failed_now, cold_miss = state.step_burst_segment(
                    a,
                    b,
                    p_harv_mw,
                    in_win,
                    burst_already_failed=burst_failed[active_bid],
                    substep_max_s=dt_s,
                )
                burst_observed_s[active_bid] += obs_dt
                burst_delivered_j[active_bid] += deliv_j
                if failed_now or not ok:
                    burst_failed[active_bid] = True
                    if cold_miss:
                        burst_cold_miss[active_bid] = True

        state.check_conservation(f"grid_step({step})")

    return _classify_and_finalize(
        state=state,
        solver_mode="fixed_grid",
        duration_s=duration_s,
        active_window_s=active_window_s,
        win_start=win_start,
        win_end=win_end,
        bursts=bursts,
        burst_failed=burst_failed,
        burst_observed_s=burst_observed_s,
        burst_delivered_j=burst_delivered_j,
        burst_cold_miss=burst_cold_miss,
    )


def export_pulse_results_csv(
    reports: Sequence[PulseResolvedReport],
    output_path: str | Path,
) -> Path:
    """Export pulse-resolved qualification summary metrics to CSV."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "target_name",
        "rail",
        "solver_mode",
        "duration_s",
        "active_window_s",
        "active_power_mw",
        "idle_power_mw",
        "burst_duration_s",
        "repetition_interval_s",
        "total_scheduled_bursts",
        "complete_scheduled_bursts",
        "active_window_scheduled_bursts",
        "active_window_successful_bursts",
        "successful_bursts",
        "partial_end_bursts",
        "missed_bursts",
        "cold_start_missed_bursts",
        "operational_missed_bursts",
        "interrupted_bursts",
        "burst_success_rate",
        "active_window_burst_success_rate",
        "startup_failures",
        "cold_boots",
        "brownout_count",
        "current_limit_events",
        "voltage_sag_events",
        "max_voltage_sag_v",
        "min_terminal_voltage_v",
        "peak_discharge_current_ma",
        "load_delivered_mj",
        "startup_energy_mj",
        "regulator_loss_mj",
        "esr_loss_mj",
        "leakage_mj",
        "overflow_mj",
        "final_buffer_energy_mj",
        "final_voltage_v",
        "final_soc",
        "classification",
    ]
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for rep in reports:
            writer.writerow({k: getattr(rep, k) for k in fields})
    return out


def export_pulse_trace_csv(
    trace: PulseTraceData,
    output_path: str | Path,
) -> Path:
    """Export event-resolved waveform trace (harvest, demand, V_oc, V_term, SoC) to CSV."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["time_s", "harvest_power_mw", "load_demand_mw", "v_oc_v", "v_term_v", "soc"])
        for t, h, d, voc, vterm, soc in zip(
            trace.times_s,
            trace.harvest_power_mw,
            trace.load_demand_mw,
            trace.v_oc_v,
            trace.v_term_v,
            trace.soc,
        ):
            writer.writerow([f"{t:.6f}", f"{h:.6f}", f"{d:.6f}", f"{voc:.6f}", f"{vterm:.6f}", f"{soc:.6f}"])
    return out
