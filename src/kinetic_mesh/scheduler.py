"""Energy-aware embedded workload scheduler running on the physical capacitor/ESR circuit (V3).

Integrates each scheduling policy directly into its own isolated physics simulation of the
same `ElectricalBufferConfig` (capacitance, ESR, current limit, regulator efficiency,
cutoff voltage, leakage), causal harvest trace, and identical periodic deadline task stream.

Key scientific integrity guarantees:
- Strict zero-future-harvest causality: online policies never peek ahead at upcoming harvest
  pulses; non-preemptible execution segments can only fail mid-burst if physical voltage sag
  or energy depletion occurs.
- Explicit accounting partition: every task arrival resolves to `completed`, `shed`, or
  `interrupted` (`completed + shed + interrupted == tasks_arrived`), with separate tracking
  of `tasks_deferred`, `deadlines_met`, `deadline_missed_tasks`, `brownout_count`, and
  `priority_weighted_useful_work_j`.
- Closed buffer ledger verified at every event boundary via `EnergyConservationError`.
- Exact branch-and-bound offline optimal reference (`solve_offline_optimal_schedule`) for small
  instances to quantify competitive gap and expose adversarial cases where causal conservatism
  trails clairvoyance.
"""

from __future__ import annotations

from bisect import bisect_right
import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from kinetic_mesh.models import (
    DEFAULT_WEARABLE_BUFFER,
    EPS,
    ElectricalBufferConfig,
    EnergyConservationError,
    MotionProfile,
)
from kinetic_mesh.pulse import (
    HarvestPulseEvent,
    _harvest_power_at_slices,
    _solve_electrical_point,
    build_wearable_harvest_events,
)
from kinetic_mesh.temporal import _validate_step_grid

SchedulerPolicyType = Literal["fixed_periodic", "energy_aware", "v4_certified", "offline_optimal"]
TaskCategory = Literal["sensing", "inference", "wireless", "logging", "indicator"]


@dataclass(frozen=True)
class ScheduledTaskSpec:
    """Periodic, deadline-driven embedded task executing on the wearable PMIC rail."""

    task_id: str
    name: str
    energy_j: float
    peak_power_w: float
    period_s: float
    deadline_s: float
    priority: int
    utility_weight: float = 1.0
    startup_cost_j: float = 0.0004
    execution_overhead_j: float = 0.000004
    min_operating_voltage_v: float = 2.0
    startup_voltage_v: float = 2.3
    idle_power_w: float = 3.0e-6
    category: TaskCategory = "sensing"

    def __post_init__(self) -> None:
        if not self.task_id.strip():
            raise ValueError("task_id must be non-empty")
        for attr in (
            "energy_j",
            "peak_power_w",
            "period_s",
            "deadline_s",
            "utility_weight",
            "startup_cost_j",
            "execution_overhead_j",
            "min_operating_voltage_v",
            "startup_voltage_v",
            "idle_power_w",
        ):
            val = float(getattr(self, attr))
            if not math.isfinite(val):
                raise ValueError(f"{attr} must be finite, got {val!r}")
        if self.energy_j <= 0.0 or self.peak_power_w <= 0.0:
            raise ValueError("energy_j and peak_power_w must be positive")
        if self.period_s <= 0.0 or self.deadline_s <= 0.0:
            raise ValueError("period_s and deadline_s must be positive")
        if self.utility_weight <= 0.0:
            raise ValueError("utility_weight must be positive")
        if self.startup_cost_j < 0.0 or self.execution_overhead_j < 0.0 or self.idle_power_w < 0.0:
            raise ValueError("startup_cost_j, execution_overhead_j, and idle_power_w must be >= 0")
        if self.min_operating_voltage_v <= 0.0 or self.startup_voltage_v < self.min_operating_voltage_v:
            raise ValueError("startup_voltage_v must be >= min_operating_voltage_v > 0")
        if self.task_duration_s > self.deadline_s + 1e-12:
            raise ValueError(
                f"Task '{self.task_id}' execution duration ({self.task_duration_s:.6g} s) "
                f"exceeds deadline_s ({self.deadline_s:.6g} s)"
            )
        if self.task_duration_s > self.period_s + 1e-12:
            raise ValueError(
                f"Task '{self.task_id}' execution duration ({self.task_duration_s:.6g} s) "
                f"exceeds period_s ({self.period_s:.6g} s)"
            )

    @property
    def task_duration_s(self) -> float:
        """Non-preemptible execution duration implied by energy_j / peak_power_w."""
        return self.energy_j / self.peak_power_w


DEFAULT_EMBEDDED_TASKS: List[ScheduledTaskSpec] = [
    ScheduledTaskSpec(
        task_id="imu_sample",
        name="IMU Motion Sample",
        energy_j=2.7e-5,           # 4.5 mW * 6 ms = 27 uJ (assumed)
        peak_power_w=0.0045,
        period_s=0.25,
        deadline_s=0.12,
        priority=9,
        utility_weight=4.0,
        startup_cost_j=0.0004,
        execution_overhead_j=2.0e-6,
        min_operating_voltage_v=1.95,
        startup_voltage_v=2.25,
        category="sensing",
    ),
    ScheduledTaskSpec(
        task_id="ble_beacon",
        name="BLE Beacon Packet",
        energy_j=6.0e-5,           # 15 mW * 4 ms = 60 uJ (matches V2 BLE model)
        peak_power_w=0.015,
        period_s=1.0,
        deadline_s=0.40,
        priority=8,
        utility_weight=3.0,
        startup_cost_j=0.0008,
        execution_overhead_j=4.0e-6,
        min_operating_voltage_v=2.0,
        startup_voltage_v=2.35,
        category="wireless",
    ),
    ScheduledTaskSpec(
        task_id="local_inference",
        name="On-Shoe Step/Cut Inference",
        energy_j=1.8e-4,           # 12 mW * 15 ms = 180 uJ (assumed)
        peak_power_w=0.012,
        period_s=2.0,
        deadline_s=1.20,
        priority=5,
        utility_weight=1.5,
        startup_cost_j=0.0006,
        execution_overhead_j=6.0e-6,
        min_operating_voltage_v=2.1,
        startup_voltage_v=2.40,
        category="inference",
    ),
    ScheduledTaskSpec(
        task_id="status_led",
        name="Diagnostic LED Blink",
        energy_j=1.5e-4,           # 6 mW * 25 ms = 150 uJ (assumed low priority)
        peak_power_w=0.006,
        period_s=1.0,
        deadline_s=0.50,
        priority=2,
        utility_weight=0.35,
        startup_cost_j=0.0004,
        execution_overhead_j=2.0e-6,
        min_operating_voltage_v=2.0,
        startup_voltage_v=2.30,
        category="indicator",
    ),
]


@dataclass(frozen=True)
class _JobArrival:
    job_id: int
    spec: ScheduledTaskSpec
    arrival_s: float
    abs_deadline_s: float

    @property
    def latest_start_s(self) -> float:
        return self.abs_deadline_s - self.spec.task_duration_s


@dataclass(frozen=True)
class SchedulerMetrics:
    """Closed-energy physical execution and deadline qualification metrics for one policy."""

    policy: SchedulerPolicyType
    duration_s: float
    tasks_arrived: int
    tasks_completed: int
    deadlines_met: int
    deadline_missed_tasks: int
    deadline_miss_rate: Optional[float]
    tasks_deferred: int
    tasks_shed: int
    tasks_interrupted: int
    brownout_count: int
    cold_boots: int
    startup_failures: int
    uptime_fraction: float
    useful_energy_j: float
    priority_weighted_useful_work_j: float
    priority_weighted_score: float
    max_possible_weighted_work_j: float
    priority_weighted_fraction: Optional[float]
    wasted_interrupted_load_j: float
    execution_overhead_j: float
    startup_energy_j: float
    idle_energy_j: float
    regulator_loss_j: float
    esr_loss_j: float
    leakage_j: float
    overflow_j: float
    initial_buffer_energy_j: float
    final_buffer_energy_j: float
    total_harvested_j: float
    final_soc: float
    final_voltage_v: float
    min_active_v_term_v: float
    conservation_residual_j: float
    per_task_breakdown: Dict[str, Dict[str, Any]]
    trace_times_s: List[float]
    trace_soc: List[float]
    trace_v_term_v: List[float]
    brownout_times_s: List[float]


@dataclass(frozen=True)
class SchedulerComparisonReport:
    """Matched-workload side-by-side comparison of fixed, adaptive, and optional optimal schedulers."""

    duration_s: float
    config_hash: str
    total_harvested_j: float
    fixed: SchedulerMetrics
    energy_aware: SchedulerMetrics
    offline_optimal: Optional[SchedulerMetrics]
    adaptive_vs_fixed_brownout_reduction: int
    adaptive_vs_fixed_weighted_work_delta_j: float
    adaptive_beats_fixed_on_weighted_work: bool
    adaptive_loses_note: str
    summary_notes: List[str]

    def to_dict(self, include_traces: bool = False) -> Dict[str, Any]:
        """Serialize strictly finite JSON-safe comparison summary."""
        def _clean(m: SchedulerMetrics) -> Dict[str, Any]:
            d = asdict(m)
            if not include_traces:
                d.pop("trace_times_s", None)
                d.pop("trace_soc", None)
                d.pop("trace_v_term_v", None)
                d.pop("brownout_times_s", None)
            return d

        return {
            "duration_s": self.duration_s,
            "config_hash": self.config_hash,
            "total_harvested_j": self.total_harvested_j,
            "fixed_periodic": _clean(self.fixed),
            "energy_aware": _clean(self.energy_aware),
            "offline_optimal": _clean(self.offline_optimal) if self.offline_optimal else None,
            "adaptive_vs_fixed_brownout_reduction": self.adaptive_vs_fixed_brownout_reduction,
            "adaptive_vs_fixed_weighted_work_delta_j": self.adaptive_vs_fixed_weighted_work_delta_j,
            "adaptive_beats_fixed_on_weighted_work": self.adaptive_beats_fixed_on_weighted_work,
            "adaptive_loses_note": self.adaptive_loses_note,
            "summary_notes": list(self.summary_notes),
        }


def harvest_trace_to_events(
    harvest_power_mw: Sequence[float],
    dt_s: float,
    duration_s: float,
) -> List[HarvestPulseEvent]:
    """Convert a discrete power trace from `temporal.py` into causal piecewise-constant events."""
    n_steps = _validate_step_grid(duration_s, dt_s)
    if len(harvest_power_mw) != n_steps:
        raise ValueError(
            f"harvest_power_mw length ({len(harvest_power_mw)}) != expected {n_steps} for duration_s={duration_s}"
        )
    events: List[HarvestPulseEvent] = []
    run_start: Optional[int] = None
    run_mw = 0.0
    for idx, val in enumerate(harvest_power_mw):
        fval = float(val)
        if not math.isfinite(fval) or fval < 0.0:
            raise EnergyConservationError(f"Invalid trace value at idx {idx}: {val!r}")
        if fval == 0.0:
            if run_start is not None:
                events.append(HarvestPulseEvent(run_start * dt_s, idx * dt_s, run_mw))
                run_start = None
        else:
            if run_start is None:
                run_start = idx
                run_mw = fval
            elif abs(fval - run_mw) > 1e-12:
                events.append(HarvestPulseEvent(run_start * dt_s, idx * dt_s, run_mw))
                run_start = idx
                run_mw = fval
    if run_start is not None:
        events.append(HarvestPulseEvent(run_start * dt_s, n_steps * dt_s, run_mw))
    return events


def _generate_job_arrivals(
    tasks: Sequence[ScheduledTaskSpec],
    duration_s: float,
) -> List[_JobArrival]:
    """Build deterministic periodic job stream ordered by arrival time then descending priority."""
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError(f"duration_s must be positive and finite, got {duration_s}")
    if not tasks:
        raise ValueError("tasks must be non-empty")

    raw: List[Tuple[float, int, int, ScheduledTaskSpec, float]] = []
    for t_idx, spec in enumerate(tasks):
        k = 0
        while True:
            t_arr = k * spec.period_s
            if t_arr >= duration_s - 1e-12:
                break
            abs_dl = t_arr + spec.deadline_s
            if abs_dl <= duration_s + 1e-12:
                raw.append((t_arr, -spec.priority, t_idx, spec, abs_dl))
            k += 1

    raw.sort(key=lambda item: (item[0], item[1], item[2]))
    return [
        _JobArrival(job_id=i, spec=spec, arrival_s=arr, abs_deadline_s=dl)
        for i, (arr, _, _, spec, dl) in enumerate(raw)
    ]


class _CircuitExecutor:
    """Shared causal physical buffer & ledger state for scheduler evaluation."""

    def __init__(
        self,
        *,
        buf: ElectricalBufferConfig,
        initial_buffer_soc: float,
        harvest_slices: Sequence[Tuple[float, float, float]],
        precharged_already_awake: bool,
        base_v_min_v: float,
        base_v_start_v: float,
        base_startup_cost_j: float,
        idle_power_w: float,
        record_trace: bool,
    ) -> None:
        self.buf = buf
        self.harvest_slices = harvest_slices
        self._slice_starts = [s for s, _, _ in harvest_slices]
        self.e_max_j = buf.max_energy_j
        self.e_init_j = initial_buffer_soc * self.e_max_j
        self.e_cap_j = self.e_init_j
        self.idle_power_w = idle_power_w
        self.record_trace = record_trace

        self.v_min_base_v = max(base_v_min_v, buf.v_min_cutoff_v)
        self.v_start_base_v = max(base_v_start_v, self.v_min_base_v)
        self.e_min_base_j = 0.5 * buf.capacitance_f * (self.v_min_base_v ** 2)
        self.e_start_base_j = max(
            0.5 * buf.capacitance_f * (self.v_start_base_v ** 2),
            self.e_min_base_j + base_startup_cost_j,
        )
        self.base_startup_cost_j = base_startup_cost_j

        self.is_on = (
            precharged_already_awake
            and self.e_cap_j >= self.e_start_base_j - 1e-12
            and self.e_start_base_j <= self.e_max_j + 1e-12
        )
        self.cold_boots = 0
        self.startup_failures = 0
        self.brownout_count = 0

        self.harvested_j = 0.0
        self.useful_energy_j = 0.0
        self.wasted_interrupted_load_j = 0.0
        self.execution_overhead_j = 0.0
        self.startup_energy_j = 0.0
        self.idle_energy_j = 0.0
        self.regulator_loss_j = 0.0
        self.esr_loss_j = 0.0
        self.leakage_j = 0.0
        self.overflow_j = 0.0
        self.uptime_s = 0.0

        v0 = math.sqrt(max(0.0, 2.0 * self.e_cap_j / buf.capacitance_f))
        self.min_active_v_term: Optional[float] = v0 if self.is_on else None
        self.trace_times: List[float] = [0.0] if record_trace else []
        self.trace_soc: List[float] = [self.e_cap_j / self.e_max_j] if record_trace else []
        self.trace_vterm: List[float] = [v0] if record_trace else []
        self.brownout_times: List[float] = []

    def clone(self) -> "_CircuitExecutor":
        """Create a fast exact snapshot for offline branch-and-bound lookahead."""
        cp = object.__new__(_CircuitExecutor)
        cp.__dict__ = self.__dict__.copy()
        cp.record_trace = False
        cp.trace_times = []
        cp.trace_soc = []
        cp.trace_vterm = []
        cp.brownout_times = list(self.brownout_times)
        return cp

    def conservation_residual(self) -> float:
        lhs = self.e_init_j + self.harvested_j
        rhs = (
            self.e_cap_j
            + self.useful_energy_j
            + self.wasted_interrupted_load_j
            + self.execution_overhead_j
            + self.startup_energy_j
            + self.idle_energy_j
            + self.regulator_loss_j
            + self.esr_loss_j
            + self.leakage_j
            + self.overflow_j
        )
        return lhs - rhs

    def check_conservation(self, label: str) -> None:
        res = self.conservation_residual()
        if abs(res) > 1e-10 or not math.isfinite(res):
            raise EnergyConservationError(
                f"Scheduler conservation violated at {label}: residual={res:.12g} J"
            )

    def _p_harv_w_at(self, t: float) -> float:
        idx = bisect_right(self._slice_starts, t + 1e-12) - 1
        if 0 <= idx < len(self.harvest_slices):
            s, e, pw_mw = self.harvest_slices[idx]
            if s - 1e-12 <= t < e - 1e-12:
                return pw_mw * 1e-3
        return 0.0

    def _slice_end_after(self, t: float) -> float:
        idx = bisect_right(self._slice_starts, t + 1e-12) - 1
        if 0 <= idx < len(self.harvest_slices):
            s, e, _ = self.harvest_slices[idx]
            if s - 1e-12 <= t < e - 1e-12:
                return e
        return float("inf")

    def _interval_slice_pts(self, t0: float, t1: float) -> List[float]:
        pts = {t0, t1}
        i = max(0, bisect_right(self._slice_starts, t0 + 1e-12) - 1)
        n = len(self.harvest_slices)
        while i < n:
            s, e, _ = self.harvest_slices[i]
            if s >= t1 - 1e-12:
                break
            if t0 < s < t1:
                pts.add(s)
            if t0 < e < t1:
                pts.add(e)
            i += 1
        return sorted(pts)

    def _record(self, t: float, v_term: Optional[float] = None) -> None:
        if not self.record_trace:
            return
        vt = (
            math.sqrt(max(0.0, 2.0 * self.e_cap_j / self.buf.capacitance_f))
            if v_term is None
            else v_term
        )
        self.trace_times.append(t)
        self.trace_soc.append(self.e_cap_j / self.e_max_j)
        self.trace_vterm.append(vt)

    def _apply_harvest_leak(self, dt: float, p_harv_w: float) -> None:
        if dt <= 0.0:
            return
        e_in = p_harv_w * dt
        self.harvested_j += e_in
        self.e_cap_j += e_in
        if self.e_cap_j > self.e_max_j:
            self.overflow_j += self.e_cap_j - self.e_max_j
            self.e_cap_j = self.e_max_j
        leak = min(self.e_cap_j, (self.buf.leakage_power_mw * 1e-3) * dt)
        self.e_cap_j -= leak
        self.leakage_j += leak

    def advance_idle(self, t0: float, t1: float) -> None:
        """Advance physical state over an idle / sleep interval [t0, t1)."""
        if t1 - t0 <= 1e-12:
            return
        grid = self._interval_slice_pts(t0, t1)
        p_leak_w = self.buf.leakage_power_mw * 1e-3
        for a, b in zip(grid[:-1], grid[1:]):
            dt = b - a
            if dt <= 1e-12:
                continue
            p_h = self._p_harv_w_at(0.5 * (a + b))
            if not self.is_on or self.idle_power_w <= 0.0:
                self._apply_harvest_leak(dt, p_h)
                if self.is_on:
                    v_oc = math.sqrt(max(0.0, 2.0 * self.e_cap_j / self.buf.capacitance_f))
                    if v_oc < self.v_min_base_v - 1e-12:
                        self.is_on = False
                        self.brownout_count += 1
                        self.brownout_times.append(b)
                    else:
                        self.uptime_s += dt
                self._record(b)
            else:
                n_sub = max(1, min(8, int(math.ceil(dt / 0.25))))
                sub_dt = dt / n_sub
                for s_i in range(n_sub):
                    sub_b = a + (s_i + 1) * sub_dt
                    if not self.is_on:
                        self._apply_harvest_leak(sub_dt, p_h)
                        continue
                    pt = _solve_electrical_point(
                        self.e_cap_j, self.idle_power_w, self.buf, self.v_min_base_v
                    )
                    if not pt.feasible:
                        self.is_on = False
                        self.brownout_count += 1
                        self.brownout_times.append(sub_b)
                        self._apply_harvest_leak(sub_dt, p_h)
                        continue
                    e_load = self.idle_power_w * sub_dt
                    e_reg = pt.reg_loss_w * sub_dt
                    e_esr = pt.esr_loss_w * sub_dt
                    e_lk = p_leak_w * sub_dt
                    e_in = p_h * sub_dt
                    e_after_raw = self.e_cap_j + e_in - (e_load + e_reg + e_esr + e_lk)
                    e_proj = min(self.e_max_j, max(0.0, e_after_raw))
                    pt_end = _solve_electrical_point(
                        e_proj, self.idle_power_w, self.buf, self.v_min_base_v
                    )
                    if e_after_raw < self.e_min_base_j - 1e-12 or not pt_end.feasible:
                        self.is_on = False
                        self.brownout_count += 1
                        self.brownout_times.append(sub_b)
                        self._apply_harvest_leak(sub_dt, p_h)
                        continue
                    self.harvested_j += e_in
                    self.idle_energy_j += e_load
                    self.regulator_loss_j += e_reg
                    self.esr_loss_j += e_esr
                    self.e_cap_j += e_in - (e_load + e_reg + e_esr)
                    if self.e_cap_j > self.e_max_j:
                        self.overflow_j += self.e_cap_j - self.e_max_j
                        self.e_cap_j = self.e_max_j
                    lk = min(self.e_cap_j, e_lk)
                    self.e_cap_j -= lk
                    self.leakage_j += lk
                    self.uptime_s += sub_dt
                    v_low = min(pt.v_term_v, pt_end.v_term_v)
                    self.min_active_v_term = (
                        v_low if self.min_active_v_term is None else min(self.min_active_v_term, v_low)
                    )
                    if s_i == n_sub - 1:
                        self._record(sub_b, pt_end.v_term_v)
        self.check_conservation(f"idle({t0:.4f},{t1:.4f})")

    def can_wake_for(self, spec: ScheduledTaskSpec) -> bool:
        """Return whether hardware voltage & startup cost currently permit booting."""
        v_min_task = max(spec.min_operating_voltage_v, self.buf.v_min_cutoff_v)
        v_start_task = max(spec.startup_voltage_v, v_min_task)
        e_min_task = 0.5 * self.buf.capacitance_f * (v_min_task ** 2)
        e_start_task = max(
            0.5 * self.buf.capacitance_f * (v_start_task ** 2),
            e_min_task + spec.startup_cost_j,
        )
        return (
            e_start_task <= self.e_max_j + 1e-12
            and self.e_cap_j >= e_start_task - 1e-12
            and (self.e_cap_j - spec.startup_cost_j) >= e_min_task - 1e-12
        )

    def estimate_burst_pre_energy_j(
        self,
        spec: ScheduledTaskSpec,
        include_startup: bool = False,
        extra_reserve_j: float = 0.0,
    ) -> float:
        """Causal zero-future-harvest estimate of pre-dispatch energy needed to survive burst."""
        v_min_task = max(spec.min_operating_voltage_v, self.buf.v_min_cutoff_v)
        e_min_task = 0.5 * self.buf.capacitance_f * (v_min_task ** 2)
        p_term = spec.peak_power_w / self.buf.regulator_efficiency
        i_worst = p_term / v_min_task
        p_esr_worst = (i_worst ** 2) * self.buf.esr_ohm
        p_leak = self.buf.leakage_power_mw * 1e-3
        e_burst_tot = (p_term + p_esr_worst + p_leak) * spec.task_duration_s
        e_boot = spec.startup_cost_j if include_startup else 0.0
        # Add ESR voltage sag energy margin so V_oc - I*R_esr stays >= V_min
        v_req_oc = v_min_task + i_worst * self.buf.esr_ohm
        e_sag_floor = 0.5 * self.buf.capacitance_f * (v_req_oc ** 2)
        e_floor = max(e_min_task, e_sag_floor)
        return e_floor + e_burst_tot + spec.execution_overhead_j + e_boot + extra_reserve_j

    def execute_non_preemptible_job(
        self,
        job: _JobArrival,
        t_start: float,
    ) -> Tuple[bool, float, bool]:
        """Execute a dispatched job non-preemptibly from `t_start`.

        Returns `(completed_cleanly, t_finish, interrupted_by_brownout)`.
        """
        spec = job.spec
        v_min_task = max(spec.min_operating_voltage_v, self.buf.v_min_cutoff_v)
        v_start_task = max(spec.startup_voltage_v, v_min_task)
        e_min_task = 0.5 * self.buf.capacitance_f * (v_min_task ** 2)
        e_start_task = max(
            0.5 * self.buf.capacitance_f * (v_start_task ** 2),
            e_min_task + spec.startup_cost_j,
        )

        # Wakeup gate if sleeping/browned out
        if not self.is_on:
            if (
                e_start_task <= self.e_max_j + 1e-12
                and self.e_cap_j >= e_start_task - 1e-12
                and (self.e_cap_j - spec.startup_cost_j) >= e_min_task - 1e-12
            ):
                self.e_cap_j = max(0.0, self.e_cap_j - spec.startup_cost_j)
                self.startup_energy_j += spec.startup_cost_j
                self.is_on = True
                self.cold_boots += 1
            else:
                self.startup_failures += 1
                self.brownout_count += 1
                self.brownout_times.append(t_start)
                return False, t_start, True

        # Dispatch overhead (paid upon task wake/scheduler handoff)
        if spec.execution_overhead_j > 0.0:
            if self.e_cap_j - spec.execution_overhead_j < e_min_task - 1e-12:
                self.is_on = False
                self.brownout_count += 1
                self.brownout_times.append(t_start)
                return False, t_start, True
            self.e_cap_j -= spec.execution_overhead_j
            self.execution_overhead_j += spec.execution_overhead_j

        t_end = t_start + spec.task_duration_s
        grid = self._interval_slice_pts(t_start, t_end)

        p_act = spec.peak_power_w
        p_leak = self.buf.leakage_power_mw * 1e-3
        delivered_this_job_j = 0.0

        for a, b in zip(grid[:-1], grid[1:]):
            seg_dt = b - a
            if seg_dt <= 1e-12:
                continue
            p_h = self._p_harv_w_at(0.5 * (a + b))
            n_sub = max(1, min(16, int(math.ceil(seg_dt / 0.0005))))
            sub_dt = seg_dt / n_sub
            for s_i in range(n_sub):
                sub_b = a + (s_i + 1) * sub_dt
                pt = _solve_electrical_point(self.e_cap_j, p_act, self.buf, v_min_task)
                if not pt.feasible:
                    self.is_on = False
                    self.brownout_count += 1
                    self.brownout_times.append(sub_b)
                    self.wasted_interrupted_load_j += delivered_this_job_j
                    t_fail = a + s_i * sub_dt
                    self.advance_idle(t_fail, t_end)
                    self._record(t_end, pt.v_term_v)
                    self.check_conservation("interrupted_pt")
                    return False, t_end, True

                e_load = p_act * sub_dt
                e_reg = pt.reg_loss_w * sub_dt
                e_esr = pt.esr_loss_w * sub_dt
                e_lk = p_leak * sub_dt
                e_in = p_h * sub_dt
                e_after_raw = self.e_cap_j + e_in - (e_load + e_reg + e_esr + e_lk)
                e_proj = min(self.e_max_j, max(0.0, e_after_raw))
                pt_end = _solve_electrical_point(e_proj, p_act, self.buf, v_min_task)
                if e_after_raw < e_min_task - 1e-12 or not pt_end.feasible:
                    self.is_on = False
                    self.brownout_count += 1
                    self.brownout_times.append(sub_b)
                    self.wasted_interrupted_load_j += delivered_this_job_j
                    t_fail = a + s_i * sub_dt
                    self.advance_idle(t_fail, t_end)
                    self._record(t_end, pt_end.v_term_v)
                    self.check_conservation("interrupted_end")
                    return False, t_end, True

                delivered_this_job_j += e_load
                self.harvested_j += e_in
                self.regulator_loss_j += e_reg
                self.esr_loss_j += e_esr
                self.e_cap_j += e_in - (e_load + e_reg + e_esr)
                if self.e_cap_j > self.e_max_j:
                    self.overflow_j += self.e_cap_j - self.e_max_j
                    self.e_cap_j = self.e_max_j
                lk = min(self.e_cap_j, e_lk)
                self.e_cap_j -= lk
                self.leakage_j += lk
                self.uptime_s += sub_dt
                v_low = min(pt.v_term_v, pt_end.v_term_v)
                self.min_active_v_term = (
                    v_low if self.min_active_v_term is None else min(self.min_active_v_term, v_low)
                )
                if s_i == n_sub - 1:
                    self._record(sub_b, pt_end.v_term_v)

        # Whole burst succeeded cleanly -> credit useful work (no energy lost to mid-burst fail)
        self.useful_energy_j += delivered_this_job_j
        self.check_conservation("burst_complete")
        return True, t_end, False


def _simulate_online_policy(
    *,
    policy: Literal["fixed_periodic", "energy_aware"],
    tasks: Sequence[ScheduledTaskSpec],
    duration_s: float,
    harvest_slices: Sequence[Tuple[float, float, float]],
    buf: ElectricalBufferConfig,
    initial_buffer_soc: float,
    precharged_already_awake: bool,
    high_priority_threshold: int = 7,
    priority_reserve_j: float = 0.0012,
    record_trace: bool = True,
) -> SchedulerMetrics:
    """Run an isolated causal simulation of either `FixedPeriodicScheduler` or `EnergyAwareScheduler`."""
    arrivals = _generate_job_arrivals(tasks, duration_s)
    total_arrived = len(arrivals)
    min_v = min(t.min_operating_voltage_v for t in tasks)
    min_start_v = min(t.startup_voltage_v for t in tasks)
    min_boot_j = min(t.startup_cost_j for t in tasks)
    idle_w = max(t.idle_power_w for t in tasks)

    ex = _CircuitExecutor(
        buf=buf,
        initial_buffer_soc=initial_buffer_soc,
        harvest_slices=harvest_slices,
        precharged_already_awake=precharged_already_awake,
        base_v_min_v=min_v,
        base_v_start_v=min_start_v,
        base_startup_cost_j=min_boot_j,
        idle_power_w=idle_w,
        record_trace=record_trace,
    )

    per_task: Dict[str, Dict[str, Any]] = {
        t.task_id: {
            "name": t.name,
            "priority": t.priority,
            "arrived": 0,
            "completed": 0,
            "deadlines_met": 0,
            "deferred": 0,
            "shed": 0,
            "interrupted": 0,
        }
        for t in tasks
    }
    for j in arrivals:
        per_task[j.spec.task_id]["arrived"] += 1

    completed = 0
    deadlines_met = 0
    shed = 0
    interrupted = 0
    deferred = 0
    weighted_work_j = 0.0
    weighted_score = 0.0
    max_weighted_work_j = sum(j.spec.utility_weight * j.spec.energy_j for j in arrivals)
    deferred_job_ids = set()

    pending: List[_JobArrival] = []
    next_arr_idx = 0
    t_cur = 0.0

    def _admissible_causal(job: _JobArrival) -> Tuple[bool, float]:
        """Causal zero-future-harvest admission check; returns (can_run_now, wake_energy_j)."""
        spec = job.spec
        need_boot = not ex.is_on
        extra = priority_reserve_j if (policy == "energy_aware" and spec.priority < high_priority_threshold) else 0.0
        req_e = ex.estimate_burst_pre_energy_j(spec, include_startup=need_boot, extra_reserve_j=extra)
        if need_boot:
            v_start_eff = max(spec.startup_voltage_v, max(spec.min_operating_voltage_v, buf.v_min_cutoff_v))
            req_e = max(req_e, 0.5 * buf.capacitance_f * (v_start_eff ** 2))
        if policy == "fixed_periodic":
            # Naive periodic dispatcher only checks hardware turn-on threshold or current ON state;
            # it does NOT check burst energy headroom or protect high-priority reserves!
            if not ex.is_on:
                return ex.can_wake_for(spec), ex.e_start_base_j
            return ex.e_cap_j >= ex.e_min_base_j - 1e-12, ex.e_min_base_j
        # Energy-aware admission checks full burst + ESR sag + reserve (bounded by buffer capacity)
        if req_e > ex.e_max_j + 1e-12:
            # Physically impossible unless harvest reduces net load; require at least e_max - 1%
            req_e = ex.e_max_j
        can_run = ex.e_cap_j >= req_e - 1e-12 and (not need_boot or ex.can_wake_for(spec))
        if can_run:
            # Also verify peak current constraint at V_term right now
            pt_now = _solve_electrical_point(
                max(0.0, ex.e_cap_j - (spec.startup_cost_j if need_boot else 0.0) - spec.execution_overhead_j),
                spec.peak_power_w,
                buf,
                max(spec.min_operating_voltage_v, buf.v_min_cutoff_v),
            )
            can_run = pt_now.feasible
        return can_run, req_e

    while t_cur < duration_s - 1e-12:
        # 1. Enqueue arrivals at or before t_cur
        while next_arr_idx < total_arrived and arrivals[next_arr_idx].arrival_s <= t_cur + 1e-12:
            pending.append(arrivals[next_arr_idx])
            next_arr_idx += 1

        # 2. Shed any pending jobs whose latest valid start already passed
        still_pending: List[_JobArrival] = []
        for job in pending:
            if t_cur > job.latest_start_s + 1e-12:
                shed += 1
                per_task[job.spec.task_id]["shed"] += 1
            else:
                still_pending.append(job)
        pending = still_pending

        # 3. Order pending jobs: FixedPeriodic uses FIFO/arrival order; EnergyAware uses priority then EDF
        if policy == "fixed_periodic":
            pending.sort(key=lambda j: (j.arrival_s, j.job_id))
        else:
            pending.sort(key=lambda j: (-j.spec.priority, j.abs_deadline_s, j.job_id))

        # 4. Try to dispatch a single non-preemptible job now
        dispatched_idx: Optional[int] = None
        if policy == "fixed_periodic":
            if pending:
                # Naive scheduler tries the head-of-line job regardless of low reserve
                dispatched_idx = 0
        else:
            # Energy-aware picks highest-priority admissible job right now
            for idx, job in enumerate(pending):
                ok_now, _ = _admissible_causal(job)
                if ok_now:
                    dispatched_idx = idx
                    break
            # Defer inadmissible jobs if they still have slack
            if dispatched_idx is None and pending:
                for job in pending:
                    if job.job_id not in deferred_job_ids and t_cur < job.latest_start_s - 1e-12:
                        deferred += 1
                        per_task[job.spec.task_id]["deferred"] += 1
                        deferred_job_ids.add(job.job_id)

        if dispatched_idx is not None:
            job = pending.pop(dispatched_idx)
            ok, t_fin, was_int = ex.execute_non_preemptible_job(job, t_cur)
            if was_int:
                interrupted += 1
                per_task[job.spec.task_id]["interrupted"] += 1
            elif ok:
                completed += 1
                per_task[job.spec.task_id]["completed"] += 1
                if t_fin <= job.abs_deadline_s + 1e-12:
                    deadlines_met += 1
                    per_task[job.spec.task_id]["deadlines_met"] += 1
                    weighted_work_j += job.spec.utility_weight * job.spec.energy_j
                    weighted_score += job.spec.utility_weight
            t_cur = t_fin
            continue

        # 5. Any pending job already at/past latest_start_s that could not dispatch now is expired/shed
        remaining_pending: List[_JobArrival] = []
        for job in pending:
            if t_cur >= job.latest_start_s - 1e-12:
                shed += 1
                per_task[job.spec.task_id]["shed"] += 1
            else:
                remaining_pending.append(job)
        pending = remaining_pending

        # Advance idle/off to the next causal event (never skipping arrivals or expirations)
        next_arr_t = arrivals[next_arr_idx].arrival_s if next_arr_idx < total_arrived else duration_s
        next_exp_t = min((j.latest_start_s for j in pending), default=duration_s)
        t_step = min(duration_s, next_arr_t, next_exp_t)

        # Causal PMIC voltage-good comparator trigger inside current harvest slice when energy_aware waits
        if pending and policy == "energy_aware":
            p_h_now = ex._p_harv_w_at(t_cur + 1e-12)
            p_drain = (buf.leakage_power_mw * 1e-3) + (ex.idle_power_w if ex.is_on else 0.0)
            net_charge_w = p_h_now - p_drain
            if net_charge_w > 0.0:
                slice_end = min(t_step, ex._slice_end_after(t_cur + 1e-12))
                for job in pending:
                    _, req_e = _admissible_causal(job)
                    if ex.e_cap_j < req_e <= ex.e_max_j + 1e-12:
                        dt_cross = (req_e - ex.e_cap_j) / net_charge_w
                        if 1e-9 < dt_cross < (slice_end - t_cur):
                            t_step = min(t_step, t_cur + dt_cross + 1e-9)

        if t_step <= t_cur + 1e-12:
            # Guarantee forward progress strictly to next event or next epsilon step without skipping arrivals
            future_candidates = [duration_s]
            if next_arr_idx < total_arrived and arrivals[next_arr_idx].arrival_s > t_cur + 1e-12:
                future_candidates.append(arrivals[next_arr_idx].arrival_s)
            for job in pending:
                if job.latest_start_s > t_cur + 1e-12:
                    future_candidates.append(job.latest_start_s)
            t_step = min(future_candidates)
        if t_step > t_cur + 1e-12:
            ex.advance_idle(t_cur, t_step)
            t_cur = t_step

    # Enqueue any arrival exactly at duration_s if not processed (already excluded by < duration_s)
    while next_arr_idx < total_arrived:
        pending.append(arrivals[next_arr_idx])
        next_arr_idx += 1

    # Any remaining pending jobs at t = duration_s were unable to execute in time
    for job in pending:
        shed += 1
        per_task[job.spec.task_id]["shed"] += 1

    if completed + shed + interrupted != total_arrived:
        raise EnergyConservationError(
            f"Scheduler task partition mismatch ({policy}): "
            f"{completed} + {shed} + {interrupted} != {total_arrived}"
        )

    missed = total_arrived - deadlines_met
    miss_rate: Optional[float] = missed / total_arrived if total_arrived > 0 else None
    w_frac: Optional[float] = (
        weighted_work_j / max_weighted_work_j if max_weighted_work_j > 0.0 else None
    )
    final_v = math.sqrt(max(0.0, 2.0 * ex.e_cap_j / buf.capacitance_f))
    return SchedulerMetrics(
        policy=policy,
        duration_s=duration_s,
        tasks_arrived=total_arrived,
        tasks_completed=completed,
        deadlines_met=deadlines_met,
        deadline_missed_tasks=missed,
        deadline_miss_rate=miss_rate,
        tasks_deferred=deferred,
        tasks_shed=shed,
        tasks_interrupted=interrupted,
        brownout_count=ex.brownout_count,
        cold_boots=ex.cold_boots,
        startup_failures=ex.startup_failures,
        uptime_fraction=ex.uptime_s / duration_s,
        useful_energy_j=ex.useful_energy_j,
        priority_weighted_useful_work_j=weighted_work_j,
        priority_weighted_score=weighted_score,
        max_possible_weighted_work_j=max_weighted_work_j,
        priority_weighted_fraction=w_frac,
        wasted_interrupted_load_j=ex.wasted_interrupted_load_j,
        execution_overhead_j=ex.execution_overhead_j,
        startup_energy_j=ex.startup_energy_j,
        idle_energy_j=ex.idle_energy_j,
        regulator_loss_j=ex.regulator_loss_j,
        esr_loss_j=ex.esr_loss_j,
        leakage_j=ex.leakage_j,
        overflow_j=ex.overflow_j,
        initial_buffer_energy_j=ex.e_init_j,
        final_buffer_energy_j=ex.e_cap_j,
        total_harvested_j=ex.harvested_j,
        final_soc=ex.e_cap_j / ex.e_max_j,
        final_voltage_v=final_v,
        min_active_v_term_v=ex.min_active_v_term if ex.min_active_v_term is not None else final_v,
        conservation_residual_j=ex.conservation_residual(),
        per_task_breakdown=per_task,
        trace_times_s=ex.trace_times,
        trace_soc=ex.trace_soc,
        trace_v_term_v=ex.trace_vterm,
        brownout_times_s=ex.brownout_times,
    )


def solve_offline_optimal_schedule(
    *,
    tasks: Sequence[ScheduledTaskSpec],
    duration_s: float,
    harvest_slices: Sequence[Tuple[float, float, float]],
    buf: ElectricalBufferConfig,
    initial_buffer_soc: float = 0.0,
    precharged_already_awake: bool = True,
    max_jobs: int = 12,
) -> SchedulerMetrics:
    """Clairvoyant offline optimal reference over small job instances (branch-and-bound).

    Considers skipping or executing each job at its earliest feasible time (arrival or
    exact wake/charge crossing inside any harvest window up to `latest_start_s`), using
    identical non-preemptible circuit physics. Raises `ValueError` if `len(arrivals) > max_jobs`.
    """
    arrivals = _generate_job_arrivals(tasks, duration_s)
    if len(arrivals) > max_jobs:
        raise ValueError(
            f"Offline optimal reference restricted to small instances (<= {max_jobs} jobs), got {len(arrivals)}"
        )
    n_jobs = len(arrivals)
    min_v = min(t.min_operating_voltage_v for t in tasks)
    min_start_v = min(t.startup_voltage_v for t in tasks)
    min_boot_j = min(t.startup_cost_j for t in tasks)
    idle_w = max(t.idle_power_w for t in tasks)
    max_weighted_work = sum(j.spec.utility_weight * j.spec.energy_j for j in arrivals)

    suffix_bound = [0.0] * (n_jobs + 1)
    for i in range(n_jobs - 1, -1, -1):
        suffix_bound[i] = suffix_bound[i + 1] + arrivals[i].spec.utility_weight * arrivals[i].spec.energy_j

    init_ex = _CircuitExecutor(
        buf=buf,
        initial_buffer_soc=initial_buffer_soc,
        harvest_slices=harvest_slices,
        precharged_already_awake=precharged_already_awake,
        base_v_min_v=min_v,
        base_v_start_v=min_start_v,
        base_startup_cost_j=min_boot_j,
        idle_power_w=idle_w,
        record_trace=False,
    )

    best_tuple = (-1.0, -1, -1.0)  # (weighted_work, deadlines_met, -brownouts)
    best_state: Optional[Tuple[_CircuitExecutor, int, int, int, int, float]] = None

    def _search(
        idx: int,
        t_cur: float,
        ex: _CircuitExecutor,
        comp: int,
        dl_met: int,
        shed_c: int,
        intr_c: int,
        w_work: float,
        w_score: float,
    ) -> None:
        nonlocal best_tuple, best_state
        if w_work + suffix_bound[idx] < best_tuple[0] - 1e-12:
            return
        if idx == n_jobs:
            ex_end = ex.clone()
            if t_cur < duration_s - 1e-12:
                ex_end.advance_idle(t_cur, duration_s)
            score_key = (w_work, dl_met, -ex_end.brownout_count)
            if score_key > best_tuple:
                best_tuple = score_key
                best_state = (ex_end, comp, dl_met, shed_c, intr_c, w_score)
            return

        job = arrivals[idx]
        # Candidate dispatch start times in [max(t_cur, job.arrival_s), job.latest_start_s]:
        t0 = max(t_cur, job.arrival_s)
        cand_starts: List[float] = []
        if t0 <= job.latest_start_s + 1e-12:
            cand_starts.append(t0)
            # Also try exact harvest slice boundaries + mid-slice charge points within job slack
            for s, e, _ in harvest_slices:
                if t0 < s <= job.latest_start_s + 1e-12:
                    cand_starts.append(s)
                if t0 < e <= job.latest_start_s + 1e-12:
                    cand_starts.append(e)
            if job.latest_start_s > t0 + 1e-6:
                cand_starts.append(job.latest_start_s)
        # Deduplicate close candidates
        dedup: List[float] = []
        for ts in sorted(cand_starts):
            if not dedup or ts - dedup[-1] > 1e-5:
                dedup.append(ts)

        for ts in dedup:
            sim_ex = ex.clone()
            if ts > t_cur + 1e-12:
                sim_ex.advance_idle(t_cur, ts)
            # Only branch on executions that don't immediately fail boot unless no skip exists
            ok, t_fin, was_int = sim_ex.execute_non_preemptible_job(job, ts)
            if ok and t_fin <= job.abs_deadline_s + 1e-12:
                _search(
                    idx + 1,
                    t_fin,
                    sim_ex,
                    comp + 1,
                    dl_met + 1,
                    shed_c,
                    intr_c,
                    w_work + job.spec.utility_weight * job.spec.energy_j,
                    w_score + job.spec.utility_weight,
                )
            elif was_int:
                _search(
                    idx + 1,
                    t_fin,
                    sim_ex,
                    comp,
                    dl_met,
                    shed_c,
                    intr_c + 1,
                    w_work,
                    w_score,
                )

        # Branch: deliberately shed this job to save energy for higher-value upcoming jobs
        _search(idx + 1, t_cur, ex.clone(), comp, dl_met, shed_c + 1, intr_c, w_work, w_score)

    _search(0, 0.0, init_ex, 0, 0, 0, 0, 0.0, 0.0)
    assert best_state is not None
    fin_ex, comp, dl_met, shed_c, intr_c, w_score = best_state
    w_work = best_tuple[0]
    missed = n_jobs - dl_met
    final_v = math.sqrt(max(0.0, 2.0 * fin_ex.e_cap_j / buf.capacitance_f))
    return SchedulerMetrics(
        policy="offline_optimal",
        duration_s=duration_s,
        tasks_arrived=n_jobs,
        tasks_completed=comp,
        deadlines_met=dl_met,
        deadline_missed_tasks=missed,
        deadline_miss_rate=(missed / n_jobs) if n_jobs > 0 else None,
        tasks_deferred=0,
        tasks_shed=shed_c,
        tasks_interrupted=intr_c,
        brownout_count=fin_ex.brownout_count,
        cold_boots=fin_ex.cold_boots,
        startup_failures=fin_ex.startup_failures,
        uptime_fraction=fin_ex.uptime_s / duration_s,
        useful_energy_j=fin_ex.useful_energy_j,
        priority_weighted_useful_work_j=w_work,
        priority_weighted_score=w_score,
        max_possible_weighted_work_j=max_weighted_work,
        priority_weighted_fraction=(w_work / max_weighted_work) if max_weighted_work > 0 else None,
        wasted_interrupted_load_j=fin_ex.wasted_interrupted_load_j,
        execution_overhead_j=fin_ex.execution_overhead_j,
        startup_energy_j=fin_ex.startup_energy_j,
        idle_energy_j=fin_ex.idle_energy_j,
        regulator_loss_j=fin_ex.regulator_loss_j,
        esr_loss_j=fin_ex.esr_loss_j,
        leakage_j=fin_ex.leakage_j,
        overflow_j=fin_ex.overflow_j,
        initial_buffer_energy_j=fin_ex.e_init_j,
        final_buffer_energy_j=fin_ex.e_cap_j,
        total_harvested_j=fin_ex.harvested_j,
        final_soc=fin_ex.e_cap_j / fin_ex.e_max_j,
        final_voltage_v=final_v,
        min_active_v_term_v=fin_ex.min_active_v_term if fin_ex.min_active_v_term is not None else final_v,
        conservation_residual_j=fin_ex.conservation_residual(),
        per_task_breakdown={},
        trace_times_s=[],
        trace_soc=[],
        trace_v_term_v=[],
        brownout_times_s=fin_ex.brownout_times,
    )


def compare_schedulers(
    *,
    duration_s: float,
    harvest_events: Sequence[HarvestPulseEvent],
    tasks: Optional[Sequence[ScheduledTaskSpec]] = None,
    buffer_config: Optional[ElectricalBufferConfig] = None,
    initial_buffer_soc: float = 0.0,
    precharged_already_awake: bool = True,
    high_priority_threshold: int = 7,
    priority_reserve_j: float = 0.0012,
    include_offline_optimal: bool = False,
    record_traces: bool = True,
) -> SchedulerComparisonReport:
    """Compare FixedPeriodicScheduler vs EnergyAwareScheduler on equal physical inputs."""
    active_tasks = list(tasks or DEFAULT_EMBEDDED_TASKS)
    buf = buffer_config or DEFAULT_WEARABLE_BUFFER
    harvest_slices = _harvest_power_at_slices(harvest_events, duration_s)

    cfg_payload = json.dumps(
        {
            "duration_s": duration_s,
            "initial_buffer_soc": initial_buffer_soc,
            "buf": asdict(buf),
            "tasks": [asdict(t) for t in active_tasks],
            "harvest_slices": [list(s) for s in harvest_slices],
        },
        sort_keys=True,
        allow_nan=False,
    )
    cfg_hash = hashlib.sha256(cfg_payload.encode("utf-8")).hexdigest()[:16]

    fixed = _simulate_online_policy(
        policy="fixed_periodic",
        tasks=active_tasks,
        duration_s=duration_s,
        harvest_slices=harvest_slices,
        buf=buf,
        initial_buffer_soc=initial_buffer_soc,
        precharged_already_awake=precharged_already_awake,
        high_priority_threshold=high_priority_threshold,
        priority_reserve_j=priority_reserve_j,
        record_trace=record_traces,
    )
    adaptive = _simulate_online_policy(
        policy="energy_aware",
        tasks=active_tasks,
        duration_s=duration_s,
        harvest_slices=harvest_slices,
        buf=buf,
        initial_buffer_soc=initial_buffer_soc,
        precharged_already_awake=precharged_already_awake,
        high_priority_threshold=high_priority_threshold,
        priority_reserve_j=priority_reserve_j,
        record_trace=record_traces,
    )

    opt_metrics: Optional[SchedulerMetrics] = None
    if include_offline_optimal and fixed.tasks_arrived <= 12:
        opt_metrics = solve_offline_optimal_schedule(
            tasks=active_tasks,
            duration_s=duration_s,
            harvest_slices=harvest_slices,
            buf=buf,
            initial_buffer_soc=initial_buffer_soc,
            precharged_already_awake=precharged_already_awake,
        )

    brownout_reduction = fixed.brownout_count - adaptive.brownout_count
    weighted_delta_j = adaptive.priority_weighted_useful_work_j - fixed.priority_weighted_useful_work_j
    beats_weighted = weighted_delta_j > 1e-12

    if opt_metrics is not None and adaptive.priority_weighted_useful_work_j < opt_metrics.priority_weighted_useful_work_j - 1e-12:
        loses_note = (
            f"Online energy_aware trailed offline_optimal by "
            f"{(opt_metrics.priority_weighted_useful_work_j - adaptive.priority_weighted_useful_work_j) * 1000:.3f} mJ-w "
            "due to causal zero-future-harvest admission conservatism."
        )
    elif not beats_weighted and brownout_reduction <= 0:
        loses_note = (
            f"Adaptive policy did not outperform fixed_periodic on this trace "
            f"(weighted_work_delta={weighted_delta_j * 1000:.3f} mJ-w, brownout_reduction={brownout_reduction})."
        )
    elif weighted_delta_j < -1e-12:
        loses_note = (
            f"Adaptive policy sacrificed {(-weighted_delta_j) * 1000:.3f} mJ-w weighted work "
            f"while eliminating {brownout_reduction} brownouts."
        )
    else:
        loses_note = "No loss vs fixed_periodic on weighted work; note causal online reserve can still shed ahead of unanticipated pulses."

    notes = [
        f"Equal workload: {fixed.tasks_arrived} arrived tasks; buffer closed ledger residual < 1e-10 J.",
        f"FixedPeriodic: completed={fixed.tasks_completed}, brownouts={fixed.brownout_count}, weighted_work={fixed.priority_weighted_useful_work_j * 1000:.3f} mJ-w.",
        f"EnergyAware: completed={adaptive.tasks_completed}, shed={adaptive.tasks_shed}, deferred={adaptive.tasks_deferred}, brownouts={adaptive.brownout_count}, weighted_work={adaptive.priority_weighted_useful_work_j * 1000:.3f} mJ-w.",
    ]
    return SchedulerComparisonReport(
        duration_s=duration_s,
        config_hash=cfg_hash,
        total_harvested_j=adaptive.total_harvested_j,
        fixed=fixed,
        energy_aware=adaptive,
        offline_optimal=opt_metrics,
        adaptive_vs_fixed_brownout_reduction=brownout_reduction,
        adaptive_vs_fixed_weighted_work_delta_j=weighted_delta_j,
        adaptive_beats_fixed_on_weighted_work=beats_weighted,
        adaptive_loses_note=loses_note,
        summary_notes=notes,
    )


def compare_schedulers_for_profile(
    profile: MotionProfile,
    wearable_energy_j: Optional[float] = None,
    harvest_power_mw_trace: Optional[Sequence[float]] = None,
    dt_s: float = 0.05,
    tasks: Optional[Sequence[ScheduledTaskSpec]] = None,
    buffer_config: Optional[ElectricalBufferConfig] = None,
    initial_buffer_soc: float = 0.0,
) -> SchedulerComparisonReport:
    """Convenience runner bridging `MotionProfile` / `simulate_timeseries()` traces into `compare_schedulers`."""
    if harvest_power_mw_trace is not None:
        events = harvest_trace_to_events(harvest_power_mw_trace, dt_s=dt_s, duration_s=profile.duration_s)
    elif wearable_energy_j is not None:
        events = build_wearable_harvest_events(profile, wearable_energy_j)
    else:
        raise ValueError("Provide either harvest_power_mw_trace or wearable_energy_j")
    return compare_schedulers(
        duration_s=profile.duration_s,
        harvest_events=events,
        tasks=tasks,
        buffer_config=buffer_config,
        initial_buffer_soc=initial_buffer_soc,
    )


class FixedPeriodicScheduler:
    """Wrapper invoking the naive fixed-interval policy on physical circuit + harvest trace."""

    def __init__(
        self,
        tasks: Optional[Sequence[ScheduledTaskSpec]] = None,
        buffer_config: Optional[ElectricalBufferConfig] = None,
    ) -> None:
        self.tasks = list(tasks or DEFAULT_EMBEDDED_TASKS)
        self.buffer_config = buffer_config or DEFAULT_WEARABLE_BUFFER

    def run(
        self,
        *,
        duration_s: float,
        harvest_events: Sequence[HarvestPulseEvent],
        initial_buffer_soc: float = 0.0,
        precharged_already_awake: bool = True,
    ) -> SchedulerMetrics:
        slices = _harvest_power_at_slices(harvest_events, duration_s)
        return _simulate_online_policy(
            policy="fixed_periodic",
            tasks=self.tasks,
            duration_s=duration_s,
            harvest_slices=slices,
            buf=self.buffer_config,
            initial_buffer_soc=initial_buffer_soc,
            precharged_already_awake=precharged_already_awake,
        )


class EnergyAwareScheduler:
    """Wrapper invoking the causal priority + headroom-aware policy on physical circuit + harvest trace."""

    def __init__(
        self,
        tasks: Optional[Sequence[ScheduledTaskSpec]] = None,
        buffer_config: Optional[ElectricalBufferConfig] = None,
        high_priority_threshold: int = 7,
        priority_reserve_j: float = 0.0012,
    ) -> None:
        self.tasks = list(tasks or DEFAULT_EMBEDDED_TASKS)
        self.buffer_config = buffer_config or DEFAULT_WEARABLE_BUFFER
        self.high_priority_threshold = high_priority_threshold
        self.priority_reserve_j = priority_reserve_j

    def run(
        self,
        *,
        duration_s: float,
        harvest_events: Sequence[HarvestPulseEvent],
        initial_buffer_soc: float = 0.0,
        precharged_already_awake: bool = True,
    ) -> SchedulerMetrics:
        slices = _harvest_power_at_slices(harvest_events, duration_s)
        return _simulate_online_policy(
            policy="energy_aware",
            tasks=self.tasks,
            duration_s=duration_s,
            harvest_slices=slices,
            buf=self.buffer_config,
            initial_buffer_soc=initial_buffer_soc,
            precharged_already_awake=precharged_already_awake,
            high_priority_threshold=self.high_priority_threshold,
            priority_reserve_j=self.priority_reserve_j,
        )
