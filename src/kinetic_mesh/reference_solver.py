"""Independently coded analytical & ODE reference solvers for verification (V2.2.1).

Shares ZERO internal electrical transition helpers with `pulse.py` so comparisons
provide genuine independent cross-validation rather than shared-code self-checks:
1. `analytical_ideal_capacitor_solve`: Closed-form piecewise-linear electrostatic energy
   and voltage solver for ideal capacitors (R_esr == 0).
2. `independent_constant_current_solve`: Closed-form / fine-RK4 ODE solver for constant
   discharge current I_const (V_term = V_oc - I_const * R_esr) and constant-power ESR loads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from kinetic_mesh.models import (
    ElectricalBufferConfig,
    EnergyConservationError,
    LoadTarget,
    PulseQualificationClass,
)


@dataclass(frozen=True)
class ReferenceResult:
    """Independent reference metrics and trajectory for validation against `pulse.py`."""

    solver_name: str
    successful_bursts: int
    partial_end_bursts: int
    missed_bursts: int
    cold_start_missed_bursts: int
    operational_missed_bursts: int
    interrupted_bursts: int
    brownout_count: int
    cold_boots: int
    load_delivered_mj: float
    startup_energy_mj: float
    regulator_loss_mj: float
    esr_loss_mj: float
    leakage_mj: float
    overflow_mj: float
    final_buffer_energy_mj: float
    final_voltage_v: float
    classification: PulseQualificationClass
    trajectory: List[Tuple[float, float, float]]  # (time_s, v_oc_v, v_term_v)


def _independent_burst_schedule(
    burst_dt: float,
    rep_dt: float,
    duration_s: float,
) -> List[Tuple[float, float, bool]]:
    if burst_dt <= 0.0:
        return []
    out: List[Tuple[float, float, bool]] = []
    idx = 0
    while True:
        s = idx * rep_dt
        if s >= duration_s - 1e-12:
            break
        full_e = s + burst_dt
        comp = full_e <= duration_s + 1e-12
        e = min(duration_s, full_e)
        if e - s > 1e-12:
            out.append((s, e, comp))
        idx += 1
    return out


def analytical_ideal_capacitor_solve(
    *,
    target: LoadTarget,
    duration_s: float,
    harvest_intervals: Sequence[Tuple[float, float, float]],  # (t0, t1, power_mw)
    buf: ElectricalBufferConfig,
    initial_buffer_soc: float = 0.0,
    precharged_already_awake: bool = True,
    active_window_s_range: Optional[Tuple[float, float]] = None,
) -> ReferenceResult:
    """Closed-form piecewise analytical solver for an ideal capacitor (R_esr == 0)."""
    if buf.esr_ohm > 1e-9:
        raise ValueError("analytical_ideal_capacitor_solve requires buf.esr_ohm == 0.0")

    win_s, win_e = active_window_s_range or (0.0, duration_s)
    c_f = buf.capacitance_f
    eta = buf.regulator_efficiency
    i_max_a = buf.max_discharge_current_ma / 1000.0
    v_min_eff = max(target.min_operating_voltage_v, buf.v_min_cutoff_v)
    v_start_eff = max(target.startup_voltage_v, v_min_eff)

    e_max = 0.5 * c_f * (buf.v_max_v ** 2)
    e_min = 0.5 * c_f * (v_min_eff ** 2)
    e_boot = target.startup_cost_mj / 1000.0
    e_start = max(0.5 * c_f * (v_start_eff ** 2), e_min + e_boot)

    e_init = initial_buffer_soc * e_max
    e_cap = e_init
    awake = precharged_already_awake and (e_cap >= e_start - 1e-12) and (e_start <= e_max + 1e-12)
    ever_booted = awake

    p_leak = buf.leakage_power_mw * 1e-3
    p_act = target.active_power_mw * 1e-3
    p_idle = target.idle_power_mw * 1e-3
    burst_dt = target.resolved_burst_duration_s
    rep_dt = target.resolved_repetition_interval_s

    bursts = _independent_burst_schedule(burst_dt, rep_dt, duration_s)
    pts = {0.0, duration_s, win_s, win_e}
    for h0, h1, _ in harvest_intervals:
        if 0.0 <= h0 <= duration_s:
            pts.add(h0)
        if 0.0 <= h1 <= duration_s:
            pts.add(h1)
    for b0, b1, _ in bursts:
        pts.add(b0)
        pts.add(b1)
    grid = sorted(pts)

    harv_acc = 0.0
    load_acc = 0.0
    boot_acc = 0.0
    reg_acc = 0.0
    leak_acc = 0.0
    over_acc = 0.0
    boots = 0
    brownouts = 0
    traj: List[Tuple[float, float, float]] = [(0.0, math.sqrt(2.0 * e_cap / c_f), math.sqrt(2.0 * e_cap / c_f))]

    burst_state: List[str] = ["pending"] * len(bursts)
    burst_obs_s = [0.0] * len(bursts)
    burst_failed = [False] * len(bursts)
    burst_cold_miss = [False] * len(bursts)

    def _p_harv(mid: float) -> float:
        return sum(pw for s, e, pw in harvest_intervals if s <= mid < e) * 1e-3

    for a, b in zip(grid[:-1], grid[1:]):
        dt = b - a
        if dt <= 1e-12:
            continue
        mid = 0.5 * (a + b)
        p_h = _p_harv(mid)
        bid = next((i for i, (b0, b1, _) in enumerate(bursts) if b0 <= mid < b1), -1)

        if bid < 0:
            # Inter-burst interval
            if not awake:
                net = p_h - p_leak
                if net > 0.0 and e_cap < e_start <= e_max:
                    t_wake = (e_start - e_cap) / net
                    if 1e-9 < t_wake < dt - 1e-9:
                        e_in_1 = p_h * t_wake
                        harv_acc += e_in_1
                        leak_acc += p_leak * t_wake
                        e_cap = e_start - e_boot
                        boot_acc += e_boot
                        awake = True
                        ever_booted = True
                        boots += 1
                        dt_rem = dt - t_wake
                        # Handle remainder awake at idle
                        p_term = p_idle / eta if p_idle > 0.0 else 0.0
                        if p_idle > 0.0 and (p_term / math.sqrt(2.0 * e_cap / c_f) > i_max_a + 1e-12):
                            awake = False
                            brownouts += 1
                            e_in_2 = p_h * dt_rem
                            harv_acc += e_in_2
                            e_cap += e_in_2
                            if e_cap > e_max:
                                over_acc += e_cap - e_max
                                e_cap = e_max
                            lk = min(e_cap, p_leak * dt_rem)
                            e_cap -= lk
                            leak_acc += lk
                        else:
                            e_need = (p_term + p_leak) * dt_rem
                            e_in_2 = p_h * dt_rem
                            if e_cap + e_in_2 - e_need < e_min - 1e-12:
                                awake = False
                                brownouts += 1
                                harv_acc += e_in_2
                                e_cap += e_in_2
                                if e_cap > e_max:
                                    over_acc += e_cap - e_max
                                    e_cap = e_max
                                lk = min(e_cap, p_leak * dt_rem)
                                e_cap -= lk
                                leak_acc += lk
                            else:
                                harv_acc += e_in_2
                                load_acc += p_idle * dt_rem
                                reg_acc += (p_term - p_idle) * dt_rem
                                e_cap += e_in_2 - (p_term * dt_rem)
                                if e_cap > e_max:
                                    over_acc += e_cap - e_max
                                    e_cap = e_max
                                lk = min(e_cap, p_leak * dt_rem)
                                e_cap -= lk
                                leak_acc += lk
                        v_now = math.sqrt(max(0.0, 2.0 * e_cap / c_f))
                        traj.append((b, v_now, v_now))
                        continue

                e_in = p_h * dt
                harv_acc += e_in
                e_cap += e_in
                if e_cap > e_max:
                    over_acc += e_cap - e_max
                    e_cap = e_max
                lk = min(e_cap, p_leak * dt)
                e_cap -= lk
                leak_acc += lk
                if e_cap >= e_start - 1e-12 and e_start <= e_max + 1e-12 and (e_cap - e_boot) >= e_min - 1e-12:
                    e_cap -= e_boot
                    boot_acc += e_boot
                    awake = True
                    ever_booted = True
                    boots += 1
            else:
                p_term = p_idle / eta if p_idle > 0.0 else 0.0
                v_start_seg = math.sqrt(max(0.0, 2.0 * e_cap / c_f))
                e_in = p_h * dt
                e_out_tot = (p_term + p_leak) * dt
                i_start = (p_term / v_start_seg) if (p_term > 0.0 and v_start_seg > 0.0) else 0.0
                e_end_raw = e_cap + e_in - e_out_tot
                v_end_proj = math.sqrt(max(0.0, 2.0 * min(e_max, max(0.0, e_end_raw)) / c_f))
                i_end = (p_term / v_end_proj) if (p_term > 0.0 and v_end_proj > 0.0) else 0.0
                if i_start > i_max_a + 1e-12 or e_end_raw < e_min - 1e-12 or i_end > i_max_a + 1e-12:
                    awake = False
                    brownouts += 1
                    harv_acc += e_in
                    e_cap += e_in
                    if e_cap > e_max:
                        over_acc += e_cap - e_max
                        e_cap = e_max
                    lk = min(e_cap, p_leak * dt)
                    e_cap -= lk
                    leak_acc += lk
                else:
                    harv_acc += e_in
                    load_acc += p_idle * dt
                    reg_acc += (p_term - p_idle) * dt
                    e_cap += e_in - (p_term * dt)
                    if e_cap > e_max:
                        over_acc += e_cap - e_max
                        e_cap = e_max
                    lk = min(e_cap, p_leak * dt)
                    e_cap -= lk
                    leak_acc += lk
        else:
            # Active burst segment
            if burst_failed[bid]:
                e_in = p_h * dt
                harv_acc += e_in
                e_cap += e_in
                if e_cap > e_max:
                    over_acc += e_cap - e_max
                    e_cap = e_max
                lk = min(e_cap, p_leak * dt)
                e_cap -= lk
                leak_acc += lk
            else:
                if not awake:
                    was_booted = ever_booted
                    if (
                        e_start <= e_max + 1e-12
                        and e_cap >= e_start - 1e-12
                        and (e_cap - e_boot) >= e_min - 1e-12
                    ):
                        e_cap -= e_boot
                        boot_acc += e_boot
                        awake = True
                        ever_booted = True
                        boots += 1
                    else:
                        burst_failed[bid] = True
                        if not was_booted:
                            burst_cold_miss[bid] = True
                        e_in = p_h * dt
                        harv_acc += e_in
                        e_cap += e_in
                        if e_cap > e_max:
                            over_acc += e_cap - e_max
                            e_cap = e_max
                        lk = min(e_cap, p_leak * dt)
                        e_cap -= lk
                        leak_acc += lk
                        v_now = math.sqrt(max(0.0, 2.0 * e_cap / c_f))
                        traj.append((b, v_now, v_now))
                        continue

                p_term = p_act / eta
                v_a = math.sqrt(max(0.0, 2.0 * e_cap / c_f))
                e_in = p_h * dt
                e_out_tot = (p_term + p_leak) * dt
                e_end_raw = e_cap + e_in - e_out_tot
                v_b = math.sqrt(max(0.0, 2.0 * min(e_max, max(0.0, e_end_raw)) / c_f))
                i_a = p_term / v_a if v_a > 0.0 else float("inf")
                i_b = p_term / v_b if v_b > 0.0 else float("inf")

                if (
                    v_a < v_min_eff - 1e-12
                    or i_a > i_max_a + 1e-12
                    or e_end_raw < e_min - 1e-12
                    or i_b > i_max_a + 1e-12
                ):
                    awake = False
                    brownouts += 1
                    burst_failed[bid] = True
                    harv_acc += e_in
                    e_cap += e_in
                    if e_cap > e_max:
                        over_acc += e_cap - e_max
                        e_cap = e_max
                    lk = min(e_cap, p_leak * dt)
                    e_cap -= lk
                    leak_acc += lk
                else:
                    burst_obs_s[bid] += dt
                    harv_acc += e_in
                    load_acc += p_act * dt
                    reg_acc += (p_term - p_act) * dt
                    e_cap += e_in - (p_term * dt)
                    if e_cap > e_max:
                        over_acc += e_cap - e_max
                        e_cap = e_max
                    lk = min(e_cap, p_leak * dt)
                    e_cap -= lk
                    leak_acc += lk

        v_now = math.sqrt(max(0.0, 2.0 * e_cap / c_f))
        traj.append((b, v_now, v_now))

    # Closed accounting check
    lhs = e_init + harv_acc
    rhs = e_cap + load_acc + boot_acc + reg_acc + leak_acc + over_acc
    if abs(lhs - rhs) > 1e-10:
        raise EnergyConservationError(f"Analytical solver ledger mismatch: {lhs} vs {rhs}")

    succ = part = miss = cold_m = op_m = intr = 0
    win_sched = win_succ = win_op_m = win_cold_m = win_intr = win_part = 0
    for idx, (b0, b1, comp) in enumerate(bursts):
        starts_in_win = (win_s - 1e-12 <= b0 < win_e - 1e-12) and (win_e - win_s > 0.0)
        inside_win = starts_in_win and (b1 <= win_e + 1e-12) and comp
        if comp and (not burst_failed[idx]) and burst_obs_s[idx] >= (b1 - b0) - 1e-10 and (not starts_in_win or inside_win):
            succ += 1
            burst_state[idx] = "succ"
        elif not comp or (starts_in_win and not inside_win):
            part += 1
            burst_state[idx] = "part"
        elif burst_obs_s[idx] > 1e-12:
            intr += 1
            burst_state[idx] = "intr"
        else:
            miss += 1
            burst_state[idx] = "miss"
            if burst_cold_miss[idx]:
                cold_m += 1
            else:
                op_m += 1
        if starts_in_win:
            win_sched += 1
            if burst_state[idx] == "succ":
                win_succ += 1
            elif burst_state[idx] == "part":
                win_part += 1
            elif burst_state[idx] == "intr":
                win_intr += 1
            elif burst_cold_miss[idx]:
                win_cold_m += 1
            else:
                win_op_m += 1

    win_rate = (win_succ / win_sched) if win_sched > 0 else None
    if win_rate is None or win_sched == 0 or win_succ == 0 or win_rate < 0.05:
        cls_out: PulseQualificationClass = "INSUFFICIENT"
    elif win_succ == win_sched and win_op_m == 0 and win_cold_m == 0 and win_intr == 0 and win_part == 0 and brownouts == 0:
        cls_out = "QUALIFIED"
    elif win_cold_m > 0 and win_part == 0 and win_op_m == 0 and win_intr == 0 and brownouts == 0 and win_rate >= 0.90:
        cls_out = "QUALIFIED_WITH_WARMUP"
    elif win_part > 0 and win_cold_m == 0 and win_op_m == 0 and win_intr == 0 and brownouts == 0:
        cls_out = "PARTIAL_WINDOW"
    else:
        cls_out = "DEGRADED"

    v_fin = math.sqrt(max(0.0, 2.0 * e_cap / c_f))
    return ReferenceResult(
        solver_name="analytical_ideal_capacitor",
        successful_bursts=succ,
        partial_end_bursts=part,
        missed_bursts=miss,
        cold_start_missed_bursts=cold_m,
        operational_missed_bursts=op_m,
        interrupted_bursts=intr,
        brownout_count=brownouts,
        cold_boots=boots,
        load_delivered_mj=load_acc * 1000.0,
        startup_energy_mj=boot_acc * 1000.0,
        regulator_loss_mj=reg_acc * 1000.0,
        esr_loss_mj=0.0,
        leakage_mj=leak_acc * 1000.0,
        overflow_mj=over_acc * 1000.0,
        final_buffer_energy_mj=e_cap * 1000.0,
        final_voltage_v=v_fin,
        classification=cls_out,
        trajectory=traj,
    )


def independent_rk4_esr_solve(
    *,
    target: LoadTarget,
    duration_s: float,
    harvest_intervals: Sequence[Tuple[float, float, float]],
    buf: ElectricalBufferConfig,
    initial_buffer_soc: float = 0.0,
    precharged_already_awake: bool = True,
    constant_current_a: Optional[float] = None,
    rk4_dt_s: float = 0.00025,
) -> ReferenceResult:
    """Independent 4th-order Runge-Kutta ODE reference solver for ESR + current/power loads."""
    c_f = buf.capacitance_f
    r_esr = buf.esr_ohm
    eta = buf.regulator_efficiency
    i_max_a = buf.max_discharge_current_ma / 1000.0
    v_min_eff = max(target.min_operating_voltage_v, buf.v_min_cutoff_v)
    v_start_eff = max(target.startup_voltage_v, v_min_eff)

    e_max = 0.5 * c_f * (buf.v_max_v ** 2)
    e_min = 0.5 * c_f * (v_min_eff ** 2)
    e_boot = target.startup_cost_mj / 1000.0
    e_start = max(0.5 * c_f * (v_start_eff ** 2), e_min + e_boot)

    e_init = initial_buffer_soc * e_max
    e_cap = e_init
    awake = precharged_already_awake and (e_cap >= e_start - 1e-12) and (e_start <= e_max + 1e-12)
    ever_booted = awake

    p_leak = buf.leakage_power_mw * 1e-3
    bursts = _independent_burst_schedule(
        target.resolved_burst_duration_s, target.resolved_repetition_interval_s, duration_s
    )

    pts = {0.0, duration_s}
    for h0, h1, _ in harvest_intervals:
        if 0.0 <= h0 <= duration_s:
            pts.add(h0)
        if 0.0 <= h1 <= duration_s:
            pts.add(h1)
    for b0, b1, _ in bursts:
        pts.add(b0)
        pts.add(b1)
    grid = sorted(pts)

    harv_acc = 0.0
    load_acc = 0.0
    boot_acc = 0.0
    reg_acc = 0.0
    esr_acc = 0.0
    leak_acc = 0.0
    over_acc = 0.0
    boots = 0
    brownouts = 0

    burst_failed = [False] * len(bursts)
    burst_obs_s = [0.0] * len(bursts)
    burst_cold_miss = [False] * len(bursts)
    traj: List[Tuple[float, float, float]] = [
        (0.0, math.sqrt(2.0 * e_cap / c_f), math.sqrt(2.0 * e_cap / c_f))
    ]

    def _term_rates(
        e_val: float, p_load_w: float, use_const_current: bool
    ) -> Tuple[bool, float, float, float, float]:
        """Return (ok, i_a, v_term, esr_w, reg_w) for constant-power or constant-current."""
        v_oc = math.sqrt(max(0.0, 2.0 * e_val / c_f))
        if v_oc < v_min_eff - 1e-12:
            return False, 0.0, v_oc, 0.0, 0.0
        if use_const_current and constant_current_a is not None:
            i_a = constant_current_a
            v_term = v_oc - i_a * r_esr
            if i_a > i_max_a + 1e-12 or v_term < v_min_eff - 1e-12:
                return False, i_a, v_term, (i_a ** 2) * r_esr, 0.0
            p_term = v_term * i_a
            p_deliv = p_term * eta
            return True, i_a, v_term, (i_a ** 2) * r_esr, p_term - p_deliv
        if p_load_w <= 0.0:
            return True, 0.0, v_oc, 0.0, 0.0
        p_term = p_load_w / eta
        disc = (v_oc ** 2) - 4.0 * r_esr * p_term
        if disc < 0.0:
            return False, i_max_a, 0.0, 0.0, p_term - p_load_w
        i_a = (2.0 * p_term) / (v_oc + math.sqrt(disc))
        v_term = v_oc - i_a * r_esr
        if i_a > i_max_a + 1e-12 or v_term < v_min_eff - 1e-12:
            return False, i_a, v_term, (i_a ** 2) * r_esr, p_term - p_load_w
        return True, i_a, v_term, (i_a ** 2) * r_esr, p_term - p_load_w

    for a, b in zip(grid[:-1], grid[1:]):
        dt_seg = b - a
        if dt_seg <= 1e-12:
            continue
        mid = 0.5 * (a + b)
        p_h = sum(pw for s, e, pw in harvest_intervals if s <= mid < e) * 1e-3
        bid = next((i for i, (b0, b1, _) in enumerate(bursts) if b0 <= mid < b1), -1)

        n_rk = max(1, int(math.ceil(dt_seg / rk4_dt_s)))
        h = dt_seg / n_rk

        for step in range(n_rk):
            t_cur = a + (step + 1) * h
            if bid >= 0 and burst_failed[bid]:
                p_load = 0.0
                active_mode = False
            elif bid >= 0:
                if not awake:
                    was_booted = ever_booted
                    if e_start <= e_max + 1e-12 and e_cap >= e_start - 1e-12 and (e_cap - e_boot) >= e_min - 1e-12:
                        e_cap -= e_boot
                        boot_acc += e_boot
                        awake = True
                        ever_booted = True
                        boots += 1
                    else:
                        burst_failed[bid] = True
                        if not was_booted:
                            burst_cold_miss[bid] = True
                        p_load = 0.0
                        active_mode = False
                        # Fall through to OFF harvest+leak
                if not burst_failed[bid]:
                    p_load = target.active_power_mw * 1e-3
                    active_mode = True
            else:
                if not awake:
                    if e_start <= e_max + 1e-12 and e_cap >= e_start - 1e-12 and (e_cap - e_boot) >= e_min - 1e-12:
                        e_cap -= e_boot
                        boot_acc += e_boot
                        awake = True
                        ever_booted = True
                        boots += 1
                p_load = (target.idle_power_mw * 1e-3) if awake else 0.0
                active_mode = awake and (p_load > 0.0)

            if not awake or (bid >= 0 and burst_failed[bid]):
                e_in = p_h * h
                harv_acc += e_in
                e_cap += e_in
                if e_cap > e_max:
                    over_acc += e_cap - e_max
                    e_cap = e_max
                lk = min(e_cap, p_leak * h)
                e_cap -= lk
                leak_acc += lk
                if bid < 0 and not awake and e_start <= e_max + 1e-12 and e_cap >= e_start - 1e-12 and (e_cap - e_boot) >= e_min - 1e-12:
                    e_cap -= e_boot
                    boot_acc += e_boot
                    awake = True
                    ever_booted = True
                    boots += 1
                continue

            if not active_mode:
                e_in = p_h * h
                harv_acc += e_in
                e_cap += e_in
                if e_cap > e_max:
                    over_acc += e_cap - e_max
                    e_cap = e_max
                lk = min(e_cap, p_leak * h)
                e_cap -= lk
                leak_acc += lk
                if math.sqrt(max(0.0, 2.0 * e_cap / c_f)) < v_min_eff - 1e-12:
                    awake = False
                    brownouts += 1
                continue

            # RK4 integration of dE_cap/dt = P_h - P_leak - (P_deliv + P_reg + P_esr)
            use_cc = (constant_current_a is not None) and (bid >= 0)

            def _deriv(e_val: float) -> Tuple[bool, float, float, float, float]:
                ok, _, _, esr_w, reg_w = _term_rates(e_val, p_load, use_cc)
                if not ok:
                    return False, 0.0, 0.0, 0.0, 0.0
                deliv_w = (
                    (math.sqrt(2.0 * e_val / c_f) - constant_current_a * r_esr) * constant_current_a * eta
                    if use_cc and constant_current_a is not None
                    else p_load
                )
                return True, p_h - p_leak - (deliv_w + reg_w + esr_w), deliv_w, reg_w, esr_w

            ok1, k1, d1, r1, e1 = _deriv(e_cap)
            ok2, k2, d2, r2, e2 = _deriv(max(0.0, e_cap + 0.5 * h * k1)) if ok1 else (False, 0, 0, 0, 0)
            ok3, k3, d3, r3, e3 = _deriv(max(0.0, e_cap + 0.5 * h * k2)) if ok2 else (False, 0, 0, 0, 0)
            ok4, k4, d4, r4, e4 = _deriv(max(0.0, e_cap + h * k3)) if ok3 else (False, 0, 0, 0, 0)

            if not (ok1 and ok2 and ok3 and ok4):
                awake = False
                brownouts += 1
                if bid >= 0:
                    burst_failed[bid] = True
                e_in = p_h * h
                harv_acc += e_in
                e_cap += e_in
                if e_cap > e_max:
                    over_acc += e_cap - e_max
                    e_cap = e_max
                lk = min(e_cap, p_leak * h)
                e_cap -= lk
                leak_acc += lk
                continue

            e_next_raw = e_cap + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            ok_end, _, _, _, _ = _term_rates(min(e_max, max(0.0, e_next_raw)), p_load, use_cc)
            if e_next_raw < e_min - 1e-12 or not ok_end:
                awake = False
                brownouts += 1
                if bid >= 0:
                    burst_failed[bid] = True
                e_in = p_h * h
                harv_acc += e_in
                e_cap += e_in
                if e_cap > e_max:
                    over_acc += e_cap - e_max
                    e_cap = e_max
                lk = min(e_cap, p_leak * h)
                e_cap -= lk
                leak_acc += lk
                continue

            # Step succeeded cleanly
            e_in = p_h * h
            deliv_step = (h / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)
            reg_step = (h / 6.0) * (r1 + 2.0 * r2 + 2.0 * r3 + r4)
            esr_step = (h / 6.0) * (e1 + 2.0 * e2 + 2.0 * e3 + e4)
            lk_step = p_leak * h

            harv_acc += e_in
            load_acc += deliv_step
            reg_acc += reg_step
            esr_acc += esr_step
            leak_acc += lk_step
            e_cap = e_next_raw
            if e_cap > e_max:
                over_acc += e_cap - e_max
                e_cap = e_max
            if bid >= 0:
                burst_obs_s[bid] += h

        v_oc_end = math.sqrt(max(0.0, 2.0 * e_cap / c_f))
        in_active_b = (bid >= 0 and not burst_failed[bid])
        ok_t, _, v_t_end, _, _ = _term_rates(
            e_cap,
            (target.active_power_mw * 1e-3) if in_active_b else 0.0,
            (constant_current_a is not None and in_active_b),
        )
        traj.append((b, v_oc_end, v_t_end if ok_t else v_oc_end))

    lhs = e_init + harv_acc
    rhs = e_cap + load_acc + boot_acc + reg_acc + esr_acc + leak_acc + over_acc
    if abs(lhs - rhs) > 1e-9:
        raise EnergyConservationError(f"RK4 reference ledger mismatch: {lhs} vs {rhs}")

    succ = part = miss = cold_m = op_m = intr = 0
    for idx, (b0, b1, comp) in enumerate(bursts):
        if comp and (not burst_failed[idx]) and burst_obs_s[idx] >= (b1 - b0) - 1e-9:
            succ += 1
        elif not comp:
            part += 1
        elif burst_obs_s[idx] > 1e-12:
            intr += 1
        else:
            miss += 1
            if burst_cold_miss[idx]:
                cold_m += 1
            else:
                op_m += 1

    rate = succ / len(bursts) if bursts else None
    if rate is None or succ == 0 or rate < 0.05:
        cls_out: PulseQualificationClass = "INSUFFICIENT"
    elif succ == len(bursts) and op_m == 0 and cold_m == 0 and intr == 0 and part == 0 and brownouts == 0:
        cls_out = "QUALIFIED"
    elif cold_m > 0 and part == 0 and op_m == 0 and intr == 0 and brownouts == 0 and rate >= 0.90:
        cls_out = "QUALIFIED_WITH_WARMUP"
    elif part > 0 and cold_m == 0 and op_m == 0 and intr == 0 and brownouts == 0:
        cls_out = "PARTIAL_WINDOW"
    else:
        cls_out = "DEGRADED"

    v_fin = math.sqrt(max(0.0, 2.0 * e_cap / c_f))
    return ReferenceResult(
        solver_name="independent_rk4_reference",
        successful_bursts=succ,
        partial_end_bursts=part,
        missed_bursts=miss,
        cold_start_missed_bursts=cold_m,
        operational_missed_bursts=op_m,
        interrupted_bursts=intr,
        brownout_count=brownouts,
        cold_boots=boots,
        load_delivered_mj=load_acc * 1000.0,
        startup_energy_mj=boot_acc * 1000.0,
        regulator_loss_mj=reg_acc * 1000.0,
        esr_loss_mj=esr_acc * 1000.0,
        leakage_mj=leak_acc * 1000.0,
        overflow_mj=over_acc * 1000.0,
        final_buffer_energy_mj=e_cap * 1000.0,
        final_voltage_v=v_fin,
        classification=cls_out,
        trajectory=traj,
    )
