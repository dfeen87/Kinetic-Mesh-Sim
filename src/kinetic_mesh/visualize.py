"""Matplotlib 5-layer energy waterfall chart separating useful, retained, and loss buckets (V2)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kinetic_mesh.models import EnergyBudgetResult, LoadTarget, PulseResolvedReport
from kinetic_mesh.pulse import PulseTraceData

if TYPE_CHECKING:
    from kinetic_mesh.calibration import AdmissibleParameterSet, HeldOutValidationReport
    from kinetic_mesh.certified_runtime import FourWaySchedulerComparison
    from kinetic_mesh.durability import DurabilityComparisonReport
    from kinetic_mesh.optimizer import OptimizationReport, UncertaintyOptimizationReport
    from kinetic_mesh.scheduler import SchedulerComparisonReport


def plot_energy_waterfall(
    result: EnergyBudgetResult,
    output_path: str | Path = "outputs/energy_waterfall.png",
) -> Path:
    """Render a two-panel conversion & closed electrical energy accounting waterfall chart.

    Clearly distinguishes:
      (a) Useful energy: direct sensor bypass + regulated offload output
      (b) Retained/stored energy: supercapacitor + micro-battery reserve at session end
      (c) Actual losses: rectification, routing, storage/PMU, intake, and DC-DC regulation
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_mech, ax_wf) = plt.subplots(
        1,
        2,
        figsize=(15.0, 6.5),
        gridspec_kw={"width_ratios": [1.0, 2.5]},
        dpi=180,
    )
    fig.patch.set_facecolor("#fafafa")

    # --- Panel 1: Electromechanical Coupling (Mechanical Input -> Raw Electrical) ---
    mech_mj = result.total_mechanical_input_j * 1000.0
    teng_mj = result.teng_raw_j * 1000.0
    piezo_mj = result.piezo_raw_j * 1000.0
    raw_mj = result.total_raw_harvested_j * 1000.0

    ax_mech.bar(
        ["Transducer\nMech Input"],
        [mech_mj],
        color="#64748b",
        width=0.52,
        edgecolor="#334155",
        linewidth=0.8,
    )
    ax_mech.bar(
        ["Raw Harvested\n(TENG + Piezo)"],
        [teng_mj],
        color="#0284c7",
        width=0.52,
        label=f"TENG ({teng_mj:.1f} mJ)",
        edgecolor="#0369a1",
        linewidth=0.8,
    )
    ax_mech.bar(
        ["Raw Harvested\n(TENG + Piezo)"],
        [piezo_mj],
        bottom=[teng_mj],
        color="#2563eb",
        width=0.52,
        label=f"PVDF Piezo ({piezo_mj:.1f} mJ)",
        edgecolor="#1d4ed8",
        linewidth=0.8,
    )
    ax_mech.set_title("Layer 1 -> 2: Electromechanical Coupling", fontsize=11, fontweight="bold", pad=10)
    ax_mech.set_ylabel("Session Energy (mJ)", fontsize=10)
    ax_mech.grid(axis="y", linestyle="--", alpha=0.35)
    ax_mech.set_axisbelow(True)
    ax_mech.text(
        0,
        mech_mj * 1.02 if mech_mj > 0 else 0.1,
        f"{mech_mj:.1f} mJ\n({mech_mj / result.duration_s:.2f} mW)",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color="#1e293b",
    )
    coup_pct = (raw_mj / mech_mj * 100.0) if mech_mj > 0 else 0.0
    ax_mech.text(
        1,
        raw_mj + max(mech_mj * 0.03, 0.5),
        f"{raw_mj:.1f} mJ\n({coup_pct:.2f}% eff)",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color="#1e3a8a",
    )
    ax_mech.set_ylim(0, max(mech_mj * 1.24, 1.0))
    ax_mech.legend(loc="upper right", fontsize=8, frameon=True)

    # --- Panel 2: Closed Electrical Waterfall (Raw = Useful + Retained + Actual Losses) ---
    rect_loss = result.waterfall_losses_mj["rectification_and_clamp_mj"]
    route_loss = result.waterfall_losses_mj["bus_and_coupler_routing_mj"]
    store_loss = result.waterfall_losses_mj["storage_and_pmu_loss_mj"]
    intake_loss = result.waterfall_losses_mj["transfer_board_intake_mj"]
    reg_loss = result.waterfall_losses_mj["dcdc_regulation_mj"]

    bypass_mj = result.useful_bypass_j * 1000.0
    retained_mj = result.retained_stored_j * 1000.0
    reg_out_mj = result.regulated_output_j * 1000.0
    useful_total_mj = result.useful_energy_j * 1000.0
    losses_total_mj = result.total_electrical_losses_j * 1000.0

    steps: List[Tuple[str, float, float, str, str]] = [
        ("Raw\nHarvested", 0.0, raw_mj, "#2563eb", "raw"),
        ("Rectify &\nClamp Loss", raw_mj - rect_loss, rect_loss, "#ef4444", "loss"),
        ("Bus & Coupler\nLoss", raw_mj - rect_loss - route_loss, route_loss, "#f97316", "loss"),
        (
            "Storage/PMU\nLoss",
            raw_mj - rect_loss - route_loss - store_loss,
            store_loss,
            "#f59e0b",
            "loss",
        ),
        (
            f"Transfer ({result.offload_mode})\nLoss",
            raw_mj - rect_loss - route_loss - store_loss - intake_loss,
            intake_loss,
            "#e11d48",
            "loss",
        ),
        (
            "DC-DC Reg\nLoss",
            useful_total_mj + retained_mj,
            reg_loss,
            "#be123c",
            "loss",
        ),
        (
            "Retained\nStorage",
            useful_total_mj,
            retained_mj,
            "#6366f1",
            "retained",
        ),
        (
            "Wearable Bypass\n(On-Shoe Rail)",
            reg_out_mj,
            bypass_mj,
            "#0d9488",
            "useful_part",
        ),
        (
            "Board Regulated\n(Offload Rail)",
            0.0,
            reg_out_mj,
            "#16a34a",
            "useful_part",
        ),
    ]

    labels = [s[0] for s in steps]
    bottoms = [s[1] for s in steps]
    heights = [s[2] for s in steps]
    colors = [s[3] for s in steps]
    kinds = [s[4] for s in steps]

    x = list(range(len(steps)))
    ax_wf.bar(x, heights, bottom=bottoms, color=colors, width=0.58, edgecolor="#1e293b", linewidth=0.7)

    # Connector lines tracing the closed accounting cascade
    levels = [
        raw_mj,
        raw_mj - rect_loss,
        raw_mj - rect_loss - route_loss,
        raw_mj - rect_loss - route_loss - store_loss,
        raw_mj - rect_loss - route_loss - store_loss - intake_loss,
        useful_total_mj + retained_mj,
        useful_total_mj,
        reg_out_mj,
    ]
    for idx, lvl in enumerate(levels):
        ax_wf.plot([idx + 0.29, idx + 0.71], [lvl, lvl], color="#475569", linestyle=":", linewidth=1.0)

    headroom = max(raw_mj * 0.22, 1.0)
    ax_wf.set_ylim(0, max(raw_mj + headroom, 1.0))
    for idx, (_, btm, h, _, kind) in enumerate(steps):
        top = btm + h
        if kind == "raw":
            txt = f"{h:.1f} mJ\n({h / result.duration_s:.2f} mW)"
        elif kind == "loss":
            txt = f"-{h:.1f} mJ"
        elif kind == "retained":
            txt = f"Retained\n{h:.1f} mJ"
        elif idx == len(steps) - 2:
            txt = f"+{h:.1f} mJ\n({result.wearable_rail_avg_power_mw:.2f} mW)"
        else:
            txt = f"+{h:.1f} mJ\n({result.board_rail_window_avg_power_mw:.2f} mW\nwin)"
        ax_wf.text(
            idx,
            top + headroom * 0.06,
            txt,
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold" if kind in ("raw", "useful_part", "retained") else "normal",
            color="#0f172a",
        )

    ax_wf.set_xticks(x)
    ax_wf.set_xticklabels(labels, fontsize=8.0)
    ax_wf.set_title(
        f"Layers 2 -> 5 Closed Ledger | Useful: {useful_total_mj:.1f} mJ ({result.useful_avg_power_mw:.2f} mW) "
        f"| Retained: {retained_mj:.1f} mJ | Losses: {losses_total_mj:.1f} mJ",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax_wf.set_ylabel("Energy (mJ)", fontsize=10)
    ax_wf.grid(axis="y", linestyle="--", alpha=0.35)
    ax_wf.set_axisbelow(True)

    fig.suptitle(
        f"Kinetic-Mesh-Sim V2 — Profile: {result.profile.name} "
        f"| Offload: {result.offload_mode} | State: {result.fault_state} | Duration: {result.duration_s:.0f} s",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "V2 closed conservation ledger (assumed/literature parameters; not empirical bench data).",
        ha="center",
        fontsize=8.5,
        color="#475569",
    )
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.93))
    fig.savefig(out_file, dpi=180)
    plt.close(fig)
    return out_file


def plot_pulse_timeline(
    report: PulseResolvedReport,
    trace: PulseTraceData,
    target: LoadTarget,
    output_path: str | Path = "outputs/pulse_qualification.png",
    title_prefix: str = "",
) -> Path:
    """Plot harvest pulses, load demand bursts, buffer V_oc/V_term, SoC, and missed bursts."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(4, 1, figsize=(13.5, 9.5), sharex=True, dpi=180)
    fig.patch.set_facecolor("#fafafa")
    ax_harv, ax_load, ax_volt, ax_soc = axes

    t = trace.times_s
    # 1. Harvest Pulses (mW)
    ax_harv.step(t, trace.harvest_power_mw, where="post", color="#0284c7", linewidth=1.0, label="Harvest Input (mW)")
    ax_harv.set_ylabel("Harvest (mW)", fontsize=9.5)
    ax_harv.set_title("1. Intermittent Kinetic / Offload Harvest Pulses", fontsize=10.5, fontweight="bold", loc="left")
    ax_harv.grid(True, linestyle="--", alpha=0.35)
    ax_harv.legend(loc="upper right", fontsize=8.5)

    # 2. Load Demand Bursts (mW) + Missed/Interrupted Markers
    ax_load.step(t, trace.load_demand_mw, where="post", color="#ea580c", linewidth=1.0, label="Active/Idle Load (mW)")
    if trace.missed_burst_times_s:
        ax_load.scatter(
            trace.missed_burst_times_s,
            [target.active_power_mw * 0.95] * len(trace.missed_burst_times_s),
            marker="x",
            s=36,
            color="#dc2626",
            zorder=5,
            label=f"Missed Bursts ({report.missed_bursts})",
        )
    if trace.interrupted_burst_times_s:
        ax_load.scatter(
            trace.interrupted_burst_times_s,
            [target.active_power_mw * 0.85] * len(trace.interrupted_burst_times_s),
            marker="^",
            s=38,
            color="#9333ea",
            zorder=5,
            label=f"Interrupted ({report.interrupted_bursts})",
        )
    ax_load.set_ylabel("Load (mW)", fontsize=9.5)
    ax_load.set_title(
        f"2. Pulse-Resolved Load Demand ({target.name}: {target.active_power_mw:.2f} mW @ "
        f"{target.resolved_burst_duration_s * 1000:.1f} ms / {target.resolved_repetition_interval_s:.2f} s)",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
    )
    ax_load.grid(True, linestyle="--", alpha=0.35)
    ax_load.legend(loc="upper right", fontsize=8.5)

    # 3. Buffer Voltage (V_oc vs V_term) & Thresholds
    ax_volt.plot(t, trace.v_oc_v, color="#1e3a8a", linewidth=1.1, label="Buffer V_oc (V)")
    ax_volt.plot(t, trace.v_term_v, color="#0d9488", linewidth=0.9, alpha=0.85, label="Terminal V_term (V, w/ ESR sag)")
    ax_volt.axhline(target.startup_voltage_v, color="#16a34a", linestyle="--", linewidth=1.0, label=f"V_start ({target.startup_voltage_v:.2f} V)")
    ax_volt.axhline(target.min_operating_voltage_v, color="#dc2626", linestyle=":", linewidth=1.2, label=f"V_min ({target.min_operating_voltage_v:.2f} V)")
    if trace.missed_burst_times_s:
        ax_volt.scatter(
            trace.missed_burst_times_s,
            [target.min_operating_voltage_v] * len(trace.missed_burst_times_s),
            marker="x",
            s=28,
            color="#dc2626",
            zorder=5,
        )
    ax_volt.set_ylabel("Voltage (V)", fontsize=9.5)
    ax_volt.set_title(
        f"3. Capacitor Voltage & ESR Sag (C={report.buffer_capacitance_f * 1000:.2f} mF, "
        f"ESR={report.buffer_esr_ohm:.2f} ohm, Max Sag={report.max_voltage_sag_v:.3f} V)",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
    )
    ax_volt.grid(True, linestyle="--", alpha=0.35)
    ax_volt.legend(loc="upper right", fontsize=8.0, ncol=2)

    # 4. State of Charge (%)
    soc_pct = [s * 100.0 for s in trace.soc]
    ax_soc.plot(t, soc_pct, color="#6366f1", linewidth=1.2, label="Buffer SoC (%)")
    ax_soc.fill_between(t, 0.0, soc_pct, color="#6366f1", alpha=0.14)
    ax_soc.set_ylabel("SoC (%)", fontsize=9.5)
    ax_soc.set_xlabel("Time (s)", fontsize=10)
    ax_soc.set_ylim(-2.0, 105.0)
    ax_soc.set_title(
        f"4. Buffer SoC & Outcome [{report.classification}] — Succ: {report.successful_bursts}/{report.total_scheduled_bursts} | "
        f"Brownouts: {report.brownout_count} | Reg Loss: {report.regulator_loss_mj:.3f} mJ | ESR Loss: {report.esr_loss_mj:.3f} mJ",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
    )
    ax_soc.grid(True, linestyle="--", alpha=0.35)
    ax_soc.legend(loc="upper right", fontsize=8.5)

    header = f"{title_prefix} — " if title_prefix else ""
    fig.suptitle(
        f"{header}Pulse-Resolved Load Qualification ({target.name} | Rail: {target.rail})",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.008,
        "Event-driven electrical simulation (assumed/literature parameters; bench validation required).",
        ha="center",
        fontsize=8.5,
        color="#475569",
    )
    fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.96))
    fig.savefig(out_file, dpi=180)
    plt.close(fig)
    return out_file


def plot_scheduler_comparison(
    report: "SchedulerComparisonReport",
    output_path: str | Path = "outputs/scheduler_comparison.png",
) -> Path:
    """Plot SoC evolution, brownout instants, and workload outcome comparison for V3 schedulers."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_soc, ax_bar) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=180)
    fig.patch.set_facecolor("#fafafa")

    fx = report.fixed
    ad = report.energy_aware

    if fx.trace_times_s:
        ax_soc.plot(
            fx.trace_times_s,
            [s * 100.0 for s in fx.trace_soc],
            color="#dc2626",
            linewidth=1.1,
            alpha=0.85,
            label=f"FixedPeriodic SoC ({fx.brownout_count} brownouts)",
        )
    if ad.trace_times_s:
        ax_soc.plot(
            ad.trace_times_s,
            [s * 100.0 for s in ad.trace_soc],
            color="#0284c7",
            linewidth=1.3,
            label=f"EnergyAware SoC ({ad.brownout_count} brownouts)",
        )
    if fx.brownout_times_s:
        ax_soc.scatter(
            fx.brownout_times_s,
            [5.0] * len(fx.brownout_times_s),
            marker="x",
            s=32,
            color="#991b1b",
            zorder=5,
            label="Fixed Brownouts",
        )
    if ad.brownout_times_s:
        ax_soc.scatter(
            ad.brownout_times_s,
            [10.0] * len(ad.brownout_times_s),
            marker="^",
            s=32,
            color="#0369a1",
            zorder=5,
            label="Adaptive Brownouts",
        )
    ax_soc.set_title("1. Physical Buffer SoC & Hardware Brownouts", fontsize=10.5, fontweight="bold")
    ax_soc.set_xlabel("Time (s)", fontsize=9.5)
    ax_soc.set_ylabel("Buffer SoC (%)", fontsize=9.5)
    ax_soc.set_ylim(-2.0, 105.0)
    ax_soc.grid(True, linestyle="--", alpha=0.35)
    ax_soc.legend(loc="upper right", fontsize=8.0)

    categories = ["Deadlines\nMet", "Shed", "Interrupted\n(Brownout)"]
    fx_vals = [fx.deadlines_met, fx.tasks_shed, fx.tasks_interrupted]
    ad_vals = [ad.deadlines_met, ad.tasks_shed, ad.tasks_interrupted]
    x_pos = [0, 1, 2]
    w = 0.34
    ax_bar.bar([p - w / 2 for p in x_pos], fx_vals, width=w, color="#ef4444", label="FixedPeriodic")
    ax_bar.bar([p + w / 2 for p in x_pos], ad_vals, width=w, color="#0d9488", label="EnergyAware")
    for p, fv, av in zip(x_pos, fx_vals, ad_vals):
        ax_bar.text(p - w / 2, fv + 1, str(fv), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax_bar.text(p + w / 2, av + 1, str(av), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(categories, fontsize=9.0)
    ax_bar.set_ylabel("Task Count", fontsize=9.5)
    ax_bar.set_title(
        f"2. Task Outcomes | Priority-Weighted Work: Fixed={fx.priority_weighted_useful_work_j * 1000:.2f} vs "
        f"Adaptive={ad.priority_weighted_useful_work_j * 1000:.2f} mJ-w",
        fontsize=9.8,
        fontweight="bold",
    )
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bar.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        f"V3 Scheduler Qualification ({fx.tasks_arrived} Equal Task Arrivals | {report.duration_s:.0f} s)",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Zero-future-harvest causal capacitor/ESR physics (assumed task parameters; bench calibration pending).",
        ha="center",
        fontsize=8.3,
        color="#475569",
    )
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.93))
    fig.savefig(out_file, dpi=180)
    plt.close(fig)
    return out_file


def plot_pareto_frontier(
    report: "OptimizationReport",
    output_path: str | Path = "outputs/pareto_frontier.png",
) -> Path:
    """Plot athlete-first mass vs modeled stiffness proxy with matched baselines."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=180)
    fig.patch.set_facecolor("#fafafa")

    pf = report.pareto_frontier
    if pf:
        masses = [c.total_mass_g for c in pf]
        stiff = [c.stiffness_proxy_score for c in pf]
        sizes = [40 + 25 * c.n_zones for c in pf]
        sc = ax.scatter(
            masses,
            stiff,
            c=[c.worst_case_avg_power_mw for c in pf],
            cmap="viridis",
            s=sizes,
            edgecolors="#0f172a",
            linewidth=0.8,
            zorder=4,
            label=f"Pareto-Optimal Feasible ({len(pf)})",
        )
        fig.colorbar(sc, ax=ax, label="Worst-Case Scenario Avg Power (mW)")
        # Connect non-dominated envelope
        pts_sorted = sorted(zip(masses, stiff), key=lambda p: p[0])
        ax.plot(
            [p[0] for p in pts_sorted],
            [p[1] for p in pts_sorted],
            color="#0284c7",
            linestyle="--",
            linewidth=1.1,
            alpha=0.75,
        )

    full_b = report.matched_full_mesh_baseline
    shoe_b = report.matched_shoe_only_baseline
    ax.scatter(
        [full_b.total_mass_g],
        [full_b.stiffness_proxy_score],
        marker="s",
        s=110,
        color="#dc2626",
        edgecolors="#1e293b",
        zorder=5,
        label=f"Full 13-Zone Baseline ({full_b.total_mass_g:.0f} g, feas={full_b.feasible_all_scenarios})",
    )
    ax.scatter(
        [shoe_b.total_mass_g],
        [shoe_b.stiffness_proxy_score],
        marker="^",
        s=110,
        color="#d97706",
        edgecolors="#1e293b",
        zorder=5,
        label=f"Shoe-Only 3-Zone Baseline ({shoe_b.total_mass_g:.0f} g, feas={shoe_b.feasible_all_scenarios})",
    )
    if report.recommended_min_config is not None:
        rec = report.recommended_min_config
        ax.scatter(
            [rec.total_mass_g],
            [rec.stiffness_proxy_score],
            marker="*",
            s=220,
            color="#16a34a",
            edgecolors="#0f172a",
            zorder=6,
            label=f"Recommended Min Config ({rec.n_zones} zones, {rec.total_mass_g:.0f} g)",
        )

    ax.set_xlabel("Total Hardware Mass (g) — Zones + Shared Bus/Coupler + Storage", fontsize=10)
    ax.set_ylabel("Modeled Stiffness Burden Proxy (uncalibrated dimensionless)", fontsize=10)
    ax.set_title(
        f"V3 Athlete-First Multi-Scenario Pareto Frontier ({report.rail_target} across {len(report.scenario_names)} scenarios)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.3)
    fig.text(
        0.5,
        0.01,
        "Modeled uncalibrated stiffness/thermal proxies; multi-scenario feasible over exhaustive coupled search.",
        ha="center",
        fontsize=8.2,
        color="#475569",
    )
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.97))
    fig.savefig(out_file, dpi=180)
    plt.close(fig)
    return out_file


def plot_durability_curves(
    report: "DurabilityComparisonReport",
    output_path: str | Path = "outputs/durability_curves.png",
) -> Path:
    """Plot subsystem degradation curves, component EOL threshold, and repair vs unrepaired yield."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_comp, ax_sys) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=180)
    fig.patch.set_facecolor("#fafafa")

    snaps_u = report.unrepaired.snapshots
    snaps_r = report.modular_repair.snapshots
    cycs = [s.cycle_index for s in snaps_u]

    ax_comp.plot(cycs, [s.health_teng_encapsulation * 100 for s in snaps_u], label="TENG Encapsulation", linewidth=1.6)
    ax_comp.plot(cycs, [s.health_teng_surface * 100 for s in snaps_u], label="TENG Surface", linewidth=1.6)
    ax_comp.plot(cycs, [s.health_ankle_coupler * 100 for s in snaps_u], label="Ankle Coupler", linewidth=1.8)
    ax_comp.plot(cycs, [s.health_conductive_bus * 100 for s in snaps_u], label="Conductive Bus", linewidth=1.5)
    ax_comp.plot(cycs, [s.health_piezo_footwear * 100 for s in snaps_u], label="Piezo Footwear", linewidth=1.5)

    thresh_pct = report.unrepaired.component_eol_threshold * 100.0
    ax_comp.axhline(thresh_pct, color="#dc2626", linestyle="--", linewidth=1.2, label=f"Component EOL ({thresh_pct:.0f}%)")
    if report.unrepaired.first_eol_cycle is not None:
        ax_comp.axvline(report.unrepaired.first_eol_cycle, color="#dc2626", linestyle=":", linewidth=1.0)
    ax_comp.set_title(
        f"1. Subsystem Health (Unrepaired | 1st EOL: {report.unrepaired.first_eol_component} @ c{report.unrepaired.first_eol_cycle})",
        fontsize=10.2,
        fontweight="bold",
    )
    ax_comp.set_xlabel("Simulated Service Cycles", fontsize=9.5)
    ax_comp.set_ylabel("Normalized Health (%)", fontsize=9.5)
    ax_comp.set_ylim(0, 105)
    ax_comp.grid(True, linestyle="--", alpha=0.35)
    ax_comp.legend(loc="lower left", fontsize=8.0)

    ax_sys.plot(
        cycs,
        [s.normalized_system_useful * 100 for s in snaps_u],
        color="#dc2626",
        linewidth=1.8,
        label=f"Unrepaired (Cum: {report.unrepaired.cumulative_useful_energy_j:.1f} J)",
    )
    ax_sys.plot(
        cycs,
        [s.normalized_system_useful * 100 for s in snaps_r],
        color="#16a34a",
        linewidth=1.8,
        label=(
            f"Modular Repair (Cum: {report.modular_repair.cumulative_useful_energy_j:.1f} J | "
            f"${report.modular_repair.total_maintenance_cost_usd:.0f})"
        ),
    )
    sys_thresh = report.unrepaired.system_functional_threshold * 100.0
    ax_sys.axhline(sys_thresh, color="#475569", linestyle="--", linewidth=1.1, label=f"System Functional Threshold ({sys_thresh:.0f}%)")
    ax_sys.set_title("2. System Useful Energy Retention: Unrepaired vs Modular Repair", fontsize=10.2, fontweight="bold")
    ax_sys.set_xlabel("Simulated Service Cycles", fontsize=9.5)
    ax_sys.set_ylabel("Normalized Useful Energy (%)", fontsize=9.5)
    ax_sys.set_ylim(0, 105)
    ax_sys.grid(True, linestyle="--", alpha=0.35)
    ax_sys.legend(loc="lower left", fontsize=8.3)

    fig.suptitle(
        f"V3 Virtual Durability Lab — Profile: {report.profile_name} ({report.cycles} Synthetic Cycles)",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Uncalibrated synthetic degradation curves; NOT empirical ASTM/ISO warranted lifetime prediction.",
        ha="center",
        fontsize=8.2,
        color="#475569",
    )
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.93))
    fig.savefig(out_file, dpi=180)
    plt.close(fig)
    return out_file


def plot_v4_identifiability_and_validation(
    admissible: "AdmissibleParameterSet",
    validation: "HeldOutValidationReport",
    output_path: str | Path = "outputs/v4_identifiability_and_validation.png",
) -> Path:
    """Plot inverse parameter intervals (Theta_adm) and held-out validation prediction bands."""
    from kinetic_mesh.calibration import PARAM_BOUNDS, PARAM_NAMES

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_int, ax_val) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=180)
    fig.patch.set_facecolor("#fafafa")

    # Left: Normalized admissible intervals wrt prior domain bounds
    y_pos = list(range(len(PARAM_NAMES)))
    for idx, pname in enumerate(PARAM_NAMES):
        lo_p, hi_p = PARAM_BOUNDS[pname]
        span = hi_p - lo_p
        info = admissible.parameter_intervals[pname]
        n_nom = (info["nominal"] - lo_p) / span
        if info.get("min") is not None and info.get("max") is not None:
            n_lo = (info["min"] - lo_p) / span
            n_hi = (info["max"] - lo_p) / span
            color = "#dc2626" if info["identifiability"] == "non_identifiable" else (
                "#d97706" if info["identifiability"] == "weakly_identifiable" else "#0284c7"
            )
            ax_int.plot([n_lo * 100, n_hi * 100], [idx, idx], color=color, linewidth=5.0, alpha=0.8)
            ax_int.scatter([n_nom * 100], [idx], color="#0f172a", s=55, zorder=5)
        else:
            ax_int.scatter([n_nom * 100], [idx], color="#dc2626", marker="x", s=70, zorder=5)

    ax_int.set_yticks(y_pos)
    ax_int.set_yticklabels(
        [f"{p}\n[{admissible.parameter_intervals[p]['identifiability']}]" for p in PARAM_NAMES],
        fontsize=8.2,
    )
    ax_int.set_xlabel("Admissible Interval (% of Bounded Prior Span)", fontsize=9.5)
    ax_int.set_xlim(-3, 103)
    ax_int.set_title(
        f"1. Sampled Parameter Extrema (kappa={admissible.jacobian_condition_number:.1f}, rank={admissible.effective_rank}/{admissible.total_parameters})",
        fontsize=10.0,
        fontweight="bold",
    )
    ax_int.grid(axis="x", linestyle="--", alpha=0.35)

    # Right: Held-out harvester prediction bands vs observed energy
    h_recs = [r for r in validation.per_record_discrepancies if r["kind"] == "harvester_bus_j"]
    if h_recs:
        idxs = list(range(len(h_recs)))
        obs = [r["observed"] * 1000 for r in h_recs]
        noms = [r["nominal_pred"] * 1000 for r in h_recs]
        if all(r["admissible_interval"] is not None for r in h_recs):
            err_lo = [max(0.0, (r["nominal_pred"] - r["admissible_interval"][0]) * 1000) for r in h_recs]
            err_hi = [max(0.0, (r["admissible_interval"][1] - r["nominal_pred"]) * 1000) for r in h_recs]
            ax_val.errorbar(
                idxs,
                noms,
                yerr=[err_lo, err_hi],
                fmt="s",
                color="#0284c7",
                ecolor="#64748b",
                elinewidth=2.0,
                capsize=5,
                label="Admissible Predicted Envelope",
            )
        else:
            ax_val.scatter(idxs, noms, color="#0284c7", marker="s", s=60, label="Rejected Nominal Pred (mJ)")
        ax_val.scatter(idxs, obs, color="#dc2626", marker="o", s=70, zorder=5, label="Held-Out Observation (mJ)")
        ax_val.set_xticks(idxs)
        ax_val.set_xticklabels([r["record_id"] for r in h_recs], fontsize=8.5)
    ax_val.set_ylabel("Bus Delivered Energy (mJ)", fontsize=9.5)
    cov_str = f"{validation.admissible_interval_coverage_rate * 100:.0f}%" if validation.admissible_interval_coverage_rate is not None else "N/A (Rejected)"
    ax_val.set_title(
        f"2. Held-Out Validation Envelope (Coverage={cov_str}, OOD pts={validation.out_of_domain_points})",
        fontsize=10.0,
        fontweight="bold",
    )
    ax_val.grid(True, linestyle="--", alpha=0.35)
    ax_val.legend(loc="best", fontsize=8.5)

    fig.suptitle(
        f"V4 Inverse Identifiability & Held-Out Validation — Source: {admissible.data_source_type}",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Calibration isolated cleanly from withheld validation observations; synthetic fixture unless marked measured_bench.",
        ha="center",
        fontsize=8.2,
        color="#475569",
    )
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.93))
    fig.savefig(out_file, dpi=180)
    plt.close(fig)
    return out_file


def plot_v4_certified_study(
    sched_comp: "FourWaySchedulerComparison",
    opt_report: "UncertaintyOptimizationReport",
    output_path: str | Path = "outputs/v4_certified_study.png",
) -> Path:
    """Plot nominal-vs-uncertainty zone comparison alongside 3-way deployed runtime outcomes."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_des, ax_sched) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=180)
    fig.patch.set_facecolor("#fafafa")

    # Left: Nominal vs Uncertainty-Aware Design Wearable Contract Power & Critical Hit Rate
    labels_d: List[str] = []
    masses_d: List[float] = []
    hits_d: List[float] = []
    p_mw_d: List[float] = []
    pass_d: List[bool] = []
    colors_d: List[str] = []

    if opt_report.nominal_optimum is not None:
        n_ok = opt_report.nominal_optimum.passes_workload_contract
        labels_d.append(f"Nominal Opt\n@ Nominal")
        masses_d.append(opt_report.nominal_optimum.total_mass_g)
        hits_d.append(opt_report.nominal_optimum.critical_deadline_hit_rate * 100)
        p_mw_d.append(opt_report.nominal_optimum.worst_case_wearable_avg_mw)
        pass_d.append(n_ok)
        colors_d.append("#38bdf8")
    if opt_report.nominal_under_uncertainty_eval is not None:
        nu = opt_report.nominal_under_uncertainty_eval
        labels_d.append(f"Nominal Opt\n@ Uncertainty")
        masses_d.append(nu.total_mass_g)
        hits_d.append(nu.critical_deadline_hit_rate * 100)
        p_mw_d.append(nu.worst_case_wearable_avg_mw)
        pass_d.append(nu.passes_workload_contract)
        colors_d.append("#dc2626" if opt_report.nominal_optimum_fails_under_uncertainty else "#16a34a")
    if opt_report.recommended_uncertainty_aware is not None:
        rec = opt_report.recommended_uncertainty_aware
        labels_d.append(f"Uncertainty-Aware\n({rec.n_zones} zones)")
        masses_d.append(rec.total_mass_g)
        hits_d.append(rec.critical_deadline_hit_rate * 100)
        p_mw_d.append(rec.worst_case_wearable_avg_mw)
        pass_d.append(rec.passes_workload_contract)
        colors_d.append("#16a34a")
    if opt_report.matched_full_mesh_uncertainty_eval is not None:
        fm = opt_report.matched_full_mesh_uncertainty_eval
        labels_d.append(f"Full 13-Zone\nBaseline")
        masses_d.append(fm.total_mass_g)
        hits_d.append(fm.critical_deadline_hit_rate * 100)
        p_mw_d.append(fm.worst_case_wearable_avg_mw)
        pass_d.append(fm.passes_workload_contract)
        colors_d.append("#64748b")

    if labels_d:
        x_d = list(range(len(labels_d)))
        bars = ax_des.bar(x_d, p_mw_d, color=colors_d, width=0.52, edgecolor="#1e293b")
        y_top = max(max(p_mw_d) * 1.28, 0.05)
        for b, m_g, h_p, pmw, ok_b in zip(bars, masses_d, hits_d, p_mw_d, pass_d):
            tag = "PASS" if ok_b else "FAIL"
            ax_des.text(
                b.get_x() + b.get_width() / 2,
                pmw + y_top * 0.025,
                f"{tag}\n{pmw:.4f} mW\n{m_g:.1f}g | {h_p:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#991b1b" if not ok_b else "#0f172a",
            )
        ax_des.set_xticks(x_d)
        ax_des.set_xticklabels(labels_d, fontsize=8.3)
        ax_des.set_ylim(0, y_top)
        ax_des.set_ylabel("Worst-Case Wearable Bypass Output (mW)", fontsize=9.5)
    ax_des.set_title(
        f"1. Nominal vs Uncertainty-Aware Design [{opt_report.status}]",
        fontsize=10.2,
        fontweight="bold",
    )
    ax_des.grid(axis="y", linestyle="--", alpha=0.35)

    # Right: Scheduler comparison (Fixed vs V3 Adaptive vs V4 Certified)
    fx = sched_comp.fixed
    v3m = sched_comp.v3_energy_aware
    v4m = sched_comp.v4_certified.metrics
    cats = ["FixedPeriodic", "V3 EnergyAware", "V4 Certified"]
    w_vals = [
        fx.priority_weighted_useful_work_j * 1000,
        v3m.priority_weighted_useful_work_j * 1000,
        v4m.priority_weighted_useful_work_j * 1000,
    ]
    brns = [fx.brownout_count, v3m.brownout_count, v4m.brownout_count]
    x_s = [0, 1, 2]
    b_s = ax_sched.bar(x_s, w_vals, color=["#ef4444", "#0284c7", "#0d9488"], width=0.50, edgecolor="#1e293b")
    for b, wv, br in zip(b_s, w_vals, brns):
        ax_sched.text(
            b.get_x() + b.get_width() / 2,
            wv + max(w_vals) * 0.03,
            f"{wv:.2f} mJ-w\n({br} brn)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax_sched.set_xticks(x_s)
    ax_sched.set_xticklabels(cats, fontsize=9.0)
    ax_sched.set_ylim(0, max(max(w_vals) * 1.25, 1.0))
    ax_sched.set_ylabel("Priority-Weighted Useful Work (mJ-w)", fontsize=9.5)
    ax_sched.set_title(
        f"2. Equal-Workload Scheduler Comparison ({sched_comp.duration_s:.0f}s, {fx.tasks_arrived} tasks)",
        fontsize=10.2,
        fontweight="bold",
    )
    ax_sched.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "V4 Certified Runtime & Calibration-Uncertainty Design Qualification",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Finite checked admissible set; uncalibrated research reference prior to physical bench validation.",
        ha="center",
        fontsize=8.2,
        color="#475569",
    )
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.93))
    fig.savefig(out_file, dpi=180)
    plt.close(fig)
    return out_file
