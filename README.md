# Kinetic-Mesh-Sim

**Distributed Human-Motion Energy Harvesting | Computational Modeling, Design Optimization, Embedded Power Assurance & Governed Wearable Research**

[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/License-PolyForm_Noncommercial_1.0.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

*"I can do all things through Christ who strengthens me."* - **Philippians 4:13**

> **Original concept article:**
> Don Michael Feeney, Jr. ([ORCID: 0009-0003-1350-4160](https://orcid.org/0009-0003-1350-4160), GitHub: [`dfeen87`](https://github.com/dfeen87)),
> **"A Concept for Nike: A Distributed Human-Motion Energy System,"** June 30, 2026.
> Read the original paper on LinkedIn Pulse:
> **[https://www.linkedin.com/pulse/concept-nike-distributed-human-motion-energy-system-feeney-jr--futpe/](https://www.linkedin.com/pulse/concept-nike-distributed-human-motion-energy-system-feeney-jr--futpe/)**

## Research manuscript and evidence

**[Read the research manuscript (PAPER.pdf)](PAPER.pdf)** — *Distributed Human-Motion Energy Harvesting: Computational Modeling, Design Optimization, and Embedded Power Assurance for Wearable Systems*, Don Michael Feeney Jr.

**Paper DOI:** [10.5281/zenodo.25587947](https://doi.org/10.5281/zenodo.25587947) (Zenodo).

Kinetic-Mesh-Sim is a source-available research platform for investigating how distributed wearable harvesters, energy storage and embedded computation interact under time-varying inputs and constrained power. The package is **v0.6.0**, incorporating the optional Phase 6A–6F noncritical civilian wearable research extension. The original v0.5.0 computational archive and native ABI 5.1 remain frozen.

| Research finding | Bounded evidence |
| --- | --- |
| Finite precharged design study | 26.5 g three-zone candidate: 96/96 sampled realizations passed; 22 g comparator: 78/96. |
| Strict harvest-only qualification | `NO_FEASIBLE_DESIGN` in the stated study; finite precharged success is not energy neutrality. |
| Matched 10 s admission replay | 78/85 simulated jobs completed in each Python/C17 admission path; shared circuit executor, not independent physical validation. |
| Phase 6 advisory screen | 480 enumerated eligibility cases; two positive recommendations, zero eligibility-oracle discrepancies. |
| Compound-failure comparison | 3,072 independent reset snapshots; zero eligibility-oracle discrepancies and zero observed core semantic/state changes; no job dispatch. |
| Local host optimization | Three paired runs, byte-identical scientific outputs; observed median ratio about 12.09×, not an MCU/GPU benchmark. |

The [paper checkpoint](https://github.com/dfeen87/Kinetic-Mesh-Sim/tree/dbf53be27e006d681fe5117252f3813b7c449f9a) contains the manuscript and the [corrected Phase 6 research checkpoint](https://github.com/dfeen87/Kinetic-Mesh-Sim/tree/d993b997d0ae9a7fbaedeeac3249ac5c49b60541) preserves the exact qualified v0.5.0 research files. See [v0.6.0 version and evidence reconciliation](docs/V0_6_0_RELEASE_PREPARATION.md) for verification instructions and the explicit metadata migration.

> **Independent Research & Provenance Disclaimer:**
> This repository is an independent systems-engineering research platform and executable synthetic simulation model, source-available under the PolyForm Noncommercial License 1.0.0 (noncommercial research, education, and personal use permitted; commercial rights reserved). It is **not** affiliated with, sponsored by, or endorsed by Nike, Inc. The original 42-parameter registry carries explicit provenance metadata (`assumed` vs. `literature_range` vs. `measured` — currently **0 empirical bench measurements**). All reported engineering findings are scoped to synthetic models and host observations; physical hardware validation remains outstanding.

---

## Five-layer simulation and bounded computational qualification

Human-motion energy harvesting is intermittent and conversion-limited. **Kinetic-Mesh-Sim** implements a modeled **five-layer distributed athletic energy network** from the original concept, with numerical conservation checks and bounded computational qualification:

1. **Strict Energy Conservation (Zero Silent Clamping):** Every pipeline checkpoint and full simulation run validates `verify_conservation()`, raising `EnergyConservationError` on any over-unity stage (`output > input + EPS`, `EPS = 1e-12`), negative energy, or `NaN`/`Inf`.
2. **Closed PMU Accounting (Explicit Ledger Terms):** Direct sensor bypass (`useful_bypass_j`) and retained end-of-session storage (`stored_delta_j`) are never misclassified as storage loss. Every Joule reconciles via:
   `input_to_pmu_j == stored_delta_j + useful_bypass_j + storage_loss_j + offload_delivered_j`.
3. **Strict Fault Qualification & RFC 8259 JSON:** Unknown conductive bus names raise `ValueError`. Dual-bus severing emits finite metrics (`suit_delivered_j = 0.0`, `fault_state = "ISOLATED_TOTAL_BUS_LOSS"`) and exports via `json.dumps(..., allow_nan=False)`.
4. **Discrete Time-Stepped & Pulse-Resolved Electrical Qualification:**
   - **Causal Rail Isolation:** Wearable loads run strictly during exercise `[0, duration_s)` from `useful_bypass_j` (`0 J` if `bypass_to_sense=False`); ground-board loads run strictly during the post-exercise `[duration_s, duration_s + offload_duration_s)` offload window.
   - **Pulse-Resolved Circuit Engine ([pulse.py](src/kinetic_mesh/pulse.py) & [reference_solver.py](src/kinetic_mesh/reference_solver.py)):** Models capacitor voltage $V_{\text{oc}}(E)$, hardware cutoff `v_min_cutoff_v`, cancellation-free ESR voltage sag ($I R_{\text{esr}}$), PMIC current limits ($I_{\max}$), regulator efficiency ($\eta_{\text{reg}}$), leakage in end-of-step prediction, and individual active/idle burst schedules (e.g., BLE beacon: `15 mW` for `4 ms` every `1 s` + `3 uW` idle). Distinguishes `QUALIFIED`, `QUALIFIED_WITH_WARMUP`, `PARTIAL_WINDOW`, `DEGRADED`, and `INSUFFICIENT`, tracks partial end-of-session packets separately without mislabeling truncation as warmup, splits grid cells causally at harvest/burst edges, and cross-checks against independent analytical/RK4 reference solvers.
5. **No Force Double-Counting & Bounded Mechanical Work:** Ground-reaction forces (`heel_impact_force_n`, `forefoot_push_force_n`) and upper-limb forces are partitioned strictly with unity sums (`1.00`), bounded below `athlete_mechanical_work_budget_j`.

For a walkthrough of the original concept article, see [`docs/CONCEPT_REFERENCE.md`](docs/CONCEPT_REFERENCE.md). For full circuit equations, closed-ledger invariants, and the required bench validation protocol, see [`docs/MATHEMATICAL_MODEL.md`](docs/MATHEMATICAL_MODEL.md).

---

## Five-layer energy flow architecture (original concept, Section 7)

### Canonical Pipeline (ASCII)

```text
+---------------+    +---------------------------+    +-------------------------------+
|  Body Motion  | -> | Textile Friction & Joint  | -> | Triboelectric & Piezoelectric |
| (Gait / Cut)  |    | Deformation (Layer 1)     |    | Charge Generation (Layer 2)   |
+---------------+    +---------------------------+    +-------------------------------+
                                                                      |
                                                                      v
+------------------+    +------------------------+    +-------------------------------+
| Conductive Dual- | <- | Local Rectification &  | <- | Modular Cell Isolation &      |
| Bus Routing (L3) |    | Voltage-Clamp Buffer   |    | Non-Overlapping Force Split   |
+------------------+    +------------------------+    +-------------------------------+
         |
         v (via Magnetic Ankle Coupler + Direct Shoe Midsole Leads)
+--------------------+    +-----------------------+    +----------------------+
| Shoe-Based Hybrid  | -> | Ground Transfer Board | -> | DC-DC Regulated Rail |
| Storage & PMU (L4) |    | Direct / Inductive(L5)|    | + Sensor Bypass      |
+--------------------+    +-----------------------+    +----------------------+
  Closed PMU Ledger: input == retained_delta + useful_bypass + storage_loss + offload
```

### System Flow Diagram (Mermaid)

```mermaid
flowchart LR
    A["Body Motion"] --> B["Textile Friction & Joint Deformation"]
    B --> C["Triboelectric & Piezoelectric Charge Generation"]
    C --> D["Local Rectification & Buffering"]
    D --> E["Conductive Dual-Bus Routing"]
    E --> F["Shoe-Based Hybrid Storage & PMU"]
    F -->|Direct Sensor Bypass| H["Useful On-Shoe Sensing"]
    F -->|Offload Window| G["Transfer Board Intake (Direct / Inductive)"]
    G --> I["DC-DC Regulated Output"]
```

---

## Quickstart

### 1. Install

Requires **Python >= 3.10**:

```bash
git clone https://github.com/dfeen87/Kinetic-Mesh-Sim.git
cd Kinetic-Mesh-Sim

python -m pip install -e .
# Required for native C17 / V5 walkthrough:
make -C embedded/c17 all
```

### 2. Run the CLI Simulator

```bash
# Baseline sprinting with direct-contact offload & waterfall chart
python -m kinetic_mesh.cli --config configs/sprinting.yaml --offload direct --plot

# Sensor bypass enabled + pulse-resolved timeline plot & reproducible CSV export
python -m kinetic_mesh.cli --config configs/sprinting.yaml --bypass-to-sense --plot --pulse-plot --export-csv outputs/pulse_summary.csv --export-trace-csv outputs/ble_trace.csv

# Sweat/humidity degradation + isolated TENG cell short
python -m kinetic_mesh.cli --config configs/sweat_degraded.yaml --offload direct

# Dual-bus severed fault scenario with strict JSON output
python -m kinetic_mesh.cli --config configs/sprinting.yaml --crack-bus left_leg_bus --crack-bus right_leg_bus --json

# V3: Run integrated study (durability -> Pareto zone optimizer -> V2.2 pulse & V3 schedulers -> CRN sweep)
python -m kinetic_mesh.cli --config configs/walking.yaml --target-mw 0.12 --compare-schedulers --optimize --durability-cycles 80 --sweep 2000 --v3-study --v3-plots --seed 42

# V4.1: Run formal Z3/exhaustive verifier + calibration identifiability + uncertainty optimization + V4 plots
python -m kinetic_mesh.cli --config configs/walking.yaml --v4-verify --v4-study --v4-plots

# V5: Run Phase 5D end-to-end walkthrough (C17 + Python differential + immutable lab fixture + exports)
python -m kinetic_mesh.cli --v5-walkthrough --seed 42

# V5: Launch interactive local browser Design Studio (no cloud / no auth)
kinetic-mesh-studio
# or: python -m kinetic_mesh.cli --studio --port 8765
```

---

## Frozen V5 embedded runtime, lab integration & local Design Studio (`v0.5.0` study)

Run from a source checkout using an editable install (`python -m pip install -e .`); the Studio fixtures, YAML profiles, and native build sources are repository resources. Standalone wheel distribution is not qualified. Requires a C17 compiler supporting the 128-bit unsigned integer extension, plus Make.

> **Uncalibrated Research Reference Notice:** Zero physical hardware or human-subjects trials are claimed (`counts["measured"] == 0` across `42` tracked parameters; MCU timing/energy benchmarks are explicitly `UNAVAILABLE` under host-only HAL mocks). Full documentation lives in [`docs/V5_ENGINEERING_REPORT.md`](docs/V5_ENGINEERING_REPORT.md) and [`docs/LAB_PROTOCOLS_V5.md`](docs/LAB_PROTOCOLS_V5.md).

1. **Portable C17 Certified Runtime ([embedded/c17/](embedded/c17/Makefile), [embedded_bridge.py](src/kinetic_mesh/embedded_bridge.py)):** Implements [`schemas/embedded_contract.v5.json`](schemas/embedded_contract.v5.json) in checked `uint64_t`/`__uint128_t` integer units (`nJ`, `uV`, `uA`, `mOhm`, `uF`, `us`), HAL abstraction ([km_hal.h](embedded/c17/include/km_hal.h) + host mock), host-mock journal recovery and host-only admission benchmarks. The differential replay compares native admission against Python V4.1 while using the shared Python circuit executor; it does not qualify full native dispatch or physical hardware. See [the Phase 5.1 qualification checkpoint](docs/V5_1_QUALIFICATION.md).
2. **Laboratory Integration & HIL Replay ([lab_integration.py](src/kinetic_mesh/lab_integration.py)):** Validates `v5.lab_bundle.1.0` bundles with immutable SHA-256 raw file digests (`synthetic_walking_fixture`, negative `faulted_clipping_fixture`), rejecting missing rows, duplicates, clock drift, sensor clipping, NaNs, alignment gaps, and contradictory provenance; links directly to calibration and dual-runtime HIL replay alongside 6 `PROPOSED_PROTOCOL_NOT_EXECUTED` bench templates.
3. **Interactive Local Design Studio ([studio_server.py](src/kinetic_mesh/studio_server.py), [studio_ui.html](src/kinetic_mesh/studio_ui.html)):** Lightweight local HTTP + single-page HTML workbench routing all physics, waveforms, matched nominal-vs-uncertainty Pareto checks, durability curves, lab imports, and RFC 8259 JSON / CSV / Markdown exports through the shared engine without duplicating simulation logic.

---

## Optional Kinetic Mesh Aerospace Assurance — Phase 6A–6F research extension

**Offline synthetic civilian noncritical wearable research only.** This opt-in
companion leaves the original simulator, runtime authority and default
Engineering Studio unchanged. It is inspired by AILEE's evidence/authority
separation without coupling to AILEE or controlling any hardware. No aerospace
certification, flight-control, life-support, clinical or device-performance claims.

- Generate four matched synthetic supply fixtures and three local, noncritical task templates.
- Inspect evidence-aware advisory recommendations (every record has `authority=NONE`).
- Reproduce the 3,072 independent reset-snapshot compound-failure comparison.
- View the archived host optimization and final historical manifest reconciliation.

```bash
python -m kinetic_mesh.plugins.aerospace_assurance --describe
python -m kinetic_mesh.plugins.aerospace_scenarios --scenario intermittent_wearable
python -m kinetic_mesh.plugins.aerospace_governance --demo
python -m kinetic_mesh.plugins.aerospace_fault_lab --summary
python -m kinetic_mesh.plugins.aerospace_studio --report research/phase6f/qualification_report.json --output aerospace-report.html
```

Open the generated HTML locally in a browser. The static report is read-only,
does not run a server, makes no network requests, and will not overwrite an
existing output. An archived example is in
[`research/phase6f/studio_report.html`](research/phase6f/studio_report.html).
See the historical [Phase 6F qualification](docs/PHASE6F_AEROSPACE_QUALIFICATION.md) for
reproduction, limitations, traceability, and the original-core test disposition. The subsequent
[release hardening audit](docs/PHASE6F_HARDENING.md) closes the observed
manifest-coverage, report-consistency and nested-fixture alias gaps.

---

## V4.1 Certified Runtime & Calibration-Aware Inverse Design (`v0.4.1`)

> **Uncalibrated V4.1 Research Reference Notice:** Synthetic fixtures contain zero empirical measurements (`counts["measured"] == 0`). Full mathematical derivations, Z3 non-vacuity proofs, negative findings (including `NO_FEASIBLE_DESIGN` under strict harvest sustainability on `walking`), and scope limits are documented in [`docs/V4_QUALIFICATION_REPORT.md`](docs/V4_QUALIFICATION_REPORT.md) and Section 6 of [`docs/MATHEMATICAL_MODEL.md`](docs/MATHEMATICAL_MODEL.md).

1. **Certified Energy-Aware Runtime Kernel ([certified_runtime.py](src/kinetic_mesh/certified_runtime.py)):** Seals machine-readable `ALLOW`, `DEFER`, `SHED`, and `INSUFFICIENT_EVIDENCE` certificates with `authority_digest` over full canonical task specs, bounds, release time, deadline, state version, and reserved energy; recomputes every guard at execution time; fails closed if overhead is unpayable or TTL/overhead/release invalid; provides atomic JSON journal crash recovery across OS process restarts (`save_kernel_journal`, `load_and_recover_kernel`); and pairs Z3 SMT + exhaustive proofs with `z3.sat` non-vacuity witnesses (`verify_abstract_runtime_contracts`).
2. **Calibration-Aware Inverse Design & Workload Qualification ([calibration.py](src/kinetic_mesh/calibration.py), [optimizer.py](src/kinetic_mesh/optimizer.py)):** Hashes complete calibration records/uncertainties separately from held-out validation splits; rejects unsatisfiable fits with `0` admissible vectors (`INSUFFICIENT_EVIDENCE`, no fallback to MLE); marks sampled extrema explicitly (`full_set_bounds_certified = False`); checks every claimed finite realization across all sampled admissible vectors; distinguishes precharge-drained short-horizon operation (`SHORT_HORIZON_INITIAL_CHARGE_DRAINED`) from harvest-sustainable operation; and includes equal-average-power burst schedule sensitivity (`compare_equal_avg_power_burst_schedules`).

---

## V3 Expansion Modules (`scheduler.py`, `optimizer.py`, `durability.py`, `sweep.py`)

> **Uncalibrated V3 Model Notice:** All V3 parameters (`stiffness_proxy`, `thermal_burden_proxy`, synthetic durability aging rates, task energy budgets, and sweep uncertainty distributions) represent assumed/literature-range engineering proxies pending laboratory validation (`measured = 0`).

1. **Energy-Aware Embedded Computing ([scheduler.py](src/kinetic_mesh/scheduler.py)):** Runs `FixedPeriodicScheduler`, `EnergyAwareScheduler`, and exact small-instance `solve_offline_optimal_schedule` directly on identical physical capacitor/ESR traces (`ElectricalBufferConfig`), modeling task duration, startup cost, dispatch overhead, non-preemptible execution, brownout interruptions, priority-weighted useful work, and closed-ledger conservation. Includes causal adversarial instances where conservative online admission trails clairvoyant offline scheduling.
2. **Athlete-First Coupled Zone Optimizer ([optimizer.py](src/kinetic_mesh/optimizer.py)):** Evaluates all 13 modular TENG + PVDF piezo zones with coupled force partitioning, shared wiring harness length/mass (`shoe_internal_only` vs `lower_leg_bus_only` vs trunk/upper-limb bus topologies), ankle coupler exposure, stiffness compliance penalties, and multi-scenario environmental uncertainty (`nominal`, `sweat_humid_aged30`, `corroded_coupler_and_cadence_drop`).
3. **Virtual Durability Laboratory ([durability.py](src/kinetic_mesh/durability.py)):** Separates wash cycles, sweat exposure hours, flex counts, and impact strikes across 5 subsystems, modeling correlated encapsulation-wear/sweat-fouling coupling, distinguishing individual component EOL (`< 70%` health) from system-level loss of function, and comparing unrepaired aging against modular repair/replacement policies.
4. **Vectorized CRN Design Exploration ([sweep.py](src/kinetic_mesh/sweep.py)):** Evaluates $(N_{\text{designs}} \times M_{\text{scenarios}})$ matrices in seeded float64 vectorized NumPy with Common Random Numbers (`seed`), optional CuPy/PyTorch runtime probe (reporting GPU acceleration strictly only when executed), `p10/p90` & `lower_tail_feasibility_rate` ranking, and independent scalar CPU cross-validation across boundary and compound-fault cases.

## Verification and reproducibility

Run from an editable source checkout:

```bash
python -m pip install -e .
make -C embedded/c17 all
python -m pytest -q
python research/release_v060/verify_release.py --replay
```

The release verifier checks the full declared release-evidence closure against the pinned 6F manifest and replays the deterministic scientific payload using the current package. It does not rerun wall-clock observations. To reproduce the original historical qualification without metadata differences, checkout the exact corrected Phase 6 checkpoint in a **separate checkout** with its own editable installation; run the historical `research/phase6f/qualify.py` (full Git history required) and `verify_manifest.py`. Historical study and runtime version identifiers are retained intentionally.

---

## Parameter Provenance Summary

The original 42-parameter provenance inventory is registered in [`src/kinetic_mesh/provenance.py`](src/kinetic_mesh/provenance.py) and exported under `parameter_provenance` in JSON output:

| Subsystem | Key Parameters | Provenance Type | Notes / Uncertainty |
| :--- | :--- | :---: | :--- |
| **Triboelectric (TENG)** | Contact work density (`2.4e-5 J/cycle*cm^2`), moisture decay (`2.8`) | `assumed` | Assumed contact-work proxy; drag and comfort are not measured |
| **Triboelectric (TENG)** | Mechano-electrical conversion (`4.5%` ideal) | `literature_range` | `0.01 .. 0.12` typical low-strain textile TENG |
| **Piezoelectric (PVDF)** | Midsole compliance (`6.2e-8 m/N`) & force partition | `assumed` | Non-overlapping calcaneus->knee->hip split |
| **Piezoelectric (PVDF)** | Flexible PVDF conversion (`3.3% .. 4.4%`) | `literature_range` | `0.015 .. 0.08` film/nanofiber effective range |
| **Routing & Rectifier** | AgNW (`4.5 ohm/m`), graphene (`11.0 ohm/m`), rectifiers (`72–80%`) | `literature_range` | Representative e-textile trace & low-power bridges |
| **Storage & PMU** | Supercap (`0.22 F`), solid-state cell (`38 mWh`), leakage (`12 uW`) | `assumed` | Midsole-sized hybrid buffer & bypass FET (`95%`) |
| **Transfer Board** | Direct (`91%`) vs. inductive (`68%`), DC-DC (`89%`) | `assumed` / `literature_range` | Empirical bench calibration count: `0` |
| **V4 Runtime & Calibration** | Cert overhead (`1 uJ`), reserve floor (`1.2 mJ`), TENG/ESR priors | `assumed` / `literature_range` | `counts["measured"] = 0` across all `42` entries |
| **V5 Embedded C17** | Fixed-point LSB (`1 nJ`), MCU timing/energy benchmark | `assumed` / `UNAVAILABLE` | Host-only mock (`km_hal_host.c`); no target-MCU benchmark |

---

## Included Motion & Fault Profiles (`configs/`)

| Profile | Cadence / Mechanics | Key Modeling Focus |
| :--- | :--- | :--- |
| [`configs/walking.yaml`](configs/walking.yaml) | ~1.8 Hz steps, low impact, mild friction | Baseline steady-state low-power budget |
| [`configs/sprinting.yaml`](configs/sprinting.yaml) | ~4.0 Hz steps, high heel/forefoot impact, strong arm swing | Peak wearable harvesting & multi-sensor budget |
| [`configs/basketball_cut.yaml`](configs/basketball_cut.yaml) | ~2.8 Hz irregular lateral cuts & vertical jumps (`CV = 0.42`) | High spike variance, clamp clipping, graphene yarn resilience |
| [`configs/sweat_degraded.yaml`](configs/sweat_degraded.yaml) | ~3.1 Hz active gait, 88% RH, 85% sweat, 45 washes | Aged encapsulation, moisture attenuation, isolated `upper_arms` cell short |

---

## Assumed illustrative load targets (original concept, Sections 6 & 8)

| Load Target | Active Draw | Duty Cycle | Avg Power | Temporal Startup / Floor |
| :--- | :---: | :---: | :---: | :--- |
| **Environmental Sensor Polling (0.2 Hz)** | ~2.5 mW | 2.0% | ~0.050 mW | `0.35 mJ` boot / `0.80 mJ` floor |
| **BLE Beacon Bursts (1 Hz adv)** | ~15.0 mW | 0.4% | ~0.060 mW | `1.20 mJ` boot / `2.00 mJ` floor |
| **Indicator LED (Pulsed Status)** | ~6.0 mW | 5.0% | ~0.300 mW | `0.25 mJ` boot / `1.00 mJ` floor |
| **IMU Motion Data Logging (25 Hz)** | ~1.2 mW | 35.0% | ~0.420 mW | `0.60 mJ` boot / `1.50 mJ` floor |
| **Combined Telemetry Stack** | ~1.77 mW | 30.0% | ~0.531 mW | `1.80 mJ` boot / `3.00 mJ` floor |
| **Indicator LED (Continuous)** | ~2.5 mW | 100.0% | ~2.500 mW | `0.40 mJ` boot / `2.00 mJ` floor |

---

## License

Source-available under the [PolyForm Noncommercial License 1.0.0](LICENSE) (noncommercial research, education, and personal use permitted; commercial rights reserved), Copyright (c) 2026 Don Michael Feeney, Jr.

---

## Acknowledgments

Kinetic-Mesh-Sim began as an independent concept exploring how human movement might support distributed energy harvesting and low-power wearable electronics. Its evolution from an initial architectural idea into an executable engineering research platform was made possible in part through the extraordinary capabilities of OpenAI and Google.

I am sincerely grateful to OpenAI for its assistance in exploring the original concept, refining the engineering and mathematical reasoning, adversarially reviewing the implementation, identifying important failure boundaries, and strengthening the final scientific qualification. I also extend my gratitude to Google for its engineering and AI-assisted development tools, which helped translate these ideas into working software, simulations, and reproducible computational experiments.

As an independent researcher and developer, having access to these technologies has made it possible to pursue ambitious engineering questions, challenge my assumptions, and transform ideas into research artifacts that others can inspect and build upon. That opportunity means a great deal to me.

The research direction, design decisions, interpretation of results, and responsibility for the published software remain with the author. AI-assisted review and computational qualification do not constitute independent human peer review, physical hardware validation, or endorsement by either organization.
