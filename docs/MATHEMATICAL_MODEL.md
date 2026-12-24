# Mathematical Model & Bench Validation Protocol (`Kinetic-Mesh-Sim`)

This document specifies the mathematical equations enforced by the V2.2 simulator (`src/kinetic_mesh/`) and defines the empirical bench experiments required to calibrate and validate the model against real athletic textiles, PVDF transducers, and an actual BLE device.

---

## 1. 5-Layer Conservation & Non-Overlapping Force Allocation

### 1.1 Strict Energy Conservation Invariants
At every stage checkpoint $k$, energy accounting enforces:
$$
E_{\text{in},k} = E_{\text{out},k} + E_{\text{bypass},k} + E_{\text{retained},k} + E_{\text{loss},k},
\qquad 0 \le E_{\text{out},k} + E_{\text{bypass},k} + E_{\text{retained},k} \le E_{\text{in},k} + \epsilon
$$
with IEEE-754 rounding guard $\epsilon = 10^{-12}\text{ J}$ (`EPS`). Any violation raises `EnergyConservationError` rather than clamping.

### 1.2 Partitioned Biomechanical Forces (Zero Double-Counting)
Shared ground-reaction and limb inertial forces are partitioned across anatomical zones with unity partition sums:
- **Heel-Strike Transient (`heel_impact_force_n`):**
  $$
  F_{\text{heel}} = 0.65 F_{\text{impact}}, \quad
  F_{\text{knees}} = 0.22 F_{\text{impact}}, \quad
  F_{\text{hips}} = 0.13 F_{\text{impact}}, \quad \sum w_i = 1.00.
  $$
- **Forefoot Push-Off (`forefoot_push_force_n`):**
  $$
  \alpha = \operatorname{clip}(0.22 + 0.28 I_{\text{cut}},\, 0.20,\, 0.50), \quad
  F_{\text{lateral}} = \alpha F_{\text{forefoot}}, \quad
  F_{\text{metatarsal}} = (1 - \alpha) F_{\text{forefoot}}.
  $$
- **Upper-Limb Swing (`upper_limb_total_n`):**
  $$
  F_{\text{shoulders}} = 0.55 F_{\text{limb}}, \quad
  F_{\text{elbows}} = 0.45 F_{\text{limb}}, \quad \sum w_i = 1.00.
  $$
- **Total Mechanical Bound:** Total harvested electrical energy across all TENG and PVDF zones is strictly bounded below the external athlete mechanical work budget $W_{\text{athlete}}$.

### 1.3 Monotonic Triboelectric Moisture Attenuation
For relative humidity $H \in [0, 1]$, sweat level $S \in [0, 1]$, and hydrophobic encapsulation protection $P_{\text{encap}} \in [0, 1]$:
$$
m_{\text{eff}} = (0.45 H + 0.55 S)(1 - P_{\text{encap}}), \qquad
\eta_{\text{moisture}} = \exp(-k_{\text{moist}}\, m_{\text{eff}}), \quad k_{\text{moist}} = 2.80.
$$

### 1.4 Closed Footwear PMU Ledger
At the footwear hybrid storage/PMU node (Layer 4):
$$
E_{\text{pmu,in}} = E_{\text{stored\_delta}} + E_{\text{useful\_bypass}} + E_{\text{storage\_loss}} + E_{\text{offload\_delivered}}.
$$

---

## 2. Causal Rail Separation

1. **Wearable / On-Shoe Rail ($t \in [0, T_{\text{exercise}})$):**
   Receives **only** $E_{\text{useful\_bypass}}$ from `bypass_to_sense` during athletic activity ($0\text{ J}$ when `bypass_to_sense = False`). Ground-board energy never propagates backward into the exercise session.
2. **Ground Transfer Board Rail ($t \in [T_{\text{exercise}}, T_{\text{exercise}} + T_{\text{offload}})$):**
   Receives $0\text{ mW}$ during exercise $[0, T_{\text{exercise}})$ and receives $E_{\text{regulated}}$ strictly over the finite ground-board contact/inductive offload window $[T_{\text{exercise}}, T_{\text{exercise}} + T_{\text{offload}})$.

---

## 3. Pulse-Resolved Electrical Circuit Model

Instead of duty-cycle power averaging, each load is specified by:
- Active burst power $P_{\text{act}}$ and idle retention power $P_{\text{idle}}$
- Burst duration $\tau_{\text{burst}}$ and repetition interval $T_{\text{rep}}$ (e.g., BLE beacon: $15\text{ mW}$ for $4\text{ ms}$ every $1.0\text{ s} = 0.06\text{ mJ/burst}$, plus $3\text{ }\mu\text{W}$ sleep idle)
- Cold-start energy cost $E_{\text{boot}}$ and voltage thresholds $V_{\text{start}} \ge V_{\min}$

### 3.1 Capacitor, Regulator, and ESR Voltage-Sag Law
A buffer capacitor of capacitance $C$ storing internal electrostatic energy $E_{\text{cap}}$ has open-circuit voltage:
$$
V_{\text{oc}} = \sqrt{\frac{2 E_{\text{cap}}}{C}}, \qquad
E_{\max} = \frac{1}{2} C V_{\max}^2.
$$
The effective minimum operating and cold-start thresholds jointly honor both the load specification and hardware buffer cutoff (`ElectricalBufferConfig.v_min_cutoff_v`):
$$
V_{\min,\text{eff}} = \max(V_{\min,\text{load}}, V_{\text{cutoff,buf}}), \qquad
V_{\text{start,eff}} = \max(V_{\text{start,load}}, V_{\min,\text{eff}}), \qquad
E_{\min} = \frac{1}{2} C V_{\min,\text{eff}}^2.
$$
Delivering regulated load power $P_{\text{load}}$ through a DC-DC/LDO regulator of efficiency $\eta_{\text{reg}}$ requires terminal power:
$$
P_{\text{term}} = \frac{P_{\text{load}}}{\eta_{\text{reg}}}, \qquad
P_{\text{reg\_loss}} = P_{\text{term}} - P_{\text{load}}.
$$
Across equivalent series resistance $R_{\text{esr}}$, terminal voltage $V_{\text{term}} = V_{\text{oc}} - I R_{\text{esr}}$ satisfies:
$$
R_{\text{esr}} I^2 - V_{\text{oc}} I + P_{\text{term}} = 0.
$$
Real operating roots require $V_{\text{oc}}^2 \ge 4 R_{\text{esr}} P_{\text{term}}$. Using the cancellation-free rationalized quadratic form (stable for $R_{\text{esr}} \to 0$):
$$
I = \frac{2 P_{\text{term}}}{V_{\text{oc}} + \sqrt{V_{\text{oc}}^2 - 4 R_{\text{esr}} P_{\text{term}}}}, \qquad
V_{\text{term}} = V_{\text{oc}} - I R_{\text{esr}}, \qquad
\Delta V_{\text{sag}} = I R_{\text{esr}}.
$$
A burst sub-step $\delta t$ succeeds if and only if both initial and projected end-of-step states (including leakage $P_{\text{leak}} \delta t$, regulator loss, and ESR loss) remain feasible:
$$
I \le I_{\max}, \qquad V_{\text{term}}(t) \ge V_{\min,\text{eff}}, \qquad
E_{\text{cap}}(t) + (P_{\text{harv}} - P_{\text{term}} - I^2 R_{\text{esr}} - P_{\text{leak}})\delta t \ge E_{\min}, \qquad V_{\text{term}}(t + \delta t) \ge V_{\min,\text{eff}}.
$$

### 3.2 Burst Outcome Taxonomy, Precharged Wakeup & Independent Validation
- **Precharged Wakeup Semantics:** `precharged_already_awake=True` (default) assumes a buffer initialized at $E_{\text{init}} \ge E_{\text{start}}$ is already awake (`cold_boots = 0`, `startup_energy = 0`); `precharged_already_awake=False` requires the device to pay `startup_cost_mj` on its first wake even when precharged.
- **Burst Accounting Partition:** Every scheduled interval satisfies $N_{\text{sched}} = N_{\text{succ}} + N_{\text{partial\_end}} + N_{\text{interrupted}} + N_{\text{cold\_miss}} + N_{\text{op\_miss}}$. Partial end-of-session packets (`< burst_duration_s`) are tracked separately (`partial_end_bursts`) and never counted as complete successes. Undefined active-window rates (`N_win = 0`) serialize as `null` (`None`).
- **Warmup vs. Partial-Window Qualification:** `QUALIFIED` requires 100% active-window bursts with zero cold-start misses, operational misses, interruptions, partials, or brownouts. `QUALIFIED_WITH_WARMUP` requires $\ge 90\%$ active-window success with genuine cold-start warmup misses (`cold_start_missed_bursts > 0`, `partial_end_bursts == 0`, `operational_missed_bursts == 0`, `interrupted_bursts == 0`, `brownout_count == 0`). Runs where every complete active-window burst succeeded (`cold_start_missed_bursts == 0`, `operational_missed_bursts == 0`, `interrupted_bursts == 0`, `brownout_count == 0`) except window-truncated tail burst(s) (`partial_end_bursts > 0`) receive `PARTIAL_WINDOW` instead of misattributing truncation to warmup; mixed or faulted runs degrade to `DEGRADED`.
- **Independent Reference Validation & Causal Grid Cross-Check:** `simulate_pulse_resolved_grid` serves strictly as a discretization cross-check that splits every grid cell at overlapping harvest slice, burst, and window boundaries to prevent acausal within-cell harvest averaging; independent verification is provided by `analytical_ideal_capacitor_solve` ($R_{\text{esr}} = 0$ closed-form) and `independent_rk4_esr_solve` (4th-order Runge-Kutta constant-current/ESR ODE) in `src/kinetic_mesh/reference_solver.py`.

### 3.2 Closed Event-Boundary Energy Balance
Across every event slice and the full simulation:
$$
E_{\text{init}} + E_{\text{harvest}} = E_{\text{final}} + E_{\text{load}} + E_{\text{startup}} + E_{\text{reg\_loss}} + E_{\text{esr\_loss}} + E_{\text{leak}} + E_{\text{overflow}}.
$$

---

## 4. Parameter Provenance & Required Bench Experiments (Real BLE Device)

> **Qualification Status:** Every constant in this repository is tagged in `src/kinetic_mesh/provenance.py` as `assumed` or `literature_range` (`measured = 0`). No empirical laboratory claims are made.

To graduate from V2.2 digital-twin qualification to hardware validation against a physical BLE SoC (e.g., nRF52/nRF53/EFR32 family), the following bench protocol is required:

1. **DC Current/Power Waveform Capture of Real BLE Advertising Bursts**
   - *Setup:* Power the target BLE module via a precision source-measure unit (SMU) or high-speed current probe + shunt resistor ($0.1\text{–}1.0\text{ }\Omega$) sampled at $\ge 100\text{ kHz}$ across cold boot, sleep, XTAL warmup, RX/TX radio slots, and post-TX sleep return.
   - *Measured outputs:* True peak current, exact TX/RX burst envelope energy ($E_{\text{burst}}$ vs. $0.06\text{ mJ}$ assumption), cold-boot charge threshold ($E_{\text{boot}}$), brownout reset (BOR) threshold ($V_{\min}$), and deep-sleep idle current ($P_{\text{idle}}$).

2. **Buffer Capacitor ESR & Self-Discharge Characterization**
   - *Setup:* Electrochemical impedance spectroscopy (EIS) at $1\text{ Hz–100 kHz}$ and 24-hour open-circuit voltage decay across $C_{\text{wearable}}$ and $C_{\text{board}}$ over athletic temperature bounds ($15^\circ\text{C–}45^\circ\text{C}$).
   - *Measured outputs:* True DC/pulse ESR ($R_{\text{esr}}$), effective capacitance vs. bias voltage, and temperature-dependent leakage current.

3. **PMIC Cold-Start & Light-Load Regulator Efficiency Sweep**
   - *Setup:* Drive the energy-harvesting PMIC (e.g., BQ25570 / AEM10941 class) from a programmable pulsed current source emulating rectified TENG/PVDF impulses while stepping output load across $3\text{ }\mu\text{W}$ sleep to $15\text{ mW}$ pulses.
   - *Measured outputs:* Cold-start minimum input power/voltage, hysteresis thresholds ($V_{\text{start}}$, $V_{\min}$), quiescent current, and transient $\eta_{\text{reg}}(I_{\text{load}}, V_{\text{oc}})$.

4. **RF Packet Reception & Voltage-Sag Margin Verification**
   - *Setup:* Introduce controlled series resistance $R_{\text{esr}}$ between the buffer capacitor and regulator input while counting successful BLE advertising packets on a calibrated receiver.
   - *Measured outputs:* Empirical packet drop rate vs. simulated `missed_bursts` / `interrupted_bursts` and minimum $V_{\text{term}}$ before brownout reset.

5. **Robotic Gait Rig & Sweat Chamber End-to-End Integration**
   - *Setup:* Robotic heel-strike/flex rig driving garment TENG swatches and PVDF shoe inserts inside a controlled humidity/saline-mist chamber ($30\text{–}95\%\text{ RH}$), feeding the physical shoe storage hub and direct/inductive ground transfer board.
   - *Measured outputs:* Replace `assumed` provenance entries in `src/kinetic_mesh/provenance.py` with `source_type="measured"` and empirical uncertainty bounds.

---

## 5. V3 Expansion Architecture & Mathematical Formulation

### 5.1 Embedded Workload Scheduling on Causal Physical Circuit (`scheduler.py`)
Each scheduler (`FixedPeriodicScheduler`, `EnergyAwareScheduler`, small-instance `solve_offline_optimal_schedule`) runs an isolated physical circuit over identical arrivals $\mathcal{J}$ and causal harvest slices:
$$
E_{\text{init}} + E_{\text{harvest}} = E_{\text{cap}} + E_{\text{useful}} + E_{\text{interrupted}} + E_{\text{overhead}} + E_{\text{startup}} + E_{\text{idle}} + E_{\text{reg\_loss}} + E_{\text{esr\_loss}} + E_{\text{leak}} + E_{\text{overflow}}.
$$
Only tasks completing all non-preemptible sub-steps without brownout on or before `abs_deadline_s` accrue `useful_energy_j` and `priority_weighted_useful_work_j` $= \sum_{j \in \text{met}} w_j E_j$. Energy lost mid-burst during brownout is isolated into `wasted_interrupted_load_j`. Online policies are strictly zero-future-harvest causal (comparator wakeups trigger only inside already-active harvest slices).

### 5.2 Coupled Multi-Scenario Zone Optimization (`optimizer.py`)
For active subset $S \subseteq \mathcal{Z}$ ($|\mathcal{Z}| = 13$ anatomical zones):
- **Coupled Wiring & Mass:** Adding suit zones necessitates dual-bus trunk/leg routing (`effective_bus_length_m` $\in \{0.85, 1.15, 1.45\}\text{ m}$) and ankle coupler hardware ($+7.5\text{ g}$, contact resistance exposure), whereas shoe-only subsets bypass leg routing completely (`0.0 m`).
- **Stiffness Fit Coupling & Force Partition:** Ground reaction force shares stay partitioned identically per channel (never double-counted), while total modeled stiffness burden $K(S)$ attenuates garment fit coupling slightly for dense harnesses.
- **Multi-Scenario Feasibility:** Candidate $S$ is feasible iff every scenario $s \in \mathcal{S}$ satisfies $E_s(S) \ge E_{\text{target}}$. Minimizing `(n_zones, total_mass_g, stiffness_proxy_score, thermal_burden_proxy_score)` yields the complete non-dominated Pareto set. Comfort/stiffness/thermal scores are modeled uncalibrated proxies.

### 5.3 Virtual Durability Laboratory (`durability.py`)
Cumulative exposures track wash cycles $W_k$, sweat exposure hours $S_k$, flex counts $F_k$, and footwear impacts $I_k$ independently, driving correlated physical degradation:
- Encapsulation retention $h_{\text{encap}} = \max(h_{\min}, \exp(-\alpha_w W_k - \alpha_s S_k))$ increases exposed TENG moisture attenuation via $e_{\text{eff}} = e_0 h_{\text{encap}}$ and multiplies surface fouling rate by $1 + 1.8(1 - h_{\text{encap}})$.
- Component EOL (`first_eol_component` $< 70\%$ health) is distinguished from end-to-end system functional collapse (`< 70\%$ useful energy), and paired unrepaired vs. modular EOL replacement policies track BOM cost proxies and recovered energy. Synthetic cycles are uncalibrated prior to ASTM/ISO testing.

### 5.4 Vectorized CRN Sweep & Scalar Reference Check (`sweep.py`)
Broadcasted $(N_{\text{designs}} \times M_{\text{scenarios}})$ evaluation in float64 NumPy shares Common Random Numbers across designs and ranks candidates by $p_{10}$ energy-to-weight (`mJ/g`) and `lower_tail_feasibility_rate` rather than fragile means alone, verified to $\le 10^{-10}\text{ J}$ against an independent pure-Python scalar solver across stratified draws plus 16 explicit boundary and compound-fault cases.

---

## 6. V4 Certified Runtime & Calibration-Aware Inverse Design (`certified_runtime.py`, `calibration.py`, `optimizer.py`)

> **Uncalibrated V4 Research Reference Notice:** V4 calibration pipelines executed against synthetic fixtures contain zero measured hardware data (`counts["measured"] == 0` in [`provenance.py`](../src/kinetic_mesh/provenance.py)) and remain uncalibrated research models pending instrumented bench validation.

### 6.1 Certified Energy-Aware Runtime Kernel (`certified_runtime.py`)
The V4.1 runtime models persistent execution state $(E_{\text{cap}}, V_{\text{term}}, m_{\text{mode}}, \nu, R_{\text{active}}, \{C_j\}, t, \phi_{\text{journal}})$ alongside conservative parameter and timing bounds $\mathcal{B} = (C_{\text{lo}}, C_{\text{hi}}, R_{\text{esr,hi}}, \eta_{\text{reg,lo}}, P_{\text{leak,hi}}, I_{\text{max,lo}}, E_{\text{res}}, E_{\text{crit}}, E_{\text{sched}}, T_{\text{ttl}}, N_{\text{retry}})$.

- **Fail-Closed Evidence & Configuration Completeness:** Missing, inverted, negative-overhead ($E_{\text{sched}} < 0$), or non-positive TTL ($T_{\text{ttl}} \le 0$) bounds return `INSUFFICIENT_EVIDENCE` at admission and fail via `CertificateValidationError` upon revalidation. Unreleased jobs ($t_{\text{now}} < t_{\text{release}}$) are never admitted early.
- **Strictly Causal Conservative Admission:** Future harvest pulses after $t_{\text{now}}$ are never credited. Requiring active worst-case draw $P_{\text{draw,hi}} = (P_{\text{load}} + P_{\text{leak,hi}}) / \eta_{\text{reg,lo}}$, current limit $I_{\text{pk}} \le I_{\text{max,lo}}$, projected worst-case end-of-burst terminal voltage $V_{\text{term,end,worst}} \ge V_{\min}$, and slack $t_{\text{now}} + \tau \le t_{\text{dl}}$, a job receives `ALLOW` iff available charge above the mode reserve ($E_{\text{res}}$ nominal, or $E_{\text{crit}}$ for high-priority recovery) satisfies:
  $$E_{\text{cap}} - E_{\text{reserve}} \ge E_{\text{overhead}} + E_{\text{sched}} + E_{\text{startup}} + P_{\text{draw,hi}} \tau + I_{\text{pk}}^2 R_{\text{esr,hi}} \tau.$$
- **Keyed Authority Binding & Durable Process-Restart Recovery:** Each certificate seals `decision`, `release_time_s`, `deadline_s`, canonical `task_spec_hash`, `bounds_hash`, `state_version` $\nu$, and `reserved_energy_j` via `authority_digest`. `revalidate_and_authorize` verifies all digests and **recomputes every admission guard at execution time** before locking reservation and paying `scheduler_overhead_j` fail-closed. `save_kernel_journal` and `load_and_recover_kernel` provide atomic host JSON persistence and process-restart reconciliation across `PRE_RESERVE`, `RESERVED`, `EXECUTED_PAID`, and `COMMITTED_COMPLETE` phases (distinct from bare-metal NVM hardware timing).
- **Abstract Verification, Non-Vacuity & Implementation Boundary:**
  - *Proved in abstract model (`verify_abstract_runtime_contracts`):* Exhaustive finite-state model checking (`non_vacuity_witness_allowed > 0`, `blocked > 0`) plus `5` Z3 SMT (`QF_NRA` over `Reals`) invariants paired with explicit unnegated `z3.sat` non-vacuity witnesses.
  - *Tested in implementation (`tests/test_v4_suite.py`):* Closed physical ledger (`< 1e-10 J`), rejection of forged `DEFER -> ALLOW` / same-ID swapped task specs / altered bounds / unpayable overhead, OS subprocess restart recovery, implementation correspondence across discrete state grids, equal-average-power burst sensitivity, and 4-way scheduling comparisons.

### 6.2 Calibration-Aware Inverse Design & Workload Qualification (`calibration.py`, `optimizer.py`)
Experimental datasets follow schema `v4.calibration.1.0`, hashing ALL `split='calibration'` measurements, uncertainties, priors, and tolerances in `calibration_data_hash`/`config_hash`, while hashing withheld `split='validation'` separately (`held_out_data_hash`).

- **Strict Rejection Without Fallback:** If solver convergence fails or zero sampled candidates pass `acceptance_z_sigma` and `max_chi2`, `calibrate_parameters` returns `INSUFFICIENT_EVIDENCE` with `0` admissible vectors and `min = max = None` (never promoting `x_mle`). Finite accepted ranges report sampled extrema explicitly (`full_set_bounds_certified = False`, NOT continuous bounds).
- **All-Realization Contract & Sustainability Qualification (`optimize_under_admissible_uncertainty`):** Verifies `run_certified_runtime` across **every** finite sampled `(scenario, theta)` realization for surviving candidates (screening `8,191` masks over extremal vertices first, explicitly narrowed in `guarantee_scope`), reports exact per-scenario counts, initial charge, horizon, actual worst deadline hit rate, and distinguishes `SHORT_HORIZON_INITIAL_CHARGE_DRAINED` from `HARVEST_SUSTAINABLE` (`NO_FEASIBLE_DESIGN` returned cleanly when net harvest cannot sustain demand).
