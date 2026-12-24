# Kinetic-Mesh-Sim V4.1 — Corrective Scientific Qualification Report

> **Important Status Notice:** All V4.1 runs reported here use synthetic fixtures (`is_synthetic_fixture = True`, `counts["measured"] = 0` across all `40` entries in [`provenance.py`](../src/kinetic_mesh/provenance.py)). This repository (`v0.4.1`) remains an **uncalibrated systems-engineering research reference** until instrumented hardware bench data, physical impedance/ESR sweeps, and human-subjects trials validate the underlying parameters.

---

## 1. Central V4.1 Research Question & Sustainability Qualification

**Question:** *What is the minimum evidence-qualified wearable architecture that can reliably sustain useful computation despite intermittent energy harvesting, shared resource constraints, and environmental degradation?*

Across [`walking.yaml`](../configs/walking.yaml) (`target_wearable_avg_mw = 0.135 mW`, `bypass_to_sense = True`, `seed = 42`, study hash `621477fb6aabb3f9`, calibration hash `98ee21d232a0b7ca`, calibration data hash `a96fa16b...`, held-out data hash `36faaee0...`):

- **Short-Horizon Precharged Contract (`20 s`, `initial_buffer_soc = 0.50`, `C = 5 mF`, `23.15 mJ` usable initial charge):**
  - Over **`96 / 96` finite sampled realizations** (`48` sampled vectors $\times$ `2` stress scenarios `dry_fresh_exercise` and `humid_sweat_aged35`, screened from `18` extremal realizations), **`['piezo:heel', 'piezo:lateral_forefoot', 'piezo:metatarsal_head']` (`26.5 g`, `shoe_internal_only`)** meets all energy (`0.1355 mW >= 0.1350 mW`), deadline (`100.0%` worst-case across all `96` realizations), and brownout (`0` max) constraints, saving `126.5 g` vs. the full 13-zone mesh (`153.0 g`, `0.1465 mW`).
  - **CRITICAL NEGATIVE QUALIFICATION — Buffer-Funded vs. Sustainable Operation:** Under that `20 s` window, the `26.5 g` design harvests only `2.709 mJ` while draining **`-10.12 mJ`** net from the precharged capacitor (`cold_start_deadline_hit_rate = 0.0%`), so V4.1 classifies it strictly as **`SHORT_HORIZON_INITIAL_CHARGE_DRAINED`**, **NOT** harvest-sustainable.
- **Strict Harvest-Sustainable Qualification (`require_harvest_sustainable = True`, non-negative net delta & cold-start feasible):**
  - **Status: `NO_FEASIBLE_DESIGN`** (`recommended_uncertainty_aware = None`). Even all `13` zones together cannot sustainably power the full 5-category `DEFAULT_V4_WORKLOAD` from `walking.yaml` wearable bypass alone without relying on precharged storage or reducing workload duty cycles.
- **Reproduced Nominal-Optimum Fragility (`18 / 96` Realizations Fail):** The lighter `2`-zone subset `['piezo:heel', 'piezo:metatarsal_head']` (`22.0 g`) passes at the nominal MLE fit (`0.1363 mW`) yet fails `18/96` uncertainty realizations (`9/48` in `dry_fresh_exercise`, `9/48` in `humid_sweat_aged35`, falling to `0.1318 < 0.1350 mW`).

---

## 2. Calibration Rejection, Full Input Hashing & Identifiability (`calibration.py`)

Evaluating dataset schema `v4.calibration.1.0` with canonical hashing of every calibration observation + measurement uncertainty + bounds (`calibration_data_hash` / `config_hash`) isolated strictly from withheld `held_out_data_hash`:

| Fixture Kind / Regime | Effective Rank | Condition Number $\kappa$ | Non-Identifiable Parameters | Admissible Vectors | Next Bench Exp #1 (`ERU`) | Held-Out OOD Pts |
| :--- | :---: | :---: | :--- | :---: | :--- | :---: |
| `narrow_dry_unidentifiable` (`noise=0.04`) | `3 / 7` | `332.075` | `bus_ohm_per_m`, `encap_wash_decay`, `esr_ohm`, `moisture_coeff` | `48` (sampled; **not** full continuous bounds) | `accelerated_wash_encap_assay` (`70.52`) | `2` (`RH=0.88/0.92`, `wash=35/50`) |
| Rejected Fit (`acceptance_z_sigma=0.005`, `rich_multi_stress`, `noise=0.04`) | `6 / 7` | `59.754` | `INSUFFICIENT_EVIDENCE` (`nominal_max_z=0.0297 > 0.005`, `600` rejected) | **`0`** (zero fallback to `x_mle`) | Prior-span ERU ranking (`4` assays) | N/A (`coverage=None`) |

![V4 Identifiability and Held-Out Validation](../outputs/v4_identifiability_and_validation.png)

---

## 3. Admission Authority, Scheduler Fairness & Burst Sensitivity (`certified_runtime.py`)

- **Cryptographic & Execution-Time Authority Binding (`revalidate_and_authorize`):** Every certificate seals `certificate_id`, `decision`, `release_time_s`, `deadline_s`, canonical `task_spec_hash`, canonical `bounds_hash`, `state_version`, `runtime_mode`, and `reserved_energy_j` via `authority_digest`, and recomputes release time, bounds completeness, non-negative scheduler overhead, positive TTL, checkpoint state, degraded priority gate, and full `_conservative_demand_eval` guards before authorizing execution. Overhead deduction in `execute_certified_job` fails closed via `CertificateValidationError` if unpayable.
- **Equal-Average-Power Burst Sensitivity (`0.50 mW`, `2.00 mJ` over `4.0 s`, `SoC = 0.22`):**
  - `dense_steady_schedule`: **`24 / 28`** deadlines met (`2.7912 mJ-w`, `0` brownouts).
  - `sparse_delayed_schedule`: **`8 / 28`** deadlines met (`0.9312 mJ-w`, `0` brownouts).
- **60 s Marginal-Transient 4-Way Workload Audit (`8 mF`, `SoC = 0.21`, `510` Arrivals Across 5 Categories):**

| Policy | Completed | Shed | Interrupted / Brownouts | Priority-Weighted Work (`mJ-w`) | Useful Energy (`mJ`) | Cert Overhead (`mJ`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_periodic` | `137` | `0` | `373` / `373` | `16.3143` | `7.902` | `0.000` |
| `v3_energy_aware` | `291` | `219` | `0` / `0` | `32.2299` | `10.062` | `0.000` |
| `v4_certified` (`ALLOW=227, DEFER=979, SHED=283`) | `227` | `283` | `0` / `0` | `24.2601` | `7.218` | `0.227` |

- **Negative Finding — Conservative Margin Tradeoff:** On `60 s`, worst-case uncertainty bounds (`esr_upper_ohm = 20.0`) caused `v4_certified` to complete `64` fewer jobs than nominal `v3_energy_aware` while preventing all `373` brownouts. On the `1.5 s` small-instance window (`<= 12` arrivals, `SoC = 0.215`), `offline_optimal_bound` achieved `11/11` (`1.3248 mJ-w`) vs. `v4_certified` `0/11` (`0.000 mJ-w`).

![V4 Certified Study](../outputs/v4_certified_study.png)

---

## 4. Formal Non-Vacuity, Correspondence & Durable Restart Recovery

- **Proved in Abstract Model (`verify_abstract_runtime_contracts`, `z3_smt_executed = True`):**
  - Exhaustive finite-state transition verifier (`42,336` states/transitions checked; non-vacuity witnesses `allowed=702`, `blocked=41,634`) plus `5` Z3 `QF_NRA` SMT invariants — **every SMT proof explicitly paired with an unnegated `z3.sat` non-vacuity witness** (`non_vacuity_sat_witness = True`).
- **Tested in Implementation (`tests/test_v4_suite.py`):**
  - Forged `DEFER -> ALLOW`, same-ID changed task specs, negative overhead, invalid TTL, unreleased jobs, buffer drops post-cert, empty calibration rejection (`0` vectors), all-`96` realization checking, concrete state-grid implementation correspondence, and **durable atomic host JSON journal recovery across fresh OS Python subprocess restarts** (`save_kernel_journal` / `load_and_recover_kernel`) injecting crashes at `PRE_RESERVE`, `RESERVED` (pre-crash cert replay blocked), `EXECUTED_PAID` (capacitor drain tracked in `wasted_interrupted_load_j` with `completed = False`), and `COMMITTED_COMPLETE`.

---

## 5. V4.1 CLI Reference & Remaining Limitations

```bash
python -m kinetic_mesh.cli --config configs/walking.yaml --v4-verify --v4-study --v4-plots
```

**Explicit Limitations:**
1. Sampled parameter extrema (`min`/`max` over `48` accepted candidates) and extremal zone mask screening (`8,191` masks screened on `18` extremal realizations before verifying all `96` finite sampled realizations) are **NOT continuous-domain mathematical bounds** (`continuous_bound_certified = False`, `full_set_bounds_certified = False`).
2. Durable host JSON checkpoint recovery across subprocess restarts models recovery semantics in software simulation; bare-metal FRAM/EEPROM partial-write tearing and hardware brownout comparator latency remain uncalibrated.
3. Zero physical bench measurements (`counts["measured"] = 0`) and modeled ergonomic proxies remain in place pending experimental validation.
