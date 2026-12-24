# Kinetic-Mesh-Sim V5 — Embedded Runtime, Laboratory Integration & Interactive Design Studio Technical Report

> Historical V5.0 report: the checked-in walkthrough predates Phase 5.1 corrective changes. These measurements and counts are not results for the current native ABI. See [the Phase 5.1 qualification checkpoint](V5_1_QUALIFICATION.md).

> **Research & Pre-Hardware Qualification Disclaimer:**
> Source-available under the [PolyForm Noncommercial License 1.0.0](../LICENSE) (`Copyright (c) 2026 Don Michael Feeney, Jr.`), `version = 0.5.0`. All V5 simulations, calibration runs, and HAL replays use **synthetic/literature-derived parameters (`counts["measured"] = 0` across `42` registered provenance entries)**. This work does **NOT** claim production readiness, physical or electrical safety, commercial affiliation with Nike, Inc., empirical MCU energy efficiency, or measured human-subjects biomechanical performance.

---

## 1. V5 System Architecture

```mermaid
flowchart TB
    subgraph "Physical 5-Layer Digital Twin (Python Reference)"
        L1["L1/L2 TENG & Piezo<br/>(teng, piezo, force partition)"] --> L3["L3 Dual-Bus & Rectifiers<br/>(left/right bus, ankle coupler)"]
        L3 --> L4["L4 Storage & PMU<br/>(supercap + micro-battery, closed ledger)"]
        L4 -->|wearable bypass| L5W["Wearable Rail [0..duration_s)"]
        L4 -->|offload window| L5B["Ground Board [duration_s..end)"]
    end

    subgraph "Phase 5A: Portable C17 Runtime (embedded/c17)"
        C_CTR["schemas/embedded_contract.v5.json<br/>km_contract.h (u64/u128 nJ,uV,uA,uF,us)"]
        C_RT["km_runtime.c + km_hal.h<br/>(ceiled demand, floored OCV, authority_digest)"]
        C_HOST["km_hal_host.c (HOST MOCK ONLY)<br/>libkm_rt.dylib / km_rt_host"]
        C_CTR --> C_RT --> C_HOST
    end

    subgraph "Phase 5B: Lab Integration (lab_integration.py)"
        RAW["Immutable Raw CSVs + manifest.json<br/>(schemas/lab_bundle.v5.json)"] --> VAL["Strict Validator + SHA-256 Lineage<br/>(drift, clipping, alignment, NaN, provenance)"]
        VAL --> CAL["V4.1 Inverse Calibration + HILAdapter"]
    end

    subgraph "Phase 5C: Local Engineering Studio (127.0.0.1)"
        UI["studio_ui.html (No Cloud / No Auth)<br/>Waterfall, Voltage Sag, Pareto, Durability, Lab"]
        SRV["studio_server.py (/api/analyze, /api/lab/import, /api/export)"]
        UI <--> SRV
    end

    L5W --> C_RT
    CAL --> L5W
    SRV --> L1
    SRV --> C_HOST
    SRV --> VAL
```

---

## 2. Phase 5A — Portable C17 Certified Runtime & Host Benchmark Footprint

The normative Python model ([`certified_runtime.py`](../src/kinetic_mesh/certified_runtime.py)) is mirrored cleanly in ISO C17 under [`embedded/c17/`](../embedded/c17/Makefile) with versioned schema [`schemas/embedded_contract.v5.json`](../schemas/embedded_contract.v5.json):

- **Fixed-Point Checked Arithmetic:** Uses explicit `uint64_t` / `__uint128_t` integer units (`1 nJ`, `1 uV`, `1 uA`, `1 mOhm`, `1 uF`, `1 uW`, `1 us`, `1 ppm`), rounding demand/ESR/sag ceilings **up** and OCV/capacity floors **down**, zero `malloc`/`free`, and checking addition/multiplication overflows (`KM_REASON_INVALID_INPUT_OR_OVERFLOW`) and schema magic/version mismatches (`0x4B4D5635`, v`5.0`).
- **Measured Host Footprint & Execution Cost (`Darwin-arm64`, `cc -std=c17 -O2 -Wall -Wextra -Werror -pedantic`):**
  - Mean single-admission latency (`km_certify_admission` over `50,000` calls): **`553.42 ns`** standalone (`~1.7 us` through `ctypes` bridge).
  - Shared library binary (`libkm_rt.dylib`): **`34,992 B`** (`__TEXT` `16,384 B`, `__DATA` `0 B`).
  - RAM footprint: `sizeof(km_journal_t) = 3,232 B`, `sizeof(km_cert_t) = 136 B`, `sizeof(km_bounds_t) = 96 B`.
  - **MCU Benchmark Status:** **`UNAVAILABLE (HOST_ONLY_MOCK_HAL)`** — host nanosecond latency and desktop binaries do **NOT** measure MCU cycle counts, flash wait states, SRAM leakage, or actual energy draw.

---

## 3. Phase 5B — Immutable Laboratory Schema & Replay Results

- **Bundle Schema & Fixtures:** [`schemas/lab_bundle.v5.json`](../schemas/lab_bundle.v5.json) with two reproducible bundles under [`examples/lab/`](../examples/lab/synthetic_walking_fixture/manifest.json):
  - `synthetic_walking_fixture` (`is_synthetic = true`, `synthetic_noisy`, lineage `1eb92575b8ced8f2`): calibrated with effective Jacobian rank **`6 / 7`**, held-out interval coverage **`1.0`**, out-of-domain warnings **`1`**, Python vs C17 HIL replay **`delta_completed = 0`**, **`0` brownouts**.
  - `faulted_clipping_fixture`: **strictly rejected** on ingestion with `LabValidationError: SENSOR_CLIPPING in harvested_vi row=ht_0` (plus `CLOCK_DRIFT`, `DUPLICATE_ROW`, `NON_FINITE`, `ALIGNMENT_MISMATCH`, and `CONTRADICTORY_PROVENANCE` regressions in [`test_v5_suite.py`](../tests/test_v5_suite.py)).
- **Proposed Bench Protocols:** Six structured laboratory protocols in [`docs/LAB_PROTOCOLS_V5.md`](LAB_PROTOCOLS_V5.md) marked **`PROPOSED_PROTOCOL_NOT_EXECUTED`**.

---

## 4. Phase 5C & 5D — Integrated Design Studio & Reproducibility Walkthrough

### One-Command Studio & Walkthrough Reproduction
```bash
# Option A: Launch local browser Design Studio (no cloud / no credentials)
kinetic-mesh-studio
# or:
python -m kinetic_mesh.cli --studio --port 8765

# Option B: Run full automated Phase 5D walkthrough & export artifacts to outputs/
python -m kinetic_mesh.cli --v5-walkthrough --seed 42
```

### Measured Phase 5D Walkthrough Findings (Preserving Negative Results)
- **Nominal vs Uncertainty Qualification (`walking.yaml`, `20 s`, `SoC = 0.50`, `target = 0.135 mW`):**
  - `['piezo:heel', 'piezo:lateral_forefoot', 'piezo:metatarsal_head']` (`26.5 g`) satisfies `96 / 96` finite sampled realizations under `SoC = 0.50`, whereas lightweight nominal optimum `['piezo:heel', 'piezo:metatarsal_head']` (`22.0 g`) fails `18 / 96`.
  - **Honest Negative Sustainability Result:** Because walking bypass yields only `2.71 mJ` vs `-10.12 mJ` net capacitor drain over `20 s`, its qualification status is **`SHORT_HORIZON_INITIAL_CHARGE_DRAINED`**, and strict cold-start net-zero **`require_harvest_sustainable = True`** returns **`NO_FEASIBLE_DESIGN`**.
- **Python vs C17 10s Differential Replay:** The historical walkthrough recorded `78/85` completed on each admission-replay path (initial SoC `0.25`, `8 mF`, zero observed brownouts, conservation residual `< 1e-10 J`). The tested randomized traces compared aggregate completion and brownout counts; they do not establish universal pointwise equivalence.
- **Exported Verification Artifacts:** [`v5_walkthrough_report.json`](../outputs/v5_walkthrough_report.json), [`v5_studio_export.json`](../outputs/v5_studio_export.json), [`v5_studio_metrics.csv`](../outputs/v5_studio_metrics.csv), and [`v5_studio_summary.md`](../outputs/v5_studio_summary.md).

---

## 5. Practical Bench-Validation Roadmap & Outstanding Limitations

1. Execute the 6 proposed protocols in [`LAB_PROTOCOLS_V5.md`](LAB_PROTOCOLS_V5.md) on physical hardware, replacing `synthetic_noisy` manifests with signed `measured_lab` calibration bundles while retaining all raw immutable CSV digests.
2. Port [`km_hal.h`](../embedded/c17/include/km_hal.h) onto a real low-power MCU (e.g., ultra-low-power ARM Cortex-M0+/M33 or RISC-V target) with FRAM persistence and PPK2/SMU oscilloscope current profiling so actual MCU energy & NVM brownout comparator latency can be measured.
3. Until step (1)–(2) execute, **no** ergonomic proxy (`stiffness_proxy_score`, `thermal_burden_proxy_score`), synthetic durability lifetime, or short-horizon precharge-assisted configuration implies physical hardware qualification.
