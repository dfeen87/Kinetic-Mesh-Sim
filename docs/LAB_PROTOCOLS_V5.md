# Kinetic-Mesh-Sim V5 — Laboratory Qualification Protocols & Schemas

> **Protocol Status:** **`PROPOSED_PROTOCOL_NOT_EXECUTED`**. Every test protocol below defines the bench instrumentation, tolerances, schema columns, and acceptance criteria needed to migrate [`provenance.py`](../src/kinetic_mesh/provenance.py) from `assumed`/`literature_range` placeholders (`counts["measured"] = 0`) to empirical hardware data. No physical hardware testing has occurred yet.

---

## 1. Published Bundle Contract (`v5.lab_bundle.1.0`)

- Schema: [`schemas/lab_bundle.v5.json`](../schemas/lab_bundle.v5.json)
- Valid example (synthetic fixture): [`examples/lab/synthetic_walking_fixture/`](../examples/lab/synthetic_walking_fixture/manifest.json)
- Fault-injected negative fixture (clipping + drift rejection test): [`examples/lab/faulted_clipping_fixture/`](../examples/lab/faulted_clipping_fixture/manifest.json)

All raw CSV inputs remain immutable (`raw_files_sha256` digests computed on ingestion); missing values, duplicate IDs/timestamps, clock drift, sensor clipping flags, alignment gaps, or `is_synthetic=True` labeled `measured_lab` raise `LabValidationError` without automatic repair.

---

## 2. Proposed Laboratory Qualification Templates (`NOT EXECUTED`)

| Template ID | Title | Key Measured Columns | Target Parameters | Status |
| :--- | :--- | :--- | :--- | :---: |
| `tpl_harvester_force_sweep` | Harvester Characterization (TENG & PVDF Force Sweep) | `force_n`, `displacement_m`, `v_open_v`, `v_load_v`, `i_load_ma`, `energy_j` | `teng_conv_eff`, `piezo_conv_eff` | `PROPOSED_PROTOCOL_NOT_EXECUTED` |
| `tpl_capacitor_esr_pulse` | Hybrid Storage Capacitance & Pulse ESR Sag Characterization | `capacitance_f`, `v_oc_v`, `v_term_v`, `load_current_ma` | `esr_ohm` | `PROPOSED_PROTOCOL_NOT_EXECUTED` |
| `tpl_pmic_efficiency_sweep` | PMIC Buck/Boost & Bypass Regulator Efficiency Sweep | `v_rail_v`, `i_rail_ma`, `load_power_mw`, `reg_efficiency` | `regulator_eff` | `PROPOSED_PROTOCOL_NOT_EXECUTED` |
| `tpl_ble_burst_brownout` | BLE Beacon Active/Idle Burst & Brownout Threshold Assay | `observed_burst_success`, `observed_v_min_v`, `observed_energy_j` | `startup_cost_j`, `min_operating_voltage_v` | `PROPOSED_PROTOCOL_NOT_EXECUTED` |
| `tpl_progressive_textile_aging` | Progressive Wash, Sweat Immersion & Flex Garment Durability Assay | `wash_cycles`, `sweat_hours`, `flex_cycles`, `observed_encap_retention` | `encap_wash_decay`, `moisture_coeff`, `bus_ohm_per_m` | `PROPOSED_PROTOCOL_NOT_EXECUTED` |
| `tpl_ergonomic_mobility_assessment` | Human-Subjects Stiffness, Thermal Burden & Gait Compliance Protocol | `joint_rom_deg`, `microclimate_temp_c`, `perceived_discomfort_borg_scale` | `stiffness_proxy`, `thermal_burden_proxy` | `PROPOSED_PROTOCOL_NOT_EXECUTED` |
