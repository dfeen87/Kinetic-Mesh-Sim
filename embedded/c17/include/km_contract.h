/*
 * Kinetic-Mesh-Sim V5 — Portable C17 Certified Embedded Runtime Contract
 * License: PolyForm Noncommercial License 1.0.0 — Copyright (c) 2026 Don Michael Feeney, Jr.
 *
 * Strictly fixed-point integer units with checked __uint128_t arithmetic:
 *   energy: nJ (uint64_t), voltage: uV (uint32_t), current: uA (uint32_t),
 *   resistance: mOhm (uint32_t), capacitance: uF (uint32_t), power: uW (uint32_t),
 *   time: us (uint64_t), efficiency: ppm (uint32_t, 1_000_000 = 100%).
 *
 * Python V4.1 (`kinetic_mesh.certified_runtime`) remains the normative float64 reference.
 * All resource demands round UP (ceil); all available capacities/voltages round DOWN (floor).
 */
#ifndef KM_CONTRACT_H
#define KM_CONTRACT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KM_CONTRACT_MAGIC 0x4B4D5635u /* "KMV5" */
#define KM_SCHEMA_MAJOR 5u
#define KM_SCHEMA_MINOR 0u
#define KM_MAX_CHECKPOINTS 64u
#define KM_MAX_CONSUMED_RING 128u

typedef enum {
    KM_DECISION_INSUFFICIENT_EVIDENCE = 0,
    KM_DECISION_ALLOW = 1,
    KM_DECISION_DEFER = 2,
    KM_DECISION_SHED = 3
} km_decision_t;

typedef enum {
    KM_MODE_NOMINAL = 0,
    KM_MODE_DEGRADED_RECOVERY = 1
} km_mode_t;

typedef enum {
    KM_PHASE_IDLE = 0,
    KM_PHASE_PRE_RESERVE = 1,
    KM_PHASE_RESERVED = 2,
    KM_PHASE_EXECUTED_PAID = 3,
    KM_PHASE_COMMITTED_COMPLETE = 4,
    KM_PHASE_UNKNOWN_EXEC = 5
} km_journal_phase_t;

typedef enum {
    KM_OK = 0,
    KM_REASON_UNKNOWN_SCHEMA_VERSION = 1,
    KM_REASON_INVALID_INPUT_OR_OVERFLOW = 2,
    KM_REASON_MISSING_OR_INCOMPLETE_BOUNDS = 3,
    KM_REASON_JOB_NOT_YET_RELEASED = 4,
    KM_REASON_DEADLINE_EXPIRED = 5,
    KM_REASON_RETRY_BUDGET_OR_COMPLETED = 6,
    KM_REASON_ACTIVE_RESERVATION_CONTENTION = 7,
    KM_REASON_DEGRADED_LOW_PRIORITY_BLOCKED = 8,
    KM_REASON_BELOW_V_START = 9,
    KM_REASON_PEAK_CURRENT_OR_DISC = 10,
    KM_REASON_TERMINAL_VOLTAGE_SAG = 11,
    KM_REASON_INSUFFICIENT_ENERGY_ABOVE_RESERVE = 12,
    KM_REASON_FORGED_OR_TAMPERED_CERT = 13,
    KM_REASON_DUPLICATE_OR_REPLAYED_CERT = 14,
    KM_REASON_TASK_OR_BOUNDS_MISMATCH = 15,
    KM_REASON_STALE_STATE_VERSION = 16,
    KM_REASON_EXPIRED_TTL = 17,
    KM_REASON_OVERHEAD_UNPAYABLE_FAIL_CLOSED = 18,
    KM_REASON_NVM_WRITE_FAILED = 19,
    KM_REASON_CHECKPOINT_EXHAUSTED = 20,
    KM_REASON_HAL_ACCOUNTING_VIOLATION = 21,
    KM_REASON_UNKNOWN_EXECUTION = 22,
    KM_REASON_HAL_CLOCK_REGRESSION = 23
} km_reason_t;

/* Explicit evidence presence bits so known-zero ESR/leakage is distinct from absent evidence */
#define KM_BOUND_CAP_NOM     (1u << 0)
#define KM_BOUND_CAP_LOW     (1u << 1)
#define KM_BOUND_CAP_HIGH    (1u << 2)
#define KM_BOUND_V_MAX       (1u << 3)
#define KM_BOUND_V_MIN       (1u << 4)
#define KM_BOUND_ESR         (1u << 5)
#define KM_BOUND_REG_EFF     (1u << 6)
#define KM_BOUND_LEAKAGE     (1u << 7)
#define KM_BOUND_I_MAX       (1u << 8)
#define KM_BOUND_RES_FLOOR   (1u << 9)
#define KM_BOUND_CRIT_RES    (1u << 10)
#define KM_BOUND_SCHED_OH    (1u << 11)
#define KM_BOUND_TTL         (1u << 12)
#define KM_BOUND_MAX_RETRIES (1u << 13)
#define KM_BOUND_ALL_REQ     0x3FFFu
#define KM_MAX_RETRIES_LIMIT 1024u

typedef enum {
    KM_CAT_SENSING = 0,
    KM_CAT_INFERENCE = 1,
    KM_CAT_WIRELESS = 2,
    KM_CAT_LOGGING = 3,
    KM_CAT_INDICATOR = 4
} km_category_t;

typedef struct {
    uint32_t contract_magic;
    uint16_t schema_major;
    uint16_t schema_minor;
    uint32_t present_mask;
    uint32_t capacitance_nom_uf;
    uint32_t capacitance_low_uf;
    uint32_t capacitance_high_uf;
    uint32_t v_max_uv;
    uint32_t v_min_cutoff_uv;
    uint32_t esr_upper_mohm;
    uint32_t reg_eff_lower_ppm;
    uint32_t leakage_upper_uw;
    uint32_t max_current_lower_ua;
    uint64_t reserve_floor_nj;
    uint64_t critical_reserve_nj;
    uint8_t low_priority_threshold;
    uint64_t scheduler_overhead_nj;
    uint64_t certificate_ttl_us;
    uint32_t max_retries;
} km_bounds_t;

typedef struct {
    uint32_t task_numeric_id;
    uint8_t category;
    uint8_t priority;
    uint64_t energy_nj;
    uint32_t peak_power_uw;
    uint64_t duration_us;
    uint64_t startup_cost_nj;
    uint64_t execution_overhead_nj;
    uint32_t min_operating_voltage_uv;
    uint32_t startup_voltage_uv;
} km_task_spec_t;

typedef struct {
    uint32_t job_id;
    uint64_t release_us;
    uint64_t deadline_us;
    km_task_spec_t spec;
} km_job_t;

typedef struct {
    uint32_t contract_magic;
    uint16_t schema_major;
    uint16_t schema_minor;
    uint32_t reason_mask;
    uint64_t certificate_id;
    km_decision_t decision;
    uint32_t task_numeric_id;
    uint32_t job_id;
    uint8_t category;
    uint64_t release_us;
    uint64_t deadline_us;
    uint64_t task_spec_hash;
    uint64_t bounds_hash;
    uint64_t state_version;
    uint64_t issued_at_us;
    uint64_t valid_until_us;
    uint64_t reserved_energy_nj;
    uint32_t peak_current_worst_ua;
    uint32_t projected_end_v_term_uv;
    uint64_t available_above_reserve_nj;
    km_mode_t runtime_mode;
    bool evidence_complete;
    uint64_t authority_digest;
} km_cert_t;

typedef struct {
    uint32_t job_id;
    uint32_t task_numeric_id;
    uint8_t category;
    uint32_t attempt_count;
    uint32_t interrupted_attempts;
    bool completed;
    bool failed_closed;
    bool unknown_outcome;
    uint64_t deadline_us;
    uint64_t last_update_us;
} km_checkpoint_t;

typedef struct {
    uint32_t contract_magic;
    uint16_t schema_major;
    uint16_t schema_minor;
    uint64_t time_us;
    uint64_t state_version;
    uint64_t e_cap_nj;
    bool is_on;
    km_mode_t mode;
    uint8_t degraded_recoveries_left;
    km_journal_phase_t journal_phase;
    uint32_t in_flight_job_id;
    uint64_t active_reservation_nj;
    uint32_t reserved_job_id;
    uint64_t reserved_cert_id;
    uint64_t scheduler_overhead_nj;
    uint64_t useful_by_category_nj[5];
    uint64_t wasted_interrupted_nj;
    uint32_t brownout_count;
    uint32_t unknown_exec_count;
    uint32_t evicted_retired_checkpoints;
    uint32_t checkpoint_count;
    km_checkpoint_t checkpoints[KM_MAX_CHECKPOINTS];
    uint32_t consumed_count;
    uint32_t consumed_cursor;
    uint64_t consumed_certs[KM_MAX_CONSUMED_RING];
    uint64_t authority_key;
} km_journal_t;

typedef struct {
    uint64_t certificate_id;
    uint64_t total_nj;
    uint64_t reserved_energy_nj;
    uint64_t req_floor_nj;
    uint64_t reserve_nj;
    uint64_t available_above_reserve_nj;
    uint32_t v_oc_low_uv;
    uint32_t peak_current_worst_ua;
    uint32_t projected_start_v_term_uv;
    uint32_t projected_end_v_term_uv;
    bool boot_ok;
    bool current_ok;
    bool volt_ok;
    bool energy_ok;
} km_demand_eval_t;

/* Core runtime entrypoints implemented in km_runtime.c */
km_reason_t km_validate_bounds(const km_bounds_t *bounds);
km_reason_t km_eval_conservative_demand(
    uint64_t e_cap_nj,
    bool is_on,
    const km_bounds_t *bounds,
    const km_task_spec_t *spec,
    km_mode_t mode,
    km_demand_eval_t *out_eval
);
km_reason_t km_certify_admission(
    const km_journal_t *kernel,
    const km_bounds_t *bounds,
    const km_job_t *job,
    km_cert_t *out_cert
);
km_reason_t km_revalidate_and_authorize(
    km_journal_t *kernel,
    const km_bounds_t *bounds,
    const km_cert_t *cert,
    const km_job_t *job
);
km_reason_t km_deduct_scheduler_overhead(
    km_journal_t *kernel,
    const km_bounds_t *bounds,
    const km_task_spec_t *spec
);
uint64_t km_hash_task_spec(const km_job_t *job);
uint64_t km_hash_bounds(const km_bounds_t *bounds);
size_t km_sizeof_kernel_state(void);
size_t km_sizeof_cert(void);

#ifdef __cplusplus
}
#endif

#endif /* KM_CONTRACT_H */
