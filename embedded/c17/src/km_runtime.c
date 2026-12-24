/*
 * Kinetic-Mesh-Sim V5 — Portable C17 Certified Energy-Aware Runtime Kernel
 * License: PolyForm Noncommercial License 1.0.0 — Copyright (c) 2026 Don Michael Feeney, Jr.
 *
 * Strictly fixed-point uint64_t / __uint128_t checked arithmetic with explicit conservative rounding:
 * - Zero dynamic allocation (`malloc`/`free`) in core execution paths.
 * - Rejects schema mismatch, arithmetic overflow, division by zero, tampered/replayed
 *   certificates, mutated task specs, unreleased tasks, and unpayable overhead.
 */
#include "km_contract.h"
#include "km_hal.h"

#include <string.h>

#ifdef __SIZEOF_INT128__
typedef __uint128_t km_u128_t;
#else
#error "C17 target requires 128-bit unsigned intermediate support (__uint128_t)"
#endif

static inline bool km_checked_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a > UINT64_MAX - b) {
        return false;
    }
    *out = a + b;
    return true;
}

static inline bool km_checked_u128_to_u64(km_u128_t val, uint64_t *out) {
    if (val > (km_u128_t)UINT64_MAX) {
        return false;
    }
    *out = (uint64_t)val;
    return true;
}

static inline bool km_mul_div_ceil_u64(km_u128_t num, uint64_t den, uint64_t *out) {
    if (den == 0u) {
        return false;
    }
    km_u128_t q = (num + (km_u128_t)(den - 1u)) / (km_u128_t)den;
    return km_checked_u128_to_u64(q, out);
}

/* Exact floor integer square root over 128-bit operand via binary digit-by-digit search */
static uint64_t km_isqrt_u128_floor(km_u128_t x) {
    if (x == 0u) {
        return 0u;
    }
    km_u128_t bit = ((km_u128_t)1u) << 126;
    while (bit > x) {
        bit >>= 2;
    }
    km_u128_t res = 0u;
    km_u128_t rem = x;
    while (bit != 0u) {
        if (rem >= res + bit) {
            rem -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return (uint64_t)res;
}

static uint64_t km_fnv1a_update(uint64_t h, const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t km_hash_task_spec(const km_job_t *job) {
    uint64_t h = 14695981039346656037ULL;
    h = km_fnv1a_update(h, &job->job_id, sizeof(job->job_id));
    h = km_fnv1a_update(h, &job->release_us, sizeof(job->release_us));
    h = km_fnv1a_update(h, &job->deadline_us, sizeof(job->deadline_us));
    h = km_fnv1a_update(h, &job->spec.task_numeric_id, sizeof(job->spec.task_numeric_id));
    h = km_fnv1a_update(h, &job->spec.category, sizeof(job->spec.category));
    h = km_fnv1a_update(h, &job->spec.priority, sizeof(job->spec.priority));
    h = km_fnv1a_update(h, &job->spec.energy_nj, sizeof(job->spec.energy_nj));
    h = km_fnv1a_update(h, &job->spec.peak_power_uw, sizeof(job->spec.peak_power_uw));
    h = km_fnv1a_update(h, &job->spec.duration_us, sizeof(job->spec.duration_us));
    h = km_fnv1a_update(h, &job->spec.startup_cost_nj, sizeof(job->spec.startup_cost_nj));
    h = km_fnv1a_update(h, &job->spec.execution_overhead_nj, sizeof(job->spec.execution_overhead_nj));
    h = km_fnv1a_update(h, &job->spec.min_operating_voltage_uv, sizeof(job->spec.min_operating_voltage_uv));
    h = km_fnv1a_update(h, &job->spec.startup_voltage_uv, sizeof(job->spec.startup_voltage_uv));
    return h;
}

uint64_t km_hash_bounds(const km_bounds_t *b) {
    uint64_t h = 14695981039346656037ULL;
    h = km_fnv1a_update(h, &b->contract_magic, sizeof(b->contract_magic));
    h = km_fnv1a_update(h, &b->schema_major, sizeof(b->schema_major));
    h = km_fnv1a_update(h, &b->schema_minor, sizeof(b->schema_minor));
    h = km_fnv1a_update(h, &b->present_mask, sizeof(b->present_mask));
    h = km_fnv1a_update(h, &b->capacitance_nom_uf, sizeof(b->capacitance_nom_uf));
    h = km_fnv1a_update(h, &b->capacitance_low_uf, sizeof(b->capacitance_low_uf));
    h = km_fnv1a_update(h, &b->capacitance_high_uf, sizeof(b->capacitance_high_uf));
    h = km_fnv1a_update(h, &b->v_max_uv, sizeof(b->v_max_uv));
    h = km_fnv1a_update(h, &b->v_min_cutoff_uv, sizeof(b->v_min_cutoff_uv));
    h = km_fnv1a_update(h, &b->esr_upper_mohm, sizeof(b->esr_upper_mohm));
    h = km_fnv1a_update(h, &b->reg_eff_lower_ppm, sizeof(b->reg_eff_lower_ppm));
    h = km_fnv1a_update(h, &b->leakage_upper_uw, sizeof(b->leakage_upper_uw));
    h = km_fnv1a_update(h, &b->max_current_lower_ua, sizeof(b->max_current_lower_ua));
    h = km_fnv1a_update(h, &b->reserve_floor_nj, sizeof(b->reserve_floor_nj));
    h = km_fnv1a_update(h, &b->critical_reserve_nj, sizeof(b->critical_reserve_nj));
    h = km_fnv1a_update(h, &b->low_priority_threshold, sizeof(b->low_priority_threshold));
    h = km_fnv1a_update(h, &b->scheduler_overhead_nj, sizeof(b->scheduler_overhead_nj));
    h = km_fnv1a_update(h, &b->certificate_ttl_us, sizeof(b->certificate_ttl_us));
    h = km_fnv1a_update(h, &b->max_retries, sizeof(b->max_retries));
    return h;
}

/*
 * Non-cryptographic FNV-1a structural integrity tag binding authority fields against
 * accidental caller/API modification. NOT a cryptographic defense against malicious
 * trusted-memory modification.
 */
static uint64_t km_compute_authority_digest(const km_cert_t *c, uint64_t key) {
    uint64_t h = 14695981039346656037ULL;
    uint8_t dec_u8 = (uint8_t)c->decision;
    uint8_t mode_u8 = (uint8_t)c->runtime_mode;
    uint8_t ev_u8 = c->evidence_complete ? 1u : 0u;
    h = km_fnv1a_update(h, &c->certificate_id, sizeof(c->certificate_id));
    h = km_fnv1a_update(h, &dec_u8, sizeof(dec_u8));
    h = km_fnv1a_update(h, &c->task_numeric_id, sizeof(c->task_numeric_id));
    h = km_fnv1a_update(h, &c->job_id, sizeof(c->job_id));
    h = km_fnv1a_update(h, &c->category, sizeof(c->category));
    h = km_fnv1a_update(h, &c->release_us, sizeof(c->release_us));
    h = km_fnv1a_update(h, &c->deadline_us, sizeof(c->deadline_us));
    h = km_fnv1a_update(h, &c->task_spec_hash, sizeof(c->task_spec_hash));
    h = km_fnv1a_update(h, &c->bounds_hash, sizeof(c->bounds_hash));
    h = km_fnv1a_update(h, &c->state_version, sizeof(c->state_version));
    h = km_fnv1a_update(h, &c->issued_at_us, sizeof(c->issued_at_us));
    h = km_fnv1a_update(h, &c->valid_until_us, sizeof(c->valid_until_us));
    h = km_fnv1a_update(h, &c->reserved_energy_nj, sizeof(c->reserved_energy_nj));
    h = km_fnv1a_update(h, &mode_u8, sizeof(mode_u8));
    h = km_fnv1a_update(h, &ev_u8, sizeof(ev_u8));
    h = km_fnv1a_update(h, &key, sizeof(key));
    return h ^ (h >> 33);
}

km_reason_t km_validate_bounds(const km_bounds_t *b) {
    if (b == NULL) {
        return KM_REASON_MISSING_OR_INCOMPLETE_BOUNDS;
    }
    if (b->contract_magic != KM_CONTRACT_MAGIC || b->schema_major != KM_SCHEMA_MAJOR ||
        b->schema_minor != KM_SCHEMA_MINOR) {
        return KM_REASON_UNKNOWN_SCHEMA_VERSION;
    }
    /* Distinguish absent evidence from valid explicit zero (e.g. zero ESR / leakage) */
    if ((b->present_mask & KM_BOUND_ALL_REQ) != KM_BOUND_ALL_REQ) {
        return KM_REASON_MISSING_OR_INCOMPLETE_BOUNDS;
    }
    if (b->capacitance_nom_uf == 0u || b->capacitance_low_uf == 0u || b->capacitance_high_uf == 0u) {
        return KM_REASON_MISSING_OR_INCOMPLETE_BOUNDS;
    }
    if (b->capacitance_low_uf > b->capacitance_high_uf ||
        b->capacitance_nom_uf < b->capacitance_low_uf ||
        b->capacitance_nom_uf > b->capacitance_high_uf) {
        return KM_REASON_MISSING_OR_INCOMPLETE_BOUNDS;
    }
    if (b->v_max_uv == 0u || b->v_min_cutoff_uv == 0u || b->v_min_cutoff_uv > b->v_max_uv) {
        return KM_REASON_MISSING_OR_INCOMPLETE_BOUNDS;
    }
    if (b->reg_eff_lower_ppm == 0u || b->reg_eff_lower_ppm > 1000000u) {
        return KM_REASON_MISSING_OR_INCOMPLETE_BOUNDS;
    }
    if (b->max_current_lower_ua == 0u || b->certificate_ttl_us == 0u || b->max_retries > KM_MAX_RETRIES_LIMIT) {
        return KM_REASON_MISSING_OR_INCOMPLETE_BOUNDS;
    }
    return KM_OK;
}

static km_reason_t km_validate_journal(const km_journal_t *k) {
    if (k == NULL) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }
    if (k->contract_magic != KM_CONTRACT_MAGIC || k->schema_major != KM_SCHEMA_MAJOR ||
        k->schema_minor != KM_SCHEMA_MINOR) {
        return KM_REASON_UNKNOWN_SCHEMA_VERSION;
    }
    if ((uint32_t)k->mode > (uint32_t)KM_MODE_DEGRADED_RECOVERY ||
        (uint32_t)k->journal_phase > (uint32_t)KM_PHASE_UNKNOWN_EXEC ||
        k->checkpoint_count > KM_MAX_CHECKPOINTS ||
        k->consumed_count > KM_MAX_CONSUMED_RING ||
        k->consumed_cursor >= KM_MAX_CONSUMED_RING) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }
    return KM_OK;
}

static bool km_validate_task_spec(const km_task_spec_t *s) {
    if (s == NULL) {
        return false;
    }
    if (s->category > KM_CAT_INDICATOR) {
        return false;
    }
    if (s->energy_nj == 0u || s->peak_power_uw == 0u || s->duration_us == 0u) {
        return false;
    }
    if (s->min_operating_voltage_uv == 0u || s->startup_voltage_uv < s->min_operating_voltage_uv) {
        return false;
    }
    /* Reject physical mismatch between energy_nj and peak_power_uw * duration_us / 1000 */
    km_u128_t e_pj = (km_u128_t)s->energy_nj * 1000ULL;
    km_u128_t p_x_d_pj = (km_u128_t)s->peak_power_uw * (km_u128_t)s->duration_us;
    km_u128_t diff_pj = (e_pj >= p_x_d_pj) ? (e_pj - p_x_d_pj) : (p_x_d_pj - e_pj);
    km_u128_t tol_pj = ((km_u128_t)s->peak_power_uw * 2ULL)
                       + ((km_u128_t)s->duration_us * 2ULL)
                       + 2000ULL
                       + (p_x_d_pj / 500ULL);
    if (diff_pj > tol_pj) {
        return false;
    }
    return true;
}

/* Solve worst-case quadratic terminal voltage V_term (floor, uV) and current I (ceil, uA) from E (nJ) */
static bool km_solve_point_conservative(
    uint64_t e_nj,
    uint32_t c_floor_uf,
    uint32_t esr_mohm,
    uint32_t p_term_hi_uw,
    uint32_t v_min_uv,
    uint32_t i_max_ua,
    uint32_t *out_v_term_uv,
    uint32_t *out_i_ua,
    uint32_t *out_v_oc_uv
) {
    if (c_floor_uf == 0u) {
        return false;
    }
    /* V_oc^2 (uV^2) = 2e9 * E_nJ / C_uF (rounded DOWN conservatively) */
    km_u128_t num_voc2 = (km_u128_t)2000000000ULL * (km_u128_t)e_nj;
    km_u128_t voc2 = num_voc2 / (km_u128_t)c_floor_uf;
    uint64_t v_oc_uv64 = km_isqrt_u128_floor(voc2);
    if (v_oc_uv64 > UINT32_MAX) {
        return false;
    }
    *out_v_oc_uv = (uint32_t)v_oc_uv64;
    if (v_oc_uv64 < v_min_uv) {
        *out_v_term_uv = 0u;
        *out_i_ua = UINT32_MAX;
        return false;
    }

    km_u128_t voc_sq = (km_u128_t)v_oc_uv64 * (km_u128_t)v_oc_uv64;
    km_u128_t sub_term = (km_u128_t)4000ULL * (km_u128_t)esr_mohm * (km_u128_t)p_term_hi_uw;
    if (sub_term > voc_sq) {
        *out_v_term_uv = 0u;
        *out_i_ua = UINT32_MAX;
        return false;
    }
    uint64_t root = km_isqrt_u128_floor(voc_sq - sub_term);
    uint64_t denom_uv = v_oc_uv64 + root;
    if (denom_uv == 0u) {
        return false;
    }
    uint64_t v_term_uv = denom_uv / 2u; /* Floor */
    uint64_t i_ua64 = 0u;
    if (!km_mul_div_ceil_u64((km_u128_t)2000000ULL * (km_u128_t)p_term_hi_uw, denom_uv, &i_ua64) ||
        i_ua64 > UINT32_MAX) {
        return false;
    }
    *out_v_term_uv = (uint32_t)v_term_uv;
    *out_i_ua = (uint32_t)i_ua64;
    return (*out_v_term_uv >= v_min_uv) && (*out_i_ua <= i_max_ua);
}

km_reason_t km_eval_conservative_demand(
    uint64_t e_cap_nj,
    bool is_on,
    const km_bounds_t *b,
    const km_task_spec_t *spec,
    km_mode_t mode,
    km_demand_eval_t *out
) {
    memset(out, 0, sizeof(*out));
    km_reason_t b_err = km_validate_bounds(b);
    if (b_err != KM_OK) {
        return b_err;
    }
    if (!km_validate_task_spec(spec)) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }

    uint32_t c_floor_uf = (b->capacitance_high_uf > b->capacitance_nom_uf)
                              ? b->capacitance_high_uf
                              : b->capacitance_nom_uf;
    uint32_t v_min_eff_uv = (spec->min_operating_voltage_uv > b->v_min_cutoff_uv)
                                ? spec->min_operating_voltage_uv
                                : b->v_min_cutoff_uv;
    uint32_t v_start_eff_uv =
        (spec->startup_voltage_uv > v_min_eff_uv) ? spec->startup_voltage_uv : v_min_eff_uv;
    if (v_min_eff_uv > b->v_max_uv || v_start_eff_uv > b->v_max_uv) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }

    /* V_oc_low (floor) at C_high */
    km_u128_t voc_low_sq = ((km_u128_t)2000000000ULL * (km_u128_t)e_cap_nj) / (km_u128_t)b->capacitance_high_uf;
    uint64_t v_oc_low64 = km_isqrt_u128_floor(voc_low_sq);
    if (v_oc_low64 > UINT32_MAX) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }
    out->v_oc_low_uv = (uint32_t)v_oc_low64;

    /* E_min_floor (ceil) = ceil(C_floor_uF * V_min_uv^2 / 2e9) */
    km_u128_t vmin_sq = (km_u128_t)v_min_eff_uv * (km_u128_t)v_min_eff_uv;
    uint64_t e_min_floor_nj = 0u;
    if (!km_mul_div_ceil_u64((km_u128_t)c_floor_uf * vmin_sq, 2000000000ULL, &e_min_floor_nj)) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }

    uint64_t e_boot_nj = is_on ? 0u : spec->startup_cost_nj;
    uint64_t e_pre_nj = 0u;
    if (!km_checked_add_u64(b->scheduler_overhead_nj, e_boot_nj, &e_pre_nj) ||
        !km_checked_add_u64(e_pre_nj, spec->execution_overhead_nj, &e_pre_nj)) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }
    uint64_t e_after_pre_nj = (e_cap_nj > e_pre_nj) ? (e_cap_nj - e_pre_nj) : 0u;

    /* p_term_hi_uw = ceil(peak_power_uw * 1e6 / eta_lo_ppm) */
    uint64_t p_term_hi64 = 0u;
    if (!km_mul_div_ceil_u64((km_u128_t)spec->peak_power_uw * 1000000ULL, b->reg_eff_lower_ppm, &p_term_hi64) ||
        p_term_hi64 > UINT32_MAX) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }
    uint32_t p_term_hi_uw = (uint32_t)p_term_hi64;

    uint32_t pt0_vterm = 0u, pt0_i = 0u, pt0_voc = 0u;
    bool pt0_ok = km_solve_point_conservative(
        e_after_pre_nj, c_floor_uf, b->esr_upper_mohm, p_term_hi_uw, v_min_eff_uv,
        b->max_current_lower_ua, &pt0_vterm, &pt0_i, &pt0_voc
    );
    out->projected_start_v_term_uv = pt0_vterm;

    /* Worst-case current at V_min_eff_uv */
    km_u128_t four_r_p = (km_u128_t)4000ULL * (km_u128_t)b->esr_upper_mohm * (km_u128_t)p_term_hi_uw;
    bool disc_ok = (four_r_p <= vmin_sq);
    uint64_t i_worst_ua64 = UINT32_MAX;
    uint64_t e_burst_worst_nj = UINT64_MAX;
    uint64_t e_sag_floor_nj = e_min_floor_nj;

    if (disc_ok) {
        uint64_t root_min = km_isqrt_u128_floor(vmin_sq - four_r_p);
        uint64_t denom_min = (uint64_t)v_min_eff_uv + root_min;
        if (!km_mul_div_ceil_u64((km_u128_t)2000000ULL * (km_u128_t)p_term_hi_uw, denom_min, &i_worst_ua64) ||
            i_worst_ua64 > UINT32_MAX) {
            return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
        }
        /* p_esr_worst_uw = ceil(I_worst_uA^2 * R_esr_mOhm / 1e9) */
        km_u128_t i2r = (km_u128_t)i_worst_ua64 * (km_u128_t)i_worst_ua64 * (km_u128_t)b->esr_upper_mohm;
        uint64_t p_esr_uw = 0u;
        if (!km_mul_div_ceil_u64(i2r, 1000000000ULL, &p_esr_uw)) {
            return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
        }
        uint64_t p_tot_uw = 0u;
        if (!km_checked_add_u64(p_term_hi64, p_esr_uw, &p_tot_uw) ||
            !km_checked_add_u64(p_tot_uw, b->leakage_upper_uw, &p_tot_uw)) {
            return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
        }
        /* e_burst_nj = ceil(p_tot_uw * duration_us / 1000) */
        if (!km_mul_div_ceil_u64((km_u128_t)p_tot_uw * (km_u128_t)spec->duration_us, 1000ULL, &e_burst_worst_nj)) {
            return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
        }
        /* V_oc_end_req = v_min + ceil(I_worst_uA * esr_mOhm / 1000) */
        uint64_t v_sag_uv = 0u;
        if (!km_mul_div_ceil_u64((km_u128_t)i_worst_ua64 * (km_u128_t)b->esr_upper_mohm, 1000ULL, &v_sag_uv)) {
            return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
        }
        uint64_t v_oc_end_req = 0u;
        if (!km_checked_add_u64((uint64_t)v_min_eff_uv, v_sag_uv, &v_oc_end_req)) {
            return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
        }
        if (!km_mul_div_ceil_u64((km_u128_t)c_floor_uf * (km_u128_t)v_oc_end_req * (km_u128_t)v_oc_end_req, 2000000000ULL, &e_sag_floor_nj)) {
            return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
        }
    }

    uint64_t req_floor_nj = (e_min_floor_nj > e_sag_floor_nj) ? e_min_floor_nj : e_sag_floor_nj;
    uint64_t base_res_nj = (spec->priority < b->low_priority_threshold) ? b->reserve_floor_nj : b->critical_reserve_nj;
    if (mode == KM_MODE_DEGRADED_RECOVERY) {
        uint64_t scaled = 0u;
        if (!km_mul_div_ceil_u64((km_u128_t)base_res_nj * 3ULL, 2ULL, &scaled)) {
            return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
        }
        uint64_t degraded_floor = (spec->priority < b->low_priority_threshold) ? b->reserve_floor_nj : scaled;
        base_res_nj = (scaled > degraded_floor) ? scaled : degraded_floor;
    }

    uint64_t e_cost_total_nj = UINT64_MAX;
    uint64_t e_required_total_nj = UINT64_MAX;
    if (disc_ok) {
        if (!km_checked_add_u64(e_pre_nj, e_burst_worst_nj, &e_cost_total_nj)) {
            return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
        }
        uint64_t floor_plus_res = 0u;
        if (!km_checked_add_u64(req_floor_nj, base_res_nj, &floor_plus_res) ||
            !km_checked_add_u64(floor_plus_res, e_cost_total_nj, &e_required_total_nj)) {
            return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
        }
    }

    uint64_t floor_plus_res = 0u;
    if (!km_checked_add_u64(req_floor_nj, base_res_nj, &floor_plus_res)) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }
    uint64_t e_after_end = (disc_ok && e_cap_nj > e_cost_total_nj) ? (e_cap_nj - e_cost_total_nj) : 0u;
    uint32_t pend_vterm = 0u, pend_i = 0u, pend_voc = 0u;
    bool pend_ok = disc_ok && (e_after_end >= req_floor_nj) &&
                   km_solve_point_conservative(
                       e_after_end, c_floor_uf, b->esr_upper_mohm, p_term_hi_uw, v_min_eff_uv,
                       b->max_current_lower_ua, &pend_vterm, &pend_i, &pend_voc
                   );

    uint64_t boot_cost_sum = 0u;
    if (!km_checked_add_u64(b->scheduler_overhead_nj, e_boot_nj, &boot_cost_sum)) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }
    bool boot_ok = is_on || (
        v_oc_low64 >= (uint64_t)v_start_eff_uv &&
        e_cap_nj >= boot_cost_sum &&
        (e_cap_nj - boot_cost_sum) >= e_min_floor_nj
    );

    out->reserved_energy_nj = e_cost_total_nj;
    out->total_nj = e_required_total_nj;
    out->req_floor_nj = req_floor_nj;
    out->reserve_nj = base_res_nj;
    out->available_above_reserve_nj = (e_cap_nj > floor_plus_res) ? (e_cap_nj - floor_plus_res) : 0u;
    out->peak_current_worst_ua = (pt0_i > (uint32_t)i_worst_ua64) ? pt0_i : (uint32_t)i_worst_ua64;
    out->projected_end_v_term_uv = pend_vterm;
    out->boot_ok = boot_ok;
    out->current_ok = disc_ok && pt0_ok && (pt0_i <= b->max_current_lower_ua) && (i_worst_ua64 <= b->max_current_lower_ua);
    out->volt_ok = disc_ok && pt0_ok && pend_ok && (pt0_vterm >= v_min_eff_uv) && (pend_vterm >= v_min_eff_uv);
    out->energy_ok = disc_ok && (e_cap_nj >= e_required_total_nj);
    return KM_OK;
}

static const km_checkpoint_t *km_find_checkpoint(const km_journal_t *k, uint32_t job_id) {
    for (uint32_t i = 0; i < k->checkpoint_count && i < KM_MAX_CHECKPOINTS; i++) {
        if (k->checkpoints[i].job_id == job_id) {
            return &k->checkpoints[i];
        }
    }
    return NULL;
}

static int32_t km_find_evictable_checkpoint_idx(const km_journal_t *k) {
    if (k->checkpoint_count < KM_MAX_CHECKPOINTS) {
        return -1;
    }
    int32_t best_idx = -1;
    uint64_t oldest_update = UINT64_MAX;
    for (uint32_t i = 0; i < k->checkpoint_count && i < KM_MAX_CHECKPOINTS; i++) {
        const km_checkpoint_t *ck = &k->checkpoints[i];
        bool retired = ck->completed || ck->failed_closed || ck->unknown_outcome;
        if (retired && k->time_us > ck->deadline_us && ck->job_id != k->in_flight_job_id) {
            if (best_idx < 0 || ck->last_update_us <= oldest_update) {
                oldest_update = ck->last_update_us;
                best_idx = (int32_t)i;
            }
        }
    }
    return best_idx;
}

static bool km_has_checkpoint_capacity(const km_journal_t *k, uint32_t job_id) {
    if (km_find_checkpoint(k, job_id) != NULL) {
        return true;
    }
    if (k->checkpoint_count < KM_MAX_CHECKPOINTS) {
        return true;
    }
    return km_find_evictable_checkpoint_idx(k) >= 0;
}

static km_checkpoint_t *km_get_or_create_checkpoint(km_journal_t *k, const km_job_t *job) {
    for (uint32_t i = 0; i < k->checkpoint_count && i < KM_MAX_CHECKPOINTS; i++) {
        if (k->checkpoints[i].job_id == job->job_id) {
            return &k->checkpoints[i];
        }
    }
    km_checkpoint_t *ck = NULL;
    if (k->checkpoint_count < KM_MAX_CHECKPOINTS) {
        ck = &k->checkpoints[k->checkpoint_count++];
    } else {
        int32_t ev_idx = km_find_evictable_checkpoint_idx(k);
        if (ev_idx < 0) {
            return NULL;
        }
        ck = &k->checkpoints[(uint32_t)ev_idx];
        k->evicted_retired_checkpoints++;
    }
    memset(ck, 0, sizeof(*ck));
    ck->job_id = job->job_id;
    ck->task_numeric_id = job->spec.task_numeric_id;
    ck->category = job->spec.category;
    ck->deadline_us = job->deadline_us;
    ck->last_update_us = k->time_us;
    return ck;
}

static bool km_is_cert_consumed(const km_journal_t *k, uint64_t cid) {
    uint32_t limit = (k->consumed_count < KM_MAX_CONSUMED_RING) ? k->consumed_count : KM_MAX_CONSUMED_RING;
    for (uint32_t i = 0; i < limit; i++) {
        if (k->consumed_certs[i] == cid) {
            return true;
        }
    }
    return false;
}

static void km_record_consumed_cert(km_journal_t *k, uint64_t cid) {
    uint32_t idx = k->consumed_cursor % KM_MAX_CONSUMED_RING;
    k->consumed_certs[idx] = cid;
    k->consumed_cursor = (k->consumed_cursor + 1u) % KM_MAX_CONSUMED_RING;
    if (k->consumed_count < KM_MAX_CONSUMED_RING) {
        k->consumed_count++;
    }
}

km_reason_t km_certify_admission(
    const km_journal_t *k,
    const km_bounds_t *b,
    const km_job_t *job,
    km_cert_t *out
) {
    memset(out, 0, sizeof(*out));
    out->contract_magic = KM_CONTRACT_MAGIC;
    out->schema_major = KM_SCHEMA_MAJOR;
    out->schema_minor = KM_SCHEMA_MINOR;
    if (k == NULL || b == NULL || job == NULL) {
        out->decision = KM_DECISION_INSUFFICIENT_EVIDENCE;
        out->reason_mask = (1u << KM_REASON_INVALID_INPUT_OR_OVERFLOW);
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }
    km_reason_t j_err = km_validate_journal(k);
    if (j_err != KM_OK) {
        out->decision = KM_DECISION_INSUFFICIENT_EVIDENCE;
        out->reason_mask = (1u << (uint32_t)j_err);
        return j_err;
    }

    if (k->journal_phase == KM_PHASE_UNKNOWN_EXEC) {
        out->decision = KM_DECISION_INSUFFICIENT_EVIDENCE;
        out->reason_mask = (1u << KM_REASON_UNKNOWN_EXECUTION);
        return KM_REASON_UNKNOWN_EXECUTION;
    }
    km_reason_t b_err = km_validate_bounds(b);
    out->task_numeric_id = job->spec.task_numeric_id;
    out->job_id = job->job_id;
    out->category = job->spec.category;
    out->release_us = job->release_us;
    out->deadline_us = job->deadline_us;
    out->task_spec_hash = km_hash_task_spec(job);
    out->bounds_hash = km_hash_bounds(b);
    out->state_version = k->state_version;
    out->issued_at_us = k->time_us;
    uint64_t valid_until = 0u;
    if (!km_checked_add_u64(k->time_us, b->certificate_ttl_us, &valid_until)) {
        out->decision = KM_DECISION_INSUFFICIENT_EVIDENCE;
        out->reason_mask = (1u << KM_REASON_INVALID_INPUT_OR_OVERFLOW);
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }
    out->valid_until_us = valid_until;
    out->runtime_mode = k->mode;
    out->evidence_complete = (b_err == KM_OK);

    /* Generate unique certificate ID */
    uint64_t id_h = 14695981039346656037ULL;
    id_h = km_fnv1a_update(id_h, &out->task_spec_hash, sizeof(out->task_spec_hash));
    id_h = km_fnv1a_update(id_h, &out->bounds_hash, sizeof(out->bounds_hash));
    id_h = km_fnv1a_update(id_h, &k->state_version, sizeof(k->state_version));
    id_h = km_fnv1a_update(id_h, &k->time_us, sizeof(k->time_us));
    id_h = km_fnv1a_update(id_h, &k->e_cap_nj, sizeof(k->e_cap_nj));
    out->certificate_id = id_h ^ (id_h >> 29);

    km_reason_t ret_reason = KM_OK;
    if (b_err != KM_OK) {
        out->decision = KM_DECISION_INSUFFICIENT_EVIDENCE;
        out->reason_mask = (1u << (uint32_t)b_err);
        ret_reason = b_err;
    } else if (!km_validate_task_spec(&job->spec) || job->deadline_us < job->release_us) {
        out->decision = KM_DECISION_INSUFFICIENT_EVIDENCE;
        out->reason_mask = (1u << KM_REASON_INVALID_INPUT_OR_OVERFLOW);
        ret_reason = KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    } else {
        uint64_t latest_start_us = 0u;
        bool dl_valid = (job->deadline_us >= job->spec.duration_us);
        if (dl_valid) {
            latest_start_us = job->deadline_us - job->spec.duration_us;
        }
        const km_checkpoint_t *ck = km_find_checkpoint(k, job->job_id);
        uint32_t attempts = ck ? ck->attempt_count : 0u;

        if (k->time_us < job->release_us) {
            uint64_t min_finish = 0u;
            bool ok_sum = km_checked_add_u64(job->release_us, job->spec.duration_us, &min_finish);
            if (!ok_sum || min_finish > job->deadline_us) {
                out->decision = KM_DECISION_SHED;
                out->reason_mask = (1u << KM_REASON_JOB_NOT_YET_RELEASED) | (1u << KM_REASON_DEADLINE_EXPIRED);
                ret_reason = KM_REASON_DEADLINE_EXPIRED;
            } else {
                out->decision = KM_DECISION_DEFER;
                out->reason_mask = (1u << KM_REASON_JOB_NOT_YET_RELEASED);
                ret_reason = KM_REASON_JOB_NOT_YET_RELEASED;
            }
        } else if (!dl_valid || k->time_us > latest_start_us) {
            out->decision = KM_DECISION_SHED;
            out->reason_mask = (1u << KM_REASON_DEADLINE_EXPIRED);
            ret_reason = KM_REASON_DEADLINE_EXPIRED;
        } else if (attempts >= b->max_retries + 1u ||
                   (ck != NULL && (ck->completed || ck->failed_closed || ck->unknown_outcome))) {
            out->decision = KM_DECISION_SHED;
            out->reason_mask = (1u << KM_REASON_RETRY_BUDGET_OR_COMPLETED);
            ret_reason = KM_REASON_RETRY_BUDGET_OR_COMPLETED;
        } else if (!km_has_checkpoint_capacity(k, job->job_id)) {
            out->decision = KM_DECISION_SHED;
            out->reason_mask = (1u << KM_REASON_CHECKPOINT_EXHAUSTED);
            ret_reason = KM_REASON_CHECKPOINT_EXHAUSTED;
        } else if (k->active_reservation_nj > 0u && k->reserved_job_id != job->job_id) {
            out->decision = (k->time_us < latest_start_us) ? KM_DECISION_DEFER : KM_DECISION_SHED;
            out->reason_mask = (1u << KM_REASON_ACTIVE_RESERVATION_CONTENTION);
            ret_reason = KM_REASON_ACTIVE_RESERVATION_CONTENTION;
        } else if (k->mode == KM_MODE_DEGRADED_RECOVERY && job->spec.priority < b->low_priority_threshold) {
            out->decision = (k->time_us < latest_start_us) ? KM_DECISION_DEFER : KM_DECISION_SHED;
            out->reason_mask = (1u << KM_REASON_DEGRADED_LOW_PRIORITY_BLOCKED);
            ret_reason = KM_REASON_DEGRADED_LOW_PRIORITY_BLOCKED;
        } else {
            km_demand_eval_t ev;
            km_reason_t ev_err = km_eval_conservative_demand(k->e_cap_nj, k->is_on, b, &job->spec, k->mode, &ev);
            if (ev_err != KM_OK) {
                out->decision = KM_DECISION_INSUFFICIENT_EVIDENCE;
                out->reason_mask = (1u << (uint32_t)ev_err);
                ret_reason = ev_err;
            } else {
                out->peak_current_worst_ua = ev.peak_current_worst_ua;
                out->projected_end_v_term_uv = ev.projected_end_v_term_uv;
                out->available_above_reserve_nj = ev.available_above_reserve_nj;

                uint32_t rmask = 0u;
                if (!ev.boot_ok) rmask |= (1u << KM_REASON_BELOW_V_START);
                if (!ev.current_ok) rmask |= (1u << KM_REASON_PEAK_CURRENT_OR_DISC);
                if (!ev.volt_ok) rmask |= (1u << KM_REASON_TERMINAL_VOLTAGE_SAG);
                if (!ev.energy_ok) rmask |= (1u << KM_REASON_INSUFFICIENT_ENERGY_ABOVE_RESERVE);

                if (rmask == 0u) {
                    out->decision = KM_DECISION_ALLOW;
                    out->reserved_energy_nj = ev.reserved_energy_nj;
                    out->reason_mask = 0u;
                    ret_reason = KM_OK;
                } else {
                    out->decision = (k->time_us < latest_start_us) ? KM_DECISION_DEFER : KM_DECISION_SHED;
                    out->reason_mask = rmask;
                    ret_reason = ev.boot_ok ? (ev.current_ok ? (ev.volt_ok ? KM_REASON_INSUFFICIENT_ENERGY_ABOVE_RESERVE
                                                                            : KM_REASON_TERMINAL_VOLTAGE_SAG)
                                                               : KM_REASON_PEAK_CURRENT_OR_DISC)
                                            : KM_REASON_BELOW_V_START;
                }
            }
        }
    }

    out->authority_digest = km_compute_authority_digest(out, k->authority_key);
    return ret_reason;
}

km_reason_t km_revalidate_and_authorize(
    km_journal_t *k,
    const km_bounds_t *b,
    const km_cert_t *cert,
    const km_job_t *job
) {
    if (k == NULL || b == NULL || cert == NULL || job == NULL) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }
    km_reason_t j_err = km_validate_journal(k);
    if (j_err != KM_OK) {
        return j_err;
    }
    if (cert->contract_magic != KM_CONTRACT_MAGIC || cert->schema_major != KM_SCHEMA_MAJOR ||
        cert->schema_minor != KM_SCHEMA_MINOR) {
        return KM_REASON_UNKNOWN_SCHEMA_VERSION;
    }
    km_reason_t b_err = km_validate_bounds(b);
    if (b_err != KM_OK) {
        return b_err;
    }
    if (k->journal_phase == KM_PHASE_UNKNOWN_EXEC) {
        return KM_REASON_UNKNOWN_EXECUTION;
    }
    if (!km_validate_task_spec(&job->spec) || cert->decision != KM_DECISION_ALLOW) {
        return KM_REASON_FORGED_OR_TAMPERED_CERT;
    }
    uint64_t exp_digest = km_compute_authority_digest(cert, k->authority_key);
    if (cert->authority_digest != exp_digest) {
        return KM_REASON_FORGED_OR_TAMPERED_CERT;
    }
    if (km_is_cert_consumed(k, cert->certificate_id)) {
        return KM_REASON_DUPLICATE_OR_REPLAYED_CERT;
    }
    uint64_t ts_hash = km_hash_task_spec(job);
    uint64_t b_hash = km_hash_bounds(b);
    if (cert->task_numeric_id != job->spec.task_numeric_id ||
        cert->job_id != job->job_id ||
        cert->category != job->spec.category ||
        cert->release_us != job->release_us ||
        cert->deadline_us != job->deadline_us ||
        cert->task_spec_hash != ts_hash) {
        return KM_REASON_TASK_OR_BOUNDS_MISMATCH;
    }
    if (cert->bounds_hash != b_hash) {
        return KM_REASON_TASK_OR_BOUNDS_MISMATCH;
    }
    if (cert->state_version != k->state_version || cert->runtime_mode != k->mode) {
        return KM_REASON_STALE_STATE_VERSION;
    }
    if (cert->valid_until_us <= cert->issued_at_us ||
        k->time_us < cert->issued_at_us || k->time_us > cert->valid_until_us) {
        return KM_REASON_EXPIRED_TTL;
    }
    if (k->time_us < job->release_us) {
        return KM_REASON_JOB_NOT_YET_RELEASED;
    }
    uint64_t finish_us = 0u;
    if (!km_checked_add_u64(k->time_us, job->spec.duration_us, &finish_us) || finish_us > job->deadline_us) {
        return KM_REASON_DEADLINE_EXPIRED;
    }
    if (k->active_reservation_nj > 0u && k->reserved_cert_id != cert->certificate_id) {
        return KM_REASON_ACTIVE_RESERVATION_CONTENTION;
    }
    const km_checkpoint_t *ck = km_find_checkpoint(k, job->job_id);
    if (ck != NULL && (ck->completed || ck->failed_closed || ck->unknown_outcome ||
                       ck->attempt_count >= b->max_retries + 1u)) {
        return KM_REASON_RETRY_BUDGET_OR_COMPLETED;
    }
    /* Check checkpoint storage availability BEFORE consuming certificate or reserving energy */
    if (!km_has_checkpoint_capacity(k, job->job_id)) {
        return KM_REASON_CHECKPOINT_EXHAUSTED;
    }
    if (k->mode == KM_MODE_DEGRADED_RECOVERY && job->spec.priority < b->low_priority_threshold) {
        return KM_REASON_DEGRADED_LOW_PRIORITY_BLOCKED;
    }

    /* Independently recompute all guards against current state at execution boundary */
    km_demand_eval_t ev;
    km_reason_t ev_err = km_eval_conservative_demand(k->e_cap_nj, k->is_on, b, &job->spec, k->mode, &ev);
    if (ev_err != KM_OK) {
        return ev_err;
    }
    if (!(ev.boot_ok && ev.current_ok && ev.volt_ok && ev.energy_ok)) {
        return KM_REASON_INSUFFICIENT_ENERGY_ABOVE_RESERVE;
    }
    if (cert->reserved_energy_nj != ev.reserved_energy_nj) {
        return KM_REASON_FORGED_OR_TAMPERED_CERT;
    }

    /* Lock reservation cleanly & advance monotonic state_version */
    km_record_consumed_cert(k, cert->certificate_id);
    k->active_reservation_nj = ev.reserved_energy_nj;
    k->reserved_job_id = job->job_id;
    k->reserved_cert_id = cert->certificate_id;
    k->in_flight_job_id = job->job_id;
    k->journal_phase = KM_PHASE_RESERVED;
    k->state_version++;
    return KM_OK;
}

km_reason_t km_deduct_scheduler_overhead(
    km_journal_t *k,
    const km_bounds_t *b,
    const km_task_spec_t *spec
) {
    if (k == NULL || b == NULL || spec == NULL) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }
    if (b->scheduler_overhead_nj == 0u) {
        return KM_OK;
    }
    uint32_t v_min_uv = (spec->min_operating_voltage_uv > b->v_min_cutoff_uv)
                            ? spec->min_operating_voltage_uv
                            : b->v_min_cutoff_uv;
    uint64_t e_min_nj = 0u;
    if (!km_mul_div_ceil_u64((km_u128_t)b->capacitance_nom_uf * (km_u128_t)v_min_uv * (km_u128_t)v_min_uv, 2000000000ULL, &e_min_nj)) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }
    uint64_t req = 0u;
    if (!km_checked_add_u64(e_min_nj, b->scheduler_overhead_nj, &req)) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }
    if (k->e_cap_nj < req) {
        return KM_REASON_OVERHEAD_UNPAYABLE_FAIL_CLOSED;
    }
    k->e_cap_nj -= b->scheduler_overhead_nj;
    k->scheduler_overhead_nj += b->scheduler_overhead_nj;
    k->state_version++;
    return KM_OK;
}

km_reason_t km_execute_certified_job_with_hal(
    km_journal_t *k,
    const km_bounds_t *b,
    const km_cert_t *cert,
    const km_job_t *job,
    const km_hal_t *hal,
    bool *out_completed,
    bool *out_interrupted
) {
    if (out_completed == NULL || out_interrupted == NULL) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }
    *out_completed = false;
    *out_interrupted = false;
    if (k == NULL || b == NULL || cert == NULL || job == NULL || hal == NULL) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }
    km_reason_t j_err = km_validate_journal(k);
    if (j_err != KM_OK) {
        return j_err;
    }
    km_reason_t b_err = km_validate_bounds(b);
    if (b_err != KM_OK) {
        return b_err;
    }
    if (!km_validate_task_spec(&job->spec)) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }
    if (hal->nvm_write_journal_atomic == NULL) {
        return KM_REASON_NVM_WRITE_FAILED;
    }
    if (hal->monotonic_time_us == NULL || hal->dispatch_task == NULL ||
        hal->read_bus_voltage_uv == NULL || hal->read_load_current_ua == NULL) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }

    uint64_t now_us = k->time_us;
    km_reason_t t_err = hal->monotonic_time_us(hal->ctx, &now_us);
    if (t_err != KM_OK) {
        return t_err;
    }
    if (now_us < k->time_us) {
        return KM_REASON_HAL_CLOCK_REGRESSION;
    }
    k->time_us = now_us;

    uint32_t sensed_uv = 0u;
    km_reason_t v_err = hal->read_bus_voltage_uv(hal->ctx, &sensed_uv);
    if (v_err != KM_OK) {
        return v_err;
    }
    uint32_t v_req = (job->spec.min_operating_voltage_uv > b->v_min_cutoff_uv)
                         ? job->spec.min_operating_voltage_uv
                         : b->v_min_cutoff_uv;
    if (sensed_uv > b->v_max_uv) {
        return KM_REASON_HAL_ACCOUNTING_VIOLATION;
    }
    if (sensed_uv < v_req) {
        return KM_REASON_TERMINAL_VOLTAGE_SAG;
    }

    uint32_t sensed_ua = 0u;
    km_reason_t i_err = hal->read_load_current_ua(hal->ctx, &sensed_ua);
    if (i_err != KM_OK) {
        return i_err;
    }
    if (sensed_ua > b->max_current_lower_ua) {
        return KM_REASON_PEAK_CURRENT_OR_DISC;
    }

    km_reason_t auth_err = km_revalidate_and_authorize(k, b, cert, job);
    if (auth_err != KM_OK) {
        return auth_err;
    }
    km_checkpoint_t *ck = km_get_or_create_checkpoint(k, job);
    if (ck == NULL) {
        /* Defensive fallback rollback in case checkpoint state could not be created */
        k->active_reservation_nj = 0u;
        k->reserved_job_id = 0u;
        k->reserved_cert_id = 0u;
        k->in_flight_job_id = 0u;
        k->journal_phase = KM_PHASE_IDLE;
        k->state_version++;
        return KM_REASON_CHECKPOINT_EXHAUSTED;
    }
    uint64_t reserved_nj = k->active_reservation_nj;
    uint32_t prev_attempts = ck->attempt_count;
    ck->attempt_count++;
    ck->deadline_us = job->deadline_us;
    ck->last_update_us = k->time_us;

    /* Boundary 1: Must durably persist reservation BEFORE dispatching task */
    km_reason_t w_res = hal->nvm_write_journal_atomic(hal->ctx, k);
    if (w_res != KM_OK) {
        k->active_reservation_nj = 0u;
        k->reserved_job_id = 0u;
        k->reserved_cert_id = 0u;
        k->in_flight_job_id = 0u;
        k->journal_phase = KM_PHASE_IDLE;
        ck->attempt_count = prev_attempts;
        k->state_version++;
        return KM_REASON_NVM_WRITE_FAILED;
    }

    km_reason_t oh_err = km_deduct_scheduler_overhead(k, b, &job->spec);
    if (oh_err != KM_OK) {
        k->active_reservation_nj = 0u;
        k->reserved_job_id = 0u;
        k->reserved_cert_id = 0u;
        k->in_flight_job_id = 0u;
        k->journal_phase = KM_PHASE_IDLE;
        ck->interrupted_attempts++;
        ck->failed_closed = true;
        k->mode = KM_MODE_DEGRADED_RECOVERY;
        k->degraded_recoveries_left = 3u;
        k->state_version++;
        (void)hal->nvm_write_journal_atomic(hal->ctx, k);
        return oh_err;
    }

    uint64_t expected_end_us = 0u;
    if (!km_checked_add_u64(k->time_us, job->spec.duration_us, &expected_end_us)) {
        k->active_reservation_nj = 0u;
        k->reserved_job_id = 0u;
        k->reserved_cert_id = 0u;
        k->in_flight_job_id = 0u;
        k->journal_phase = KM_PHASE_UNKNOWN_EXEC;
        ck->unknown_outcome = true;
        ck->failed_closed = true;
        k->unknown_exec_count++;
        k->state_version++;
        (void)hal->nvm_write_journal_atomic(hal->ctx, k);
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }

    uint64_t t_before_dispatch_us = k->time_us;
    uint64_t spent_nj = 0u;
    bool was_int = false;
    km_reason_t d_err = hal->dispatch_task(hal->ctx, job, !k->is_on, &spent_nj, &was_int);

    uint64_t t_after_us = 0u;
    km_reason_t t2_err = hal->monotonic_time_us(hal->ctx, &t_after_us);
    if (t2_err != KM_OK || t_after_us < t_before_dispatch_us) {
        uint64_t phys_drop = (spent_nj <= k->e_cap_nj) ? spent_nj : k->e_cap_nj;
        k->e_cap_nj -= phys_drop;
        uint64_t new_w = 0u;
        if (km_checked_add_u64(k->wasted_interrupted_nj, phys_drop, &new_w)) {
            k->wasted_interrupted_nj = new_w;
        }
        k->active_reservation_nj = 0u;
        k->reserved_job_id = 0u;
        k->reserved_cert_id = 0u;
        k->in_flight_job_id = 0u;
        k->journal_phase = KM_PHASE_UNKNOWN_EXEC;
        k->is_on = false;
        k->mode = KM_MODE_DEGRADED_RECOVERY;
        k->degraded_recoveries_left = 3u;
        k->unknown_exec_count++;
        ck->unknown_outcome = true;
        ck->failed_closed = true;
        k->state_version++;
        (void)hal->nvm_write_journal_atomic(hal->ctx, k);
        return (t2_err != KM_OK) ? t2_err : KM_REASON_HAL_CLOCK_REGRESSION;
    }
    k->time_us = t_after_us;

    uint64_t avail_dispatch_nj =
        (reserved_nj >= b->scheduler_overhead_nj) ? (reserved_nj - b->scheduler_overhead_nj) : 0u;
    bool bad_zero_or_underspend =
        (d_err == KM_OK && !was_int && job->spec.energy_nj > 0u && spent_nj < job->spec.energy_nj);
    bool bad_timing = (d_err == KM_OK && !was_int && t_after_us < expected_end_us);
    bool bad_deficit_or_overspend = (spent_nj > k->e_cap_nj) || (spent_nj > avail_dispatch_nj);

    if (bad_zero_or_underspend || bad_timing || bad_deficit_or_overspend) {
        uint64_t phys_drop = (spent_nj <= k->e_cap_nj) ? spent_nj : k->e_cap_nj;
        k->e_cap_nj -= phys_drop;
        uint64_t new_w = 0u;
        if (km_checked_add_u64(k->wasted_interrupted_nj, phys_drop, &new_w)) {
            k->wasted_interrupted_nj = new_w;
        }
        k->active_reservation_nj = 0u;
        k->reserved_job_id = 0u;
        k->reserved_cert_id = 0u;
        k->in_flight_job_id = 0u;
        k->journal_phase = KM_PHASE_UNKNOWN_EXEC;
        k->is_on = false;
        k->mode = KM_MODE_DEGRADED_RECOVERY;
        k->degraded_recoveries_left = 3u;
        k->unknown_exec_count++;
        ck->unknown_outcome = true;
        ck->failed_closed = true;
        ck->last_update_us = k->time_us;
        k->state_version++;
        (void)hal->nvm_write_journal_atomic(hal->ctx, k);
        return KM_REASON_HAL_ACCOUNTING_VIOLATION;
    }

    k->e_cap_nj -= spent_nj;
    k->active_reservation_nj = 0u;
    k->reserved_job_id = 0u;
    k->reserved_cert_id = 0u;
    k->journal_phase = KM_PHASE_EXECUTED_PAID;
    k->state_version++;

    /* Boundary 2: Persist EXECUTED_PAID before committing completion */
    km_reason_t w_paid = hal->nvm_write_journal_atomic(hal->ctx, k);
    if (w_paid != KM_OK) {
        uint64_t new_w = 0u;
        if (km_checked_add_u64(k->wasted_interrupted_nj, spent_nj, &new_w)) {
            k->wasted_interrupted_nj = new_w;
        }
        k->in_flight_job_id = 0u;
        k->journal_phase = KM_PHASE_UNKNOWN_EXEC;
        k->mode = KM_MODE_DEGRADED_RECOVERY;
        k->degraded_recoveries_left = 3u;
        k->unknown_exec_count++;
        ck->unknown_outcome = true;
        ck->failed_closed = true;
        ck->last_update_us = k->time_us;
        return KM_REASON_NVM_WRITE_FAILED;
    }

    /* Separate unknown HAL dispatch failure from genuine mid-burst brownout interrupt */
    if (d_err != KM_OK) {
        uint64_t new_w = 0u;
        if (km_checked_add_u64(k->wasted_interrupted_nj, spent_nj, &new_w)) {
            k->wasted_interrupted_nj = new_w;
        }
        k->is_on = false;
        k->mode = KM_MODE_DEGRADED_RECOVERY;
        k->degraded_recoveries_left = 3u;
        k->unknown_exec_count++;
        ck->unknown_outcome = true;
        ck->failed_closed = true;
        ck->last_update_us = k->time_us;
        k->in_flight_job_id = 0u;
        k->journal_phase = KM_PHASE_UNKNOWN_EXEC;
        *out_interrupted = false;
        *out_completed = false;
        if (hal->nvm_write_journal_atomic(hal->ctx, k) != KM_OK) {
            return KM_REASON_NVM_WRITE_FAILED;
        }
        return KM_REASON_UNKNOWN_EXECUTION;
    }

    if (was_int) {
        uint64_t new_w = 0u;
        if (km_checked_add_u64(k->wasted_interrupted_nj, spent_nj, &new_w)) {
            k->wasted_interrupted_nj = new_w;
        }
        k->brownout_count++;
        k->is_on = false;
        k->mode = KM_MODE_DEGRADED_RECOVERY;
        k->degraded_recoveries_left = 3u;
        ck->interrupted_attempts++;
        ck->last_update_us = k->time_us;
        if (ck->attempt_count >= b->max_retries + 1u) {
            ck->failed_closed = true;
        }
        k->in_flight_job_id = 0u;
        k->journal_phase = KM_PHASE_IDLE;
        *out_interrupted = true;
        *out_completed = false;
        if (hal->nvm_write_journal_atomic(hal->ctx, k) != KM_OK) {
            return KM_REASON_NVM_WRITE_FAILED;
        }
        return KM_OK;
    }

    if (k->time_us > job->deadline_us) {
        uint64_t new_w = 0u;
        if (km_checked_add_u64(k->wasted_interrupted_nj, spent_nj, &new_w)) {
            k->wasted_interrupted_nj = new_w;
        }
        ck->last_update_us = k->time_us;
        k->in_flight_job_id = 0u;
        k->journal_phase = KM_PHASE_IDLE;
        if (hal->nvm_write_journal_atomic(hal->ctx, k) != KM_OK) {
            return KM_REASON_NVM_WRITE_FAILED;
        }
        return KM_REASON_DEADLINE_EXPIRED;
    }

    uint64_t new_useful = 0u;
    if (!km_checked_add_u64(k->useful_by_category_nj[job->spec.category], job->spec.energy_nj, &new_useful)) {
        k->in_flight_job_id = 0u;
        k->journal_phase = KM_PHASE_UNKNOWN_EXEC;
        ck->unknown_outcome = true;
        ck->failed_closed = true;
        k->unknown_exec_count++;
        (void)hal->nvm_write_journal_atomic(hal->ctx, k);
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }

    /* Boundary 3: Persist COMMITTED_COMPLETE BEFORE signaling affirmative completion */
    uint64_t prev_useful = k->useful_by_category_nj[job->spec.category];
    bool prev_is_on = k->is_on;
    km_mode_t prev_mode = k->mode;
    uint8_t prev_rec = k->degraded_recoveries_left;

    k->is_on = true;
    k->journal_phase = KM_PHASE_COMMITTED_COMPLETE;
    k->in_flight_job_id = 0u;
    ck->completed = true;
    ck->last_update_us = k->time_us;
    k->useful_by_category_nj[job->spec.category] = new_useful;
    if (k->mode == KM_MODE_DEGRADED_RECOVERY && k->degraded_recoveries_left > 0u) {
        k->degraded_recoveries_left--;
        if (k->degraded_recoveries_left == 0u) {
            k->mode = KM_MODE_NOMINAL;
        }
    }

    km_reason_t w_commit = hal->nvm_write_journal_atomic(hal->ctx, k);
    if (w_commit != KM_OK) {
        /* Commit failed -> cannot claim completed; mark unknown execution & fail closed */
        ck->completed = false;
        ck->unknown_outcome = true;
        ck->failed_closed = true;
        k->useful_by_category_nj[job->spec.category] = prev_useful;
        k->is_on = prev_is_on;
        k->mode = prev_mode;
        k->degraded_recoveries_left = prev_rec;
        k->journal_phase = KM_PHASE_UNKNOWN_EXEC;
        k->unknown_exec_count++;
        *out_completed = false;
        return KM_REASON_NVM_WRITE_FAILED;
    }

    *out_completed = true;
    return KM_OK;
}

km_reason_t km_recover_journal_with_hal(
    const km_hal_t *hal,
    const km_bounds_t *bounds,
    uint64_t inject_crash_loss_nj,
    uint64_t recovery_delay_us,
    km_journal_t *out_kernel,
    km_journal_phase_t *out_crashed_phase
) {
    if (hal == NULL || bounds == NULL || out_kernel == NULL ||
        hal->nvm_read_journal == NULL || hal->nvm_write_journal_atomic == NULL) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }
    km_reason_t b_err = km_validate_bounds(bounds);
    if (b_err != KM_OK) {
        return b_err;
    }
    km_reason_t r_err = hal->nvm_read_journal(hal->ctx, out_kernel);
    if (r_err != KM_OK) {
        return r_err;
    }
    km_reason_t j_err = km_validate_journal(out_kernel);
    if (j_err != KM_OK) {
        return j_err;
    }
    km_journal_phase_t ph = out_kernel->journal_phase;
    if (out_crashed_phase != NULL) {
        *out_crashed_phase = ph;
    }
    out_kernel->is_on = false;
    /* RESERVED may be the last durable record even after external dispatch. Never
       retry such a job without a stronger, separately established outcome witness.
       Forfeit the full reservation (including any unpersisted scheduler overhead)
       as a conservative upper bound on the uncertain expenditure. */
    if (ph == KM_PHASE_RESERVED) {
        if (out_kernel->reserved_job_id != out_kernel->in_flight_job_id ||
            out_kernel->active_reservation_nj == 0u) {
            return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
        }
        /* A reservation created through the admission-only API may not yet
           have a checkpoint. Conservatively keep a non-evictable tombstone
           rather than allowing the same job ID to be admitted after restart. */
        if (km_find_checkpoint(out_kernel, out_kernel->in_flight_job_id) == NULL) {
            if (out_kernel->checkpoint_count >= KM_MAX_CHECKPOINTS) {
                return KM_REASON_CHECKPOINT_EXHAUSTED;
            }
            km_checkpoint_t *tomb = &out_kernel->checkpoints[out_kernel->checkpoint_count++];
            memset(tomb, 0, sizeof(*tomb));
            tomb->job_id = out_kernel->in_flight_job_id;
            tomb->deadline_us = UINT64_MAX;
            tomb->last_update_us = out_kernel->time_us;
            tomb->unknown_outcome = true;
            tomb->failed_closed = true;
        }
        uint64_t forfeited = out_kernel->active_reservation_nj;
        if (forfeited > out_kernel->e_cap_nj) {
            return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
        }
        uint64_t accounted = 0u;
        if (!km_checked_add_u64(out_kernel->wasted_interrupted_nj, forfeited, &accounted)) {
            return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
        }
        out_kernel->e_cap_nj -= forfeited;
        out_kernel->wasted_interrupted_nj = accounted;
    }
    out_kernel->active_reservation_nj = 0u;
    out_kernel->reserved_job_id = 0u;
    out_kernel->reserved_cert_id = 0u;

    uint64_t loss = (out_kernel->e_cap_nj > inject_crash_loss_nj) ? inject_crash_loss_nj : out_kernel->e_cap_nj;
    out_kernel->e_cap_nj -= loss;
    uint64_t new_w = 0u;
    if (!km_checked_add_u64(out_kernel->wasted_interrupted_nj, loss, &new_w)) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }
    out_kernel->wasted_interrupted_nj = new_w;

    if (ph == KM_PHASE_PRE_RESERVE || ph == KM_PHASE_RESERVED ||
        ph == KM_PHASE_EXECUTED_PAID || ph == KM_PHASE_UNKNOWN_EXEC) {
        if (ph == KM_PHASE_RESERVED || ph == KM_PHASE_EXECUTED_PAID || ph == KM_PHASE_UNKNOWN_EXEC) {
            out_kernel->unknown_exec_count++;
        } else {
            out_kernel->brownout_count++;
        }
        out_kernel->mode = KM_MODE_DEGRADED_RECOVERY;
        out_kernel->degraded_recoveries_left = 3u;
        for (uint32_t i = 0; i < out_kernel->checkpoint_count && i < KM_MAX_CHECKPOINTS; i++) {
            if (out_kernel->checkpoints[i].job_id == out_kernel->in_flight_job_id &&
                !out_kernel->checkpoints[i].completed) {
                if (ph == KM_PHASE_RESERVED || ph == KM_PHASE_EXECUTED_PAID || ph == KM_PHASE_UNKNOWN_EXEC) {
                    /* Dispatch may already have actuated; block silent replay */
                    out_kernel->checkpoints[i].unknown_outcome = true;
                    out_kernel->checkpoints[i].failed_closed = true;
                } else {
                    out_kernel->checkpoints[i].interrupted_attempts++;
                    if (out_kernel->checkpoints[i].attempt_count >= bounds->max_retries + 1u) {
                        out_kernel->checkpoints[i].failed_closed = true;
                    }
                }
                out_kernel->checkpoints[i].last_update_us = out_kernel->time_us;
            }
        }
    }
    out_kernel->in_flight_job_id = 0u;
    out_kernel->journal_phase = KM_PHASE_IDLE;
    uint64_t next_t = 0u;
    if (!km_checked_add_u64(out_kernel->time_us, recovery_delay_us, &next_t)) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }
    out_kernel->time_us = next_t;
    out_kernel->state_version++;
    km_reason_t w_rec = hal->nvm_write_journal_atomic(hal->ctx, out_kernel);
    if (w_rec != KM_OK) {
        return KM_REASON_NVM_WRITE_FAILED;
    }
    return KM_OK;
}

size_t km_sizeof_kernel_state(void) { return sizeof(km_journal_t); }
size_t km_sizeof_cert(void) { return sizeof(km_cert_t); }
