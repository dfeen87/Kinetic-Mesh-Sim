/*
 * Kinetic-Mesh-Sim V5 — Host-Only HAL Mock (Simulation/Test Harness)
 * License: PolyForm Noncommercial License 1.0.0 — Copyright (c) 2026 Don Michael Feeney, Jr.
 *
 * Explicitly scoped to host OS files and deterministic time/sensor mocks.
 * Does NOT interface with real physical MCU ADCs, RTCs, or FRAM chips.
 */
#include "km_hal.h"

#include <stdio.h>
#include <string.h>

static km_reason_t host_read_v_uv(void *vctx, uint32_t *out_v_uv) {
    const km_host_mock_ctx_t *ctx = (const km_host_mock_ctx_t *)vctx;
    *out_v_uv = ctx->v_bus_uv;
    return KM_OK;
}

static km_reason_t host_read_i_ua(void *vctx, uint32_t *out_i_ua) {
    const km_host_mock_ctx_t *ctx = (const km_host_mock_ctx_t *)vctx;
    *out_i_ua = ctx->i_sense_ua;
    return KM_OK;
}

static km_reason_t host_time_us(void *vctx, uint64_t *out_now_us) {
    const km_host_mock_ctx_t *ctx = (const km_host_mock_ctx_t *)vctx;
    *out_now_us = ctx->now_us;
    return KM_OK;
}

static km_reason_t host_nvm_read(void *vctx, km_journal_t *out_j) {
    const km_host_mock_ctx_t *ctx = (const km_host_mock_ctx_t *)vctx;
    if (ctx->journal_file_path[0] == '\0') {
        return KM_REASON_MISSING_OR_INCOMPLETE_BOUNDS;
    }
    FILE *fp = fopen(ctx->journal_file_path, "rb");
    if (fp == NULL) {
        return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    }
    size_t n = fread(out_j, 1, sizeof(*out_j), fp);
    fclose(fp);
    return (n == sizeof(*out_j)) ? KM_OK : KM_REASON_INVALID_INPUT_OR_OVERFLOW;
}

static km_reason_t host_nvm_write(void *vctx, const km_journal_t *j) {
    km_host_mock_ctx_t *ctx = (km_host_mock_ctx_t *)vctx;
    ctx->nvm_write_count++;
    if (ctx->fail_nvm_write_on_call > 0u && ctx->nvm_write_count == ctx->fail_nvm_write_on_call) {
        return KM_REASON_NVM_WRITE_FAILED;
    }
    if (ctx->journal_file_path[0] == '\0') {
        return KM_REASON_NVM_WRITE_FAILED;
    }
    char tmp_path[560];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", ctx->journal_file_path);
    FILE *fp = fopen(tmp_path, "wb");
    if (fp == NULL) {
        return KM_REASON_NVM_WRITE_FAILED;
    }
    size_t n = fwrite(j, 1, sizeof(*j), fp);
    fflush(fp);
    fclose(fp);
    if (n != sizeof(*j)) {
        return KM_REASON_NVM_WRITE_FAILED;
    }
    if (rename(tmp_path, ctx->journal_file_path) != 0) {
        return KM_REASON_NVM_WRITE_FAILED;
    }
    return KM_OK;
}

static km_reason_t host_dispatch_task(
    void *vctx,
    const km_job_t *job,
    bool startup_required,
    uint64_t *out_spent_nj,
    bool *out_interrupted
) {
    km_host_mock_ctx_t *ctx = (km_host_mock_ctx_t *)vctx;
    uint32_t eff_ppm = (ctx->reg_eff_ppm > 0u) ? ctx->reg_eff_ppm : 860000u;
    if (eff_ppm > 1000000u) return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    __uint128_t term_nj = ((__uint128_t)job->spec.energy_nj * 1000000ULL + eff_ppm - 1u) / eff_ppm;
    __uint128_t total = term_nj + job->spec.execution_overhead_nj +
                        (startup_required ? job->spec.startup_cost_nj : 0u);
    if (total > UINT64_MAX) return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
    uint64_t tot_nj = (uint64_t)total;
    if (ctx->inject_clock_delta_us < 0) {
        uint64_t back = (uint64_t)(-(ctx->inject_clock_delta_us + 1)) + 1u;
        ctx->now_us = (ctx->now_us > back) ? (ctx->now_us - back) : 0u;
    } else if (ctx->inject_clock_delta_us > 0) {
        if (ctx->now_us > UINT64_MAX - (uint64_t)ctx->inject_clock_delta_us) return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
        ctx->now_us += (uint64_t)ctx->inject_clock_delta_us;
    } else {
        if (ctx->now_us > UINT64_MAX - job->spec.duration_us) return KM_REASON_INVALID_INPUT_OR_OVERFLOW;
        ctx->now_us += job->spec.duration_us;
    }
    if (ctx->inject_dispatch_hal_error) {
        *out_spent_nj = tot_nj / 2u;
        *out_interrupted = false;
        return KM_REASON_UNKNOWN_EXECUTION;
    }
    if (ctx->inject_zero_spend_dispatch) {
        *out_spent_nj = 0u;
        *out_interrupted = false;
        return KM_OK;
    }
    if (ctx->inject_override_spent_nj > 0u) {
        *out_spent_nj = ctx->inject_override_spent_nj;
        *out_interrupted = ctx->inject_midburst_brownout;
        return KM_OK;
    }
    if (ctx->inject_midburst_brownout) {
        uint32_t pct = (ctx->brownout_waste_pct > 0u && ctx->brownout_waste_pct <= 100u) ? ctx->brownout_waste_pct : 50u;
        *out_spent_nj = (uint64_t)(((__uint128_t)tot_nj * pct) / 100u);
        *out_interrupted = true;
    } else {
        *out_spent_nj = tot_nj;
        *out_interrupted = false;
    }
    return KM_OK;
}

void km_hal_init_host_mock(km_hal_t *hal, km_host_mock_ctx_t *ctx, const char *journal_path) {
    memset(hal, 0, sizeof(*hal));
    hal->ctx = ctx;
    hal->is_host_mock = true;
    hal->read_bus_voltage_uv = host_read_v_uv;
    hal->read_load_current_ua = host_read_i_ua;
    hal->monotonic_time_us = host_time_us;
    hal->nvm_read_journal = host_nvm_read;
    hal->nvm_write_journal_atomic = host_nvm_write;
    hal->dispatch_task = host_dispatch_task;
    if (journal_path != NULL) {
        snprintf(ctx->journal_file_path, sizeof(ctx->journal_file_path), "%s", journal_path);
    } else {
        ctx->journal_file_path[0] = '\0';
    }
}
