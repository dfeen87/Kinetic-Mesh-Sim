/*
 * Kinetic-Mesh-Sim V5 — Hardware Abstraction Interface (HAL)
 * License: PolyForm Noncommercial License 1.0.0 — Copyright (c) 2026 Don Michael Feeney, Jr.
 *
 * Host mock implementation lives in src/km_hal_host.c (KM_HAL_HOST_MOCK_ONLY = 1).
 * Physical microcontroller drivers (ADC, RTC, FRAM/EEPROM, PMIC GPIO) remain UNIMPLEMENTED
 * pending real bench hardware integration.
 */
#ifndef KM_HAL_H
#define KM_HAL_H

#include "km_contract.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    void *ctx;
    bool is_host_mock;
    km_reason_t (*read_bus_voltage_uv)(void *ctx, uint32_t *out_v_uv);
    km_reason_t (*read_load_current_ua)(void *ctx, uint32_t *out_i_ua);
    km_reason_t (*monotonic_time_us)(void *ctx, uint64_t *out_now_us);
    km_reason_t (*nvm_read_journal)(void *ctx, km_journal_t *out_journal);
    km_reason_t (*nvm_write_journal_atomic)(void *ctx, const km_journal_t *journal);
    km_reason_t (*dispatch_task)(
        void *ctx,
        const km_job_t *job,
        bool startup_required, /* charge startup only when transitioning from off */
        uint64_t *out_spent_nj,
        bool *out_interrupted
    );
} km_hal_t;

typedef struct {
    uint64_t now_us;
    uint32_t v_bus_uv;
    uint32_t i_sense_ua;
    uint64_t c_nom_uf;
    uint64_t e_cap_nj;
    uint32_t esr_mohm;
    uint32_t reg_eff_ppm;
    uint32_t leakage_uw;
    uint32_t v_min_cutoff_uv;
    bool inject_midburst_brownout;
    uint32_t brownout_waste_pct;
    uint32_t nvm_write_count;
    uint32_t fail_nvm_write_on_call;
    bool inject_dispatch_hal_error;
    bool inject_zero_spend_dispatch;
    uint64_t inject_override_spent_nj;
    int64_t inject_clock_delta_us;
    char journal_file_path[512];
} km_host_mock_ctx_t;

void km_hal_init_host_mock(km_hal_t *hal, km_host_mock_ctx_t *ctx, const char *journal_path);

km_reason_t km_execute_certified_job_with_hal(
    km_journal_t *kernel,
    const km_bounds_t *bounds,
    const km_cert_t *cert,
    const km_job_t *job,
    const km_hal_t *hal,
    bool *out_completed,
    bool *out_interrupted
);

km_reason_t km_recover_journal_with_hal(
    const km_hal_t *hal,
    const km_bounds_t *bounds,
    uint64_t inject_crash_loss_nj,
    uint64_t recovery_delay_us,
    km_journal_t *out_kernel,
    km_journal_phase_t *out_crashed_phase
);

#ifdef __cplusplus
}
#endif

#endif /* KM_HAL_H */
