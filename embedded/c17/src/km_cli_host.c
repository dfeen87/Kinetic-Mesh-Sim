/*
 * Kinetic-Mesh-Sim V5 — Standalone C17 Host Benchmark & Self-Test Binary
 * License: PolyForm Noncommercial License 1.0.0 — Copyright (c) 2026 Don Michael Feeney, Jr.
 *
 * Prints measured host latency (ns/admission), binary footprint info, and struct RAM sizes.
 * Real MCU timing/power benchmark is explicitly reported as UNAVAILABLE.
 */
#include "km_contract.h"
#include "km_hal.h"

#include <stdio.h>
#include <string.h>
#include <time.h>

static double elapsed_ns(struct timespec a, struct timespec b) {
    return (double)(b.tv_sec - a.tv_sec) * 1e9 + (double)(b.tv_nsec - a.tv_nsec);
}

int main(void) {
    km_bounds_t bounds = {
        .contract_magic = KM_CONTRACT_MAGIC,
        .schema_major = KM_SCHEMA_MAJOR,
        .schema_minor = KM_SCHEMA_MINOR,
        .present_mask = KM_BOUND_ALL_REQ,
        .capacitance_nom_uf = 8000u,
        .capacitance_low_uf = 7200u,
        .capacitance_high_uf = 8800u,
        .v_max_uv = 5000000u,
        .v_min_cutoff_uv = 1800000u,
        .esr_upper_mohm = 2500u,
        .reg_eff_lower_ppm = 830000u,
        .leakage_upper_uw = 15u,
        .max_current_lower_ua = 38000u,
        .reserve_floor_nj = 1200000ULL,
        .critical_reserve_nj = 200000ULL,
        .low_priority_threshold = 7u,
        .scheduler_overhead_nj = 1000ULL,
        .certificate_ttl_us = 2000ULL,
        .max_retries = 2u
    };

    km_journal_t kernel;
    memset(&kernel, 0, sizeof(kernel));
    kernel.contract_magic = KM_CONTRACT_MAGIC;
    kernel.schema_major = KM_SCHEMA_MAJOR;
    kernel.schema_minor = KM_SCHEMA_MINOR;
    kernel.e_cap_nj = 45000000ULL;
    kernel.is_on = true;
    kernel.authority_key = 0x9E3779B97F4A7C15ULL;

    km_job_t job = {
        .job_id = 1u,
        .release_us = 0ULL,
        .deadline_us = 200000ULL,
        .spec = {
            .task_numeric_id = 2u,
            .category = KM_CAT_WIRELESS,
            .priority = 8u,
            .energy_nj = 60000ULL,
            .peak_power_uw = 15000u,
            .duration_us = 4000ULL,
            .startup_cost_nj = 500000ULL,
            .execution_overhead_nj = 2000ULL,
            .min_operating_voltage_uv = 2000000u,
            .startup_voltage_uv = 2300000u
        }
    };

    const int N_ITERS = 50000;
    volatile uint32_t dec_acc = 0u;
    struct timespec t0, t1;
    timespec_get(&t0, TIME_UTC);
    for (int i = 0; i < N_ITERS; i++) {
        km_cert_t cert;
        km_certify_admission(&kernel, &bounds, &job, &cert);
        dec_acc += (uint32_t)cert.decision;
    }
    timespec_get(&t1, TIME_UTC);
    double ns_per_adm = elapsed_ns(t0, t1) / (double)N_ITERS;

    printf("{\"c17_benchmark\":{\"host_ns_per_admission\":%.2f,\"iters\":%d,\"dec_acc\":%u,"
           "\"sizeof_kernel_bytes\":%zu,\"sizeof_cert_bytes\":%zu,\"sizeof_bounds_bytes\":%zu,"
           "\"mcu_benchmark\":\"UNAVAILABLE_HOST_MOCK_ONLY\"}}\n",
           ns_per_adm, N_ITERS, (unsigned)dec_acc,
           km_sizeof_kernel_state(), km_sizeof_cert(), sizeof(km_bounds_t));
    return 0;
}
