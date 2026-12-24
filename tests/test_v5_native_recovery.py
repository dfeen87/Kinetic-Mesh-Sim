"""Native HAL regression witnesses; no physical hardware qualification."""
from __future__ import annotations
import ctypes
from pathlib import Path
from tempfile import TemporaryDirectory

from kinetic_mesh.certified_runtime import CertificationBounds, DEFAULT_V4_WORKLOAD
from kinetic_mesh.embedded_bridge import (
    KmCert, KmHal, KmHostMockCtx, KmJournal, load_c17_library,
    new_c_journal, to_c_bounds, to_c_job,
)
from kinetic_mesh.models import ElectricalBufferConfig
from kinetic_mesh.scheduler import _JobArrival


def _setup(path: Path, *, fail_write: int = 0, is_on: bool = True):
    lib = load_c17_library()
    buf = ElectricalBufferConfig(.02, 5., 1.8, 1.5, 40., .86, .012)
    cb = to_c_bounds(buf, CertificationBounds.from_buffer(buf))
    spec = DEFAULT_V4_WORKLOAD[1]
    job = to_c_job(_JobArrival(job_id=30, spec=spec, arrival_s=0.,
                               abs_deadline_s=.3), {spec.task_id: 1})
    ctx = KmHostMockCtx(now_us=0, v_bus_uv=3_400_000, i_sense_ua=5_000,
                        reg_eff_ppm=860_000, fail_nvm_write_on_call=fail_write)
    hal = KmHal()
    lib.km_hal_init_host_mock(ctypes.byref(hal), ctypes.byref(ctx), str(path).encode())
    k = new_c_journal(100_000_000, is_on)
    c = KmCert()
    assert lib.km_certify_admission(ctypes.byref(k), ctypes.byref(cb),
                                    ctypes.byref(job), ctypes.byref(c)) == 0
    assert c.decision == 1
    return lib, cb, job, ctx, hal, k, c


def _execute(lib, cb, job, hal, k, c):
    complete, interrupted = ctypes.c_bool(), ctypes.c_bool()
    rc = lib.km_execute_certified_job_with_hal(
        ctypes.byref(k), ctypes.byref(cb), ctypes.byref(c), ctypes.byref(job),
        ctypes.byref(hal), ctypes.byref(complete), ctypes.byref(interrupted))
    return rc, complete.value, interrupted.value


def test_host_startup_cost_is_conditional():
    with TemporaryDirectory() as td:
        results = []
        for is_on in (True, False):
            lib, cb, j, ctx, hal, k, c = _setup(Path(td) / str(is_on), is_on=is_on)
            assert _execute(lib, cb, j, hal, k, c) == (0, True, False)
            assert k.useful_by_category_nj[j.spec.category] == j.spec.energy_nj
            results.append(100_000_000 - k.e_cap_nj)
        assert results[1] - results[0] == j.spec.startup_cost_nj


def test_failed_paid_write_cannot_restore_energy_or_redispatch():
    with TemporaryDirectory() as td:
        path = Path(td) / "journal.bin"
        lib, cb, j, ctx, hal, k, c = _setup(path, fail_write=2)
        assert _execute(lib, cb, j, hal, k, c) == (19, False, False)
        # The mock did dispatch: its clock moved by one complete task duration.
        assert ctx.now_us == j.spec.duration_us
        assert k.journal_phase == 5
        durable = KmJournal.from_buffer_copy(path.read_bytes())
        assert durable.journal_phase == 2
        assert durable.active_reservation_nj == c.reserved_energy_nj
        recovered, phase = KmJournal(), ctypes.c_int()
        assert lib.km_recover_journal_with_hal(
            ctypes.byref(hal), ctypes.byref(cb), 0, 10_000,
            ctypes.byref(recovered), ctypes.byref(phase)) == 0
        assert phase.value == 2
        assert recovered.e_cap_nj == durable.e_cap_nj - c.reserved_energy_nj
        assert recovered.e_cap_nj <= k.e_cap_nj
        assert recovered.wasted_interrupted_nj == c.reserved_energy_nj
        assert recovered.checkpoints[0].unknown_outcome
        assert recovered.checkpoints[0].failed_closed
        new_cert = KmCert()
        assert lib.km_certify_admission(ctypes.byref(recovered), ctypes.byref(cb),
                                       ctypes.byref(j), ctypes.byref(new_cert)) == 6
        assert new_cert.decision != 1
        assert recovered.useful_by_category_nj[j.spec.category] == 0


def test_reservation_persistence_failure_prevents_dispatch():
    with TemporaryDirectory() as td:
        lib, cb, j, ctx, hal, k, c = _setup(Path(td) / "journal.bin", fail_write=1)
        assert _execute(lib, cb, j, hal, k, c) == (19, False, False)
        assert ctx.now_us == 0
        assert k.active_reservation_nj == 0
        assert k.useful_by_category_nj[j.spec.category] == 0


def test_failed_completion_commit_remains_unknown_after_restart():
    with TemporaryDirectory() as td:
        lib, cb, j, ctx, hal, k, c = _setup(Path(td) / "journal.bin", fail_write=3)
        assert _execute(lib, cb, j, hal, k, c) == (19, False, False)
        assert ctx.now_us == j.spec.duration_us
        recovered, phase = KmJournal(), ctypes.c_int()
        assert lib.km_recover_journal_with_hal(
            ctypes.byref(hal), ctypes.byref(cb), 0, 10_000,
            ctypes.byref(recovered), ctypes.byref(phase)) == 0
        assert phase.value == 3
        assert recovered.e_cap_nj == k.e_cap_nj
        assert recovered.checkpoints[0].failed_closed
        assert recovered.checkpoints[0].unknown_outcome
        assert recovered.useful_by_category_nj[j.spec.category] == 0


if __name__ == "__main__":
    test_host_startup_cost_is_conditional()
    test_failed_paid_write_cannot_restore_energy_or_redispatch()
    test_reservation_persistence_failure_prevents_dispatch()
    test_failed_completion_commit_remains_unknown_after_restart()
    print("4 native HAL regression witnesses passed")
