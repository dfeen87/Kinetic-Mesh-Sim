"""Host-only timing diagnostic: matched whole-campaign comparisons.

Compare reference and prepared paths with identical seed/arguments. Each
pair checks full output equality including every case row. Timing telemetry
is variable, not part of the deterministic Phase 6D ledger.
"""
import argparse
import cProfile
import gc
import hashlib
import json
import platform
import pstats
import statistics
import sys
import time
from pathlib import Path

from kinetic_mesh.plugins.aerospace_fault_lab import run_campaign


def canonical(data) -> bytes:
    return json.dumps(data,sort_keys=True,ensure_ascii=True,separators=(",",":"),
                      allow_nan=False).encode("utf-8")


def profile_subset(use_prepared):
    profiler=cProfile.Profile()
    profiler.enable()
    report=run_campaign(profiles=["steady_wearable"],fault_masks=list(range(8)),
                        use_prepared=use_prepared)
    profiler.disable()
    stats=pstats.Stats(profiler)
    rows=[]
    for (path,line,name),(primitive,total,self_s,cum_s,_) in stats.stats.items():
        if (name=="canonical_json" and path.endswith("aerospace_scenarios.py")) or (
            name=="_validated_scenario" and path.endswith("aerospace_governance.py")
        ) or (name=="certify_admission" and path.endswith("certified_runtime.py")):
            rows.append({"function":Path(path).name+":"+name,"calls":total,
                         "primitive_calls":primitive,"cumulative_s":cum_s,
                         "self_s":self_s})
    return {"rows":report["totals"]["evaluated"],"rows_sha256":report["rows_sha256"],
            "profile_total_calls":stats.total_calls,
            "profile_functions":sorted(rows,key=lambda r:r["function"])}


def benchmark(repetitions=3):
    if type(repetitions) is not int or not 1<=repetitions<=5:
        raise ValueError("repetitions must be 1..5")
    root=Path(__file__).resolve().parents[2]
    archived=json.loads((root/"research/phase6d/fault_lab_summary.json").read_text())
    reference_profile=profile_subset(False)
    prepared_profile=profile_subset(True)
    if reference_profile["rows_sha256"]!=prepared_profile["rows_sha256"]:
        raise AssertionError("Profile subset mismatch")

    # Warm both paths before measuring. Profiled subset above serves as warmup.
    timings=[]
    expected_digest=None
    for index in range(repetitions):
        order=(False,True) if index%2==0 else (True,False)
        results={}
        duration={}
        for prepared in order:
            gc.collect()
            start=time.perf_counter_ns()
            report=run_campaign(seed=42,use_prepared=prepared)
            duration[str(prepared)]=time.perf_counter_ns()-start
            results[prepared]=report
        ref,opt=results[False],results[True]
        if canonical(ref)!=canonical(opt):
            raise AssertionError("Whole campaign mismatch")
        summary={k:v for k,v in opt.items() if k!="rows"}
        if canonical(summary)!=canonical(archived):
            raise AssertionError("Archived Phase 6D summary mismatch")
        expected_digest=hashlib.sha256(canonical(opt)).hexdigest()
        timings.append({"pair":index+1,"order":["prepared" if x else "reference" for x in order],
                        "rows":opt["totals"]["evaluated"],
                        "reference_ns":duration["False"],"prepared_ns":duration["True"],
                        "entire_report_byte_identical":True,
                        "archived_phase6d_summary_identical":True,
                        "rows_sha256":opt["rows_sha256"]})
    ref_med=statistics.median(t["reference_ns"] for t in timings)
    opt_med=statistics.median(t["prepared_ns"] for t in timings)
    return {
        "schema":"kinetic-mesh.phase6e.host-performance-observation.1",
        "scope":"LOCAL_HOST_ONLY_SYNTHETIC_RESEARCH_NO_MCU_GPU_OR_HARDWARE_CLAIM",
        "python":sys.version.split()[0],"platform":platform.platform(),
        "timing_clock":"perf_counter_ns; gc.collect before each whole-campaign run",
        "profile_subset":{"reference":reference_profile,"prepared":prepared_profile},
        "paired_runs":timings,
        "median_reference_ns":ref_med,"median_prepared_ns":opt_med,
        "median_ratio_reference_over_prepared":ref_med/opt_med,
        "entire_report_sha256":expected_digest,
        "note":"Timings vary across runs/hosts; no performance threshold or deployment guarantee. All comparisons retain original core certifier calls.",
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions",type=int,default=3)
    args=parser.parse_args()
    print(json.dumps(benchmark(args.repetitions),indent=2,sort_keys=True,allow_nan=False))
