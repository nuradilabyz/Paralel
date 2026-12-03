"""Task 2 - Memory bandwidth & cache contention under weak scaling.

Each worker owns a private array('Q') of M1 unsigned 64-bit integers (larger
than per-core L2) and performs PASSES pseudo-random-stride read-modify-write
sweeps over it. Total footprint scales as p * M1; there is no algorithmic
serial work, so any growth of Tp comes from shared L3 / DRAM / scheduler
contention.
"""
import argparse
import hashlib
import math
import os
import random
from array import array
from concurrent.futures import ProcessPoolExecutor

import labcore as lc

PASSES = 40
MASK64 = (1 << 64) - 1
MUL = 6364136223846793005  # Knuth MMIX LCG multiplier


def coprime_stride(rng, m):
    if m <= 2:
        return 1
    s = rng.randrange(m // 3, m) | 1
    while math.gcd(s, m) != 1:
        s += 2
        if s >= m:
            s = 1
    return s


def sweep(buf, m, passes, rng):
    for k in range(passes):
        stride = coprime_stride(rng, m)
        idx = rng.randrange(m)
        add = 2 * k + 1
        for _ in range(m):           # visits every element exactly once
            buf[idx] = (buf[idx] * MUL + add + idx) & MASK64
            idx += stride
            if idx >= m:
                idx -= m


def worker(args):
    worker_id, m, passes = args
    rng = random.Random(lc.worker_seed(worker_id))
    buf = array("Q", bytes(8 * m))
    sweep(buf, m, passes, rng)
    digest = hashlib.sha256(buf).hexdigest()
    return {"pid": os.getpid(), "worker_id": worker_id, "digest": digest,
            "bytes": 8 * m, "rusage": lc.rusage("self")}


def calibrate(target_s, passes):
    m = 1 << 21  # 16 MiB pilot buffer: already past per-core L2
    rng = random.Random(lc.worker_seed("calibration"))
    buf = array("Q", bytes(8 * m))
    t0 = lc.now_ns()
    sweep(buf, m, 1, rng)
    dt = lc.ns_to_s(lc.now_ns() - t0)
    per_elem = dt / m
    m1 = int(target_s / (passes * per_elem))
    capped = False
    ram = lc.total_ram_bytes()
    if ram:  # keep the p=8 footprint under ~55% of physical RAM
        limit = int(0.55 * ram / (8 * 8))
        if m1 > limit:
            m1, capped = limit, True
    return max(m1, 1024), m, dt, capped


def run_trial(p, m1, passes, trial):
    ru_p0, ru_c0 = lc.rusage("self"), lc.rusage("children")
    t0 = lc.now_ns()
    ex = ProcessPoolExecutor(max_workers=p)
    futs = [ex.submit(worker, (wid, m1, passes)) for wid in range(p)]
    t1 = lc.now_ns()
    results = [f.result() for f in futs]
    t2 = lc.now_ns()
    ex.shutdown(wait=True)
    digest = hashlib.sha256("".join(r["digest"] for r in results).encode()).hexdigest()
    t3 = lc.now_ns()
    total_bytes = sum(r["bytes"] for r in results)
    t_par = lc.ns_to_s(t2 - t1)
    touched = total_bytes * passes * 2  # one read + one write per element per pass
    return lc.trial_record(
        "task2", "membw", trial, p, p * m1, m1, t1 - t0, t2 - t1, t3 - t2,
        [r["pid"] for r in results], lc.rusage_delta(ru_p0, lc.rusage("self")),
        lc.rusage_delta(ru_c0, lc.rusage("children")),
        [{"pid": r["pid"], **(r["rusage"] or {})} for r in results], digest,
        extra={"passes": passes, "footprint_bytes": total_bytes,
               "effective_bw_MBps": touched / t_par / 1e6 if t_par > 0 else None,
               "peak_worker_rss_kb": max((r["rusage"] or {}).get("maxrss_kb", 0)
                                         for r in results)})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", type=float, default=150.0, help="target T1(M1) seconds")
    ap.add_argument("--passes", type=int, default=PASSES)
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--procs", default="1,2,4,8")
    ap.add_argument("--log", default="logs/task2.jsonl")
    a = ap.parse_args()

    log = lc.JsonlLog(a.log)
    print(f"[task2] calibrating M1 for T1 ~ {a.target:.0f}s ...", flush=True)
    t0 = lc.now_ns()
    m1, pilot_m, pilot_s, capped = calibrate(a.target, a.passes)
    log.write({"type": "calibration", "task": "task2", "target_s": a.target,
               "pilot_m": pilot_m, "pilot_pass_s": pilot_s, "m1": m1,
               "m1_bytes": 8 * m1, "capped_by_ram": capped, "passes": a.passes,
               "calibration_s": lc.ns_to_s(lc.now_ns() - t0), "host": lc.host_info()})
    print(f"[task2] M1 = {m1} uint64 ({8 * m1 / 2**20:.0f} MiB per worker)"
          f"{' [capped by RAM]' if capped else ''}", flush=True)

    t1 = lc.T1Tracker()
    for p in lc.parse_procs(a.procs):
        for trial in range(1, a.trials + 1):
            rec = lc.finalize(run_trial(p, m1, a.passes, trial), t1)
            log.write(rec)
            lc.print_trial(rec)
            print(f"         footprint={rec['footprint_bytes'] / 2**20:.0f} MiB "
                  f"peakRSS/worker={rec['peak_worker_rss_kb'] / 1024:.0f} MiB "
                  f"eff.BW={rec['effective_bw_MBps']:.1f} MB/s", flush=True)
    log.close()


if __name__ == "__main__":
    main()
