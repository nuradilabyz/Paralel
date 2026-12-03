"""Task 1 - Calibration + embarrassingly parallel Monte Carlo weak scaling.

Kernel: Feynman-Kac Monte Carlo path integral
    I = E[ exp( -1/2 * integral_0^T B(t)^2 dt ) ],  B = Brownian motion, B(0)=0
whose exact value is 1/sqrt(cosh(T)) (T=1 -> 0.80501...). Each sample is one
discretised Brownian trajectory of STEPS steps (trapezoid rule).

Weak scaling: N(p) = p * N1 trajectories, each worker always does N1.
"""
import argparse
import hashlib
import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor

import labcore as lc

T_END = 1.0
STEPS = 64
BLOCK = 4096          # partial sums are combined with math.fsum
EXACT = 1.0 / math.sqrt(math.cosh(T_END))


def simulate(worker_id, n_samples):
    rng = random.Random(lc.worker_seed(worker_id))
    gauss = rng.gauss
    dt = T_END / STEPS
    sd = math.sqrt(dt)
    half_dt = 0.5 * dt
    exp = math.exp
    blocks, blocks_sq = [], []
    acc = acc_sq = 0.0
    for i in range(n_samples):
        x = 0.0
        prev_v = 0.0          # V(x)=x^2/2 at x=0
        integral = 0.0
        for _ in range(STEPS):
            x += sd * gauss(0.0, 1.0)
            v = 0.5 * x * x
            integral += half_dt * (prev_v + v)
            prev_v = v
        f = exp(-integral)
        acc += f
        acc_sq += f * f
        if (i + 1) % BLOCK == 0:
            blocks.append(acc)
            blocks_sq.append(acc_sq)
            acc = acc_sq = 0.0
    blocks.append(acc)
    blocks_sq.append(acc_sq)
    return math.fsum(blocks), math.fsum(blocks_sq)


def worker(args):
    worker_id, n_samples = args
    s, s2 = simulate(worker_id, n_samples)
    return {"pid": os.getpid(), "worker_id": worker_id, "n": n_samples,
            "sum": s, "sumsq": s2, "rusage": lc.rusage("self")}


def calibrate(target_s):
    n = 500
    while True:
        t0 = lc.now_ns()
        simulate("calibration", n)
        dt = lc.ns_to_s(lc.now_ns() - t0)
        if dt >= max(2.0, target_s / 60.0) or n >= 50_000_000:
            break
        n *= 2
    n1 = max(1, int(round(n * target_s / dt)))
    return n1, n, dt


def run_trial(p, n1, trial):
    ru_p0, ru_c0 = lc.rusage("self"), lc.rusage("children")
    t0 = lc.now_ns()
    ex = ProcessPoolExecutor(max_workers=p)
    futs = [ex.submit(worker, (wid, n1)) for wid in range(p)]
    t1_ns = lc.now_ns()
    results = [f.result() for f in futs]
    t2 = lc.now_ns()
    ex.shutdown(wait=True)
    total_n = sum(r["n"] for r in results)
    total = math.fsum(r["sum"] for r in results)
    total_sq = math.fsum(r["sumsq"] for r in results)
    mean = total / total_n
    var = max(total_sq / total_n - mean * mean, 0.0)
    stderr = math.sqrt(var / total_n)
    state = json.dumps([[r["worker_id"], r["n"], repr(r["sum"]), repr(r["sumsq"])]
                        for r in results]).encode()
    digest = hashlib.sha256(state).hexdigest()
    t3 = lc.now_ns()
    return lc.trial_record(
        "task1", "mc", trial, p, total_n, n1, t1_ns - t0, t2 - t1_ns, t3 - t2,
        [r["pid"] for r in results], lc.rusage_delta(ru_p0, lc.rusage("self")),
        lc.rusage_delta(ru_c0, lc.rusage("children")),
        [{"pid": r["pid"], **(r["rusage"] or {})} for r in results], digest,
        extra={"estimate": mean, "stderr": stderr, "exact": EXACT,
               "abs_error": abs(mean - EXACT), "steps": STEPS})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", type=float, default=195.0,
                    help="calibration target for T1(N1) in seconds (spec: 180-210)")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--procs", default="1,2,4,8")
    ap.add_argument("--log", default="logs/task1.jsonl")
    a = ap.parse_args()

    log = lc.JsonlLog(a.log)
    print(f"[task1] calibrating N1 for T1 ~ {a.target:.0f}s ...", flush=True)
    t0 = lc.now_ns()
    n1, pilot_n, pilot_s = calibrate(a.target)
    log.write({"type": "calibration", "task": "task1", "target_s": a.target,
               "pilot_n": pilot_n, "pilot_s": pilot_s, "n1": n1,
               "calibration_s": lc.ns_to_s(lc.now_ns() - t0), "host": lc.host_info()})
    print(f"[task1] N1 = {n1} trajectories (pilot {pilot_n} in {pilot_s:.2f}s)", flush=True)

    t1 = lc.T1Tracker()
    for p in lc.parse_procs(a.procs):
        for trial in range(1, a.trials + 1):
            rec = lc.finalize(run_trial(p, n1, trial), t1)
            log.write(rec)
            lc.print_trial(rec)
            print(f"         estimate={rec['estimate']:.6f} +/- {rec['stderr']:.6f} "
                  f"(exact {EXACT:.6f})", flush=True)
    log.close()


if __name__ == "__main__":
    main()
