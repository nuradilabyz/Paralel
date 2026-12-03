"""Task 1 - Calibration + GIL (threads) vs process isolation, Karp-Flatt e(p).

Kernel: deterministic proof-of-work. For each item i, a 512-bit state derived
from SHA-256(machine seed, i) is pushed through ROUNDS modular exponentiations
mod a fixed 512-bit odd modulus, then the item's prime-gap signature is taken
by trial-dividing the result's low 20 bits against small primes.
Strong scaling: the same N items are split into p contiguous chunks.
"""
import argparse
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import kfcore as kc

ROUNDS = 24
MOD = (1 << 512) - 569          # fixed odd 512-bit modulus
SMALL_PRIMES = [p for p in range(3, 200) if all(p % d for d in range(2, int(p ** 0.5) + 1))]


def item(seed, i):
    x = int.from_bytes(hashlib.sha256(f"{seed}:{i}".encode()).digest() * 2, "big") % MOD
    for r in range(ROUNDS):
        x = pow(x, 65537 + 2 * r, MOD)
    low = x & 0xFFFFF
    gap = 0
    while any(low % q == 0 for q in SMALL_PRIMES):   # distance to next "rough" number
        low += 1
        gap += 1
    return x ^ gap


def run_chunk(args):
    seed, lo, hi = args
    out = [item(seed, i) for i in range(lo, hi)]
    return kc.worker_stats(), lo, out


def run(p, n, seed, executor_cls):
    if p == 1:
        st, _, out = run_chunk((seed, 0, n))
        return [st], out
    with executor_cls(max_workers=p) as ex:
        parts = list(ex.map(run_chunk, [(seed, lo, hi) for lo, hi in kc.chunks(n, p)]))
    parts.sort(key=lambda t: t[1])
    out = []
    for _, _, o in parts:
        out.extend(o)
    return [st for st, _, _ in parts], out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", type=float, default=780.0, help="T1 seconds (spec: 720-900)")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--log", default="logs/task1.jsonl")
    a = ap.parse_args()

    seed = kc.machine_seed()
    log = kc.Log(a.log)
    print(f"[task1] calibrating N for T1 ~ {a.target:.0f}s ...", flush=True)
    n, pilot_n, pilot_s = kc.calibrate(lambda k: run_chunk((seed, 0, k)), a.target, 64)
    log.calibration("task1", n=n, pilot_n=pilot_n, pilot_s=pilot_s, target_s=a.target,
                    rounds=ROUNDS, physical_cores_hint=os.cpu_count())
    print(f"[task1] N = {n} items", flush=True)

    for trial in range(1, a.trials + 1):
        with kc.Timer() as t:
            workers, out = run(1, n, seed, None)
        log.trial("task1", "serial", 1, trial, t, [w["pid"] for w in workers], workers,
                  kc.sha_ints(out), baseline_key="T1", n=n)
    for variant, cls in (("thread", ThreadPoolExecutor), ("process", ProcessPoolExecutor)):
        for p in (2, 4, 8):
            for trial in range(1, a.trials + 1):
                with kc.Timer() as t:
                    workers, out = run(p, n, seed, cls)
                log.trial("task1", variant, p, trial, t, sorted({w["pid"] for w in workers}),
                          workers, kc.sha_ints(out), baseline_key="T1", n=n)
    log.close()


if __name__ == "__main__":
    main()
