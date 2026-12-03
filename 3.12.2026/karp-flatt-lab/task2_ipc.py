"""Task 2 - 1D stencil relaxation with Pool.map ghost-cell exchange (IPC cost).

Domain: L cells of 8-bit values in a flat list with fixed zero boundaries.
Each of STEPS steps:  new[i] = (a[i-1] + 2*a[i] + a[i+1] + 1) & 255.
p = 1 runs serially; p > 1 splits the domain into p contiguous slices and, at
EVERY step, ships each slice plus its two ghost cells to the workers via
Pool.map and receives the new slice back (pickle + pipe copy per step).
"""
import argparse
import hashlib
import random

import kfcore as kc

STEPS = 500


def init_domain(length):
    rng = random.Random(kc.machine_seed(f"stencil:{length}"))
    return [rng.randrange(256) for _ in range(length)]


def relax(src):
    """src includes one ghost cell at each end; returns the updated interior."""
    return [(l + c + c + r + 1) & 255 for l, c, r in zip(src, src[1:], src[2:])]


def stencil_task(src):
    return relax(src), kc.worker_stats()


def run_serial(length):
    a = [0] + init_domain(length) + [0]
    for _ in range(STEPS):
        a = [0] + relax(a) + [0]
    return a[1:-1]


def digest(cells):
    return hashlib.sha256(bytes(cells)).hexdigest()


def run_pool(length, p):
    import multiprocessing as mp
    a = [0] + init_domain(length) + [0]
    bounds = kc.chunks(length, p)
    workers = {}
    with mp.Pool(p) as pool:
        for _ in range(STEPS):
            parts = pool.map(stencil_task, [a[lo:hi + 2] for lo, hi in bounds], chunksize=1)
            a = [0]
            for new, st in parts:
                a.extend(new)
                workers[st["pid"]] = st
            a.append(0)
    return a[1:-1], list(workers.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", type=float, default=300.0, help="T1 seconds")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--log", default="logs/task2.jsonl")
    a = ap.parse_args()

    log = kc.Log(a.log)
    print(f"[task2] calibrating L for T1 ~ {a.target:.0f}s ...", flush=True)

    def pilot(k):
        x = [0] * (k + 2)
        for _ in range(STEPS // 10):
            x = [0] + relax(x) + [0]
    length, pilot_l, pilot_s = kc.calibrate(pilot, a.target / 10, 1000)
    log.calibration("task2", length=length, steps=STEPS, pilot_l=pilot_l, pilot_s=pilot_s,
                    target_s=a.target)
    print(f"[task2] L = {length} cells x {STEPS} steps", flush=True)

    for p in (1, 2, 4, 8):
        for trial in range(1, a.trials + 1):
            with kc.Timer() as t:
                if p == 1:
                    cells, workers = run_serial(length), [kc.worker_stats()]
                else:
                    cells, workers = run_pool(length, p)
            log.trial("task2", "pool_map", p, trial, t, sorted(w["pid"] for w in workers),
                      workers, digest(cells), length=length, steps=STEPS)
    log.close()


if __name__ == "__main__":
    main()
