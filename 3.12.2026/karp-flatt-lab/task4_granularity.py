"""Task 4 - Heavy-tailed Mandelbrot workload and chunksize sensitivity.

M tasks = M rows of an asymmetric window of the complex plane
(x in [-2.0, 0.6], y in [0, 1.25]); rows near y=0 cross the set interior and
hit MAXITER for many pixels, so per-row cost is heavily skewed and clustered.
p = 4 and 8 are run under three regimes of Pool.map chunksize:
static M//p, medium M//(8p), and fine-grained dynamic 1.
"""
import argparse
import hashlib
import multiprocessing as mp

import kfcore as kc

M = 1200          # rows (tasks)
MAXITER = 600


def row(args):
    y_idx, width = args
    y = 1.25 * y_idx / (M - 1)
    out = bytearray()
    for xi in range(width):
        cr = -2.0 + 2.6 * xi / (width - 1)
        zr = zi = 0.0
        n = 0
        while n < MAXITER and zr * zr + zi * zi <= 4.0:
            zr, zi = zr * zr - zi * zi + cr, 2.0 * zr * zi + y
            n += 1
        out += n.to_bytes(2, "little")
    return y_idx, bytes(out), kc.worker_stats()


def run(width, p, chunksize):
    items = [(i, width) for i in range(M)]
    if p == 1:
        res = [row(it) for it in items]
    else:
        with mp.Pool(p) as pool:
            res = pool.map(row, items, chunksize=chunksize)
    res.sort(key=lambda t: t[0])
    h = hashlib.sha256()
    for _, b, _ in res:
        h.update(b)
    workers = {st["pid"]: st for _, _, st in res}
    return h.hexdigest(), list(workers.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", type=float, default=240.0, help="T1 seconds")
    ap.add_argument("--baseline-trials", type=int, default=4)
    ap.add_argument("--log", default="logs/task4.jsonl")
    a = ap.parse_args()

    log = kc.Log(a.log)
    print(f"[task4] calibrating width for T1 ~ {a.target:.0f}s ...", flush=True)
    width, pilot_w, pilot_s = kc.calibrate(lambda w: [row((i, w)) for i in range(0, M, 20)],
                                           a.target / 20, 8)
    width = max(width, 8)
    log.calibration("task4", m_tasks=M, width=width, maxiter=MAXITER, pilot_width=pilot_w,
                    pilot_s=pilot_s, target_s=a.target)
    print(f"[task4] M = {M} rows x width {width}", flush=True)

    for trial in range(1, a.baseline_trials + 1):
        with kc.Timer() as t:
            d, workers = run(width, 1, 1)
        log.trial("task4", "serial", 1, trial, t, [w["pid"] for w in workers], workers, d,
                  baseline_key="T1", chunksize=None, width=width)
    for p in (4, 8):
        for regime, cs in (("static", M // p), ("medium", max(1, M // (8 * p))), ("dynamic", 1)):
            with kc.Timer() as t:
                d, workers = run(width, p, cs)
            log.trial("task4", regime, p, 1, t, sorted(w["pid"] for w in workers), workers, d,
                      baseline_key="T1", chunksize=cs, width=width)
    log.close()


if __name__ == "__main__":
    main()
