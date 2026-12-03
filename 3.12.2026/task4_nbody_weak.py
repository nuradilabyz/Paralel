"""Task 4 - Iso-work N-body weak scaling, N(p) = round(sqrt(p) * N1).

Direct all-pairs softened gravity, STEPS timesteps, semi-implicit Euler.
Total pair interactions per step = N(p)^2 ~ p * N1^2, so work per worker is
constant. Two state-exchange mechanisms are compared:

  ipc : multiprocessing.Pool.map, the full coordinate arrays are pickled to
        every worker at every timestep; the parent integrates.
  shm : particle state lives in multiprocessing.shared_memory.SharedMemory;
        p persistent workers read it zero-copy, compute forces for their slice,
        synchronise on multiprocessing.Barrier(p) and integrate their slice.

Both modes use the same arithmetic in the same order, so the final-state
SHA-256 digests must be bit-identical.
"""
import argparse
import hashlib
import math
import multiprocessing as mp
import os
import random
from array import array
from multiprocessing import shared_memory

import labcore as lc

STEPS = 25
DT = 1e-3
EPS2 = 1e-3   # softening


def init_state(n):
    rng = random.Random(lc.worker_seed(f"nbody:{n}"))
    xs = [rng.random() for _ in range(n)]
    ys = [rng.random() for _ in range(n)]
    zs = [rng.random() for _ in range(n)]
    ms = [1.0 / n * (0.5 + rng.random()) for _ in range(n)]
    return xs, ys, zs, ms


def forces(xs, ys, zs, ms, lo, hi):
    sqrt = math.sqrt
    axl, ayl, azl = [], [], []
    for j in range(lo, hi):
        xj, yj, zj = xs[j], ys[j], zs[j]
        ax = ay = az = 0.0
        for xk, yk, zk, mk in zip(xs, ys, zs, ms):
            dx = xk - xj
            dy = yk - yj
            dz = zk - zj
            r2 = dx * dx + dy * dy + dz * dz + EPS2
            s = mk / (r2 * sqrt(r2))
            ax += s * dx
            ay += s * dy
            az += s * dz
        axl.append(ax)
        ayl.append(ay)
        azl.append(az)
    return axl, ayl, azl


def bounds(n, p):
    return [n * i // p for i in range(p + 1)]


def state_digest(xs, ys, zs, vx, vy, vz):
    h = hashlib.sha256()
    for arr in (xs, ys, zs, vx, vy, vz):
        h.update(array("d", arr).tobytes())
    return h.hexdigest()


# ------------------------------------------------------------- ipc mode
def ipc_task(args):
    xs, ys, zs, ms, lo, hi = args
    return os.getpid(), lo, forces(xs, ys, zs, ms, lo, hi), lc.rusage("self")


def run_ipc(p, n):
    xs, ys, zs, ms = init_state(n)
    vx, vy, vz = [0.0] * n, [0.0] * n, [0.0] * n
    b = bounds(n, p)
    ru_p0, ru_c0 = lc.rusage("self"), lc.rusage("children")
    t0 = lc.now_ns()
    pool = mp.Pool(p)
    t1 = lc.now_ns()
    pids, worker_ru = set(), {}
    for _ in range(STEPS):
        chunks = [(xs, ys, zs, ms, b[i], b[i + 1]) for i in range(p)]
        for pid, lo, (axl, ayl, azl), ru in pool.map(ipc_task, chunks, chunksize=1):
            pids.add(pid)
            worker_ru[pid] = ru
            for off in range(len(axl)):
                j = lo + off
                vx[j] += axl[off] * DT
                vy[j] += ayl[off] * DT
                vz[j] += azl[off] * DT
        for j in range(n):
            xs[j] += vx[j] * DT
            ys[j] += vy[j] * DT
            zs[j] += vz[j] * DT
    t2 = lc.now_ns()
    pool.close()
    pool.join()
    digest = state_digest(xs, ys, zs, vx, vy, vz)
    t3 = lc.now_ns()
    return (t1 - t0, t2 - t1, t3 - t2, sorted(pids), ru_p0, ru_c0,
            [{"pid": k, **(v or {})} for k, v in sorted(worker_ru.items())], digest)


# ------------------------------------------------------------- shm mode
def shm_worker(shm_name, n, lo, hi, barrier, out_q):
    shm = shared_memory.SharedMemory(name=shm_name)
    mv = shm.buf.cast("d")
    try:
        ms = mv[6 * n:7 * n].tolist()
        for _ in range(STEPS):
            xs = mv[0:n].tolist()          # read-only views of the broadcast state
            ys = mv[n:2 * n].tolist()
            zs = mv[2 * n:3 * n].tolist()
            axl, ayl, azl = forces(xs, ys, zs, ms, lo, hi)
            barrier.wait()                 # everyone finished reading positions
            for off in range(hi - lo):
                j = lo + off
                vxj = mv[3 * n + j] + axl[off] * DT
                vyj = mv[4 * n + j] + ayl[off] * DT
                vzj = mv[5 * n + j] + azl[off] * DT
                mv[3 * n + j] = vxj
                mv[4 * n + j] = vyj
                mv[5 * n + j] = vzj
                mv[j] = xs[j] + vxj * DT
                mv[n + j] = ys[j] + vyj * DT
                mv[2 * n + j] = zs[j] + vzj * DT
            barrier.wait()                 # slice updates visible before next step
        out_q.put((os.getpid(), lc.rusage("self")))
    finally:
        mv.release()
        shm.close()


def run_shm(p, n):
    xs, ys, zs, ms = init_state(n)
    ru_p0, ru_c0 = lc.rusage("self"), lc.rusage("children")
    t0 = lc.now_ns()
    shm = shared_memory.SharedMemory(create=True, size=7 * n * 8)
    mv = shm.buf.cast("d")
    mv[0:n] = array("d", xs)
    mv[n:2 * n] = array("d", ys)
    mv[2 * n:3 * n] = array("d", zs)
    mv[3 * n:6 * n] = array("d", [0.0] * (3 * n))
    mv[6 * n:7 * n] = array("d", ms)
    barrier = mp.Barrier(p)
    out_q = mp.Queue()
    b = bounds(n, p)
    procs = [mp.Process(target=shm_worker, args=(shm.name, n, b[i], b[i + 1], barrier, out_q))
             for i in range(p)]
    for pr in procs:
        pr.start()
    t1 = lc.now_ns()
    reports = [out_q.get() for _ in procs]
    for pr in procs:
        pr.join()
    t2 = lc.now_ns()
    if any(pr.exitcode != 0 for pr in procs):
        raise RuntimeError("shm worker failed")
    st = [mv[k * n:(k + 1) * n].tolist() for k in range(6)]
    digest = state_digest(*st)
    mv.release()
    shm.close()
    shm.unlink()
    t3 = lc.now_ns()
    return (t1 - t0, t2 - t1, t3 - t2, [pr.pid for pr in procs], ru_p0, ru_c0,
            [{"pid": pid, **(ru or {})} for pid, ru in sorted(reports)], digest)


def run_trial(mode, p, n1, trial):
    n = int(round(math.sqrt(p) * n1))
    fn = run_ipc if mode == "ipc" else run_shm
    t_setup, t_par, t_red, pids, ru_p0, ru_c0, worker_ru, digest = fn(p, n)
    return lc.trial_record(
        "task4", mode, trial, p, n * n, n1 * n1, t_setup, t_par, t_red, pids,
        lc.rusage_delta(ru_p0, lc.rusage("self")),
        lc.rusage_delta(ru_c0, lc.rusage("children")), worker_ru, digest,
        extra={"n_particles": n, "n1": n1, "steps": STEPS,
               "pair_interactions": n * n * STEPS})


def calibrate(target_s):
    n = 100
    while True:
        xs, ys, zs, ms = init_state(n)
        t0 = lc.now_ns()
        forces(xs, ys, zs, ms, 0, n)
        dt = lc.ns_to_s(lc.now_ns() - t0)
        if dt >= max(1.0, target_s / (STEPS * 40.0)) or n >= 20000:
            break
        n *= 2
    per_pair = dt / (n * n)
    n1 = int(round(math.sqrt(target_s / (STEPS * per_pair))))
    return max(n1, 8), n, dt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", type=float, default=160.0, help="target T1(N1) seconds")
    ap.add_argument("--procs", default="1,2,4,8")
    ap.add_argument("--modes", default="ipc,shm")
    ap.add_argument("--log", default="logs/task4.jsonl")
    a = ap.parse_args()

    log = lc.JsonlLog(a.log)
    print(f"[task4] calibrating N1 for T1 ~ {a.target:.0f}s over {STEPS} steps ...", flush=True)
    t0 = lc.now_ns()
    n1, pilot_n, pilot_s = calibrate(a.target)
    log.write({"type": "calibration", "task": "task4", "target_s": a.target,
               "pilot_n": pilot_n, "pilot_step_s": pilot_s, "n1": n1, "steps": STEPS,
               "calibration_s": lc.ns_to_s(lc.now_ns() - t0), "host": lc.host_info()})
    print(f"[task4] N1 = {n1} particles", flush=True)

    t1 = lc.T1Tracker()
    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    digests = {}
    for p in lc.parse_procs(a.procs):
        for mode in modes:
            rec = lc.finalize(run_trial(mode, p, n1, 1), t1)
            digests.setdefault(p, {})[mode] = rec["digest_sha256"]
            log.write(rec)
            lc.print_trial(rec)
        if len(digests[p]) > 1:
            same = len(set(digests[p].values())) == 1
            print(f"         N={rec['n_particles']} ipc/shm digests "
                  f"{'MATCH' if same else 'DIFFER'}", flush=True)
    log.close()


if __name__ == "__main__":
    main()
