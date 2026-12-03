"""Task 3 - Task 2 re-architected on zero-copy SharedMemory + Barrier(p).

Two shared byte buffers A and B (double buffering). Each step every worker
reads its slice (+ghost cells) from the current buffer, writes its new slice
into the other buffer, waits on Barrier(p), then the roles swap. The final
grid must hash bit-for-bit identical to Task 2.
"""
import argparse
import multiprocessing as mp
from multiprocessing import shared_memory

import kfcore as kc
from task2_ipc import STEPS, digest, init_domain, relax, run_serial


def shm_worker(names, lo, hi, barrier, out_q):
    shms = [shared_memory.SharedMemory(name=n) for n in names]
    bufs = [s.buf for s in shms]
    try:
        cur = 0
        for _ in range(STEPS):
            src = bytes(bufs[cur][lo:hi + 2])          # slice + 2 ghost cells
            bufs[1 - cur][lo + 1:hi + 1] = bytes(relax(src))
            barrier.wait()
            cur ^= 1
        out_q.put(kc.worker_stats())
    finally:
        del bufs
        for s in shms:
            s.close()


def run_shm(length, p):
    init = bytes([0] + init_domain(length) + [0])
    shms = [shared_memory.SharedMemory(create=True, size=length + 2) for _ in range(2)]
    try:
        shms[0].buf[:length + 2] = init
        shms[1].buf[:length + 2] = bytes(length + 2)
        barrier = mp.Barrier(p)
        out_q = mp.Queue()
        procs = [mp.Process(target=shm_worker,
                            args=([s.name for s in shms], lo, hi, barrier, out_q))
                 for lo, hi in kc.chunks(length, p)]
        for pr in procs:
            pr.start()
        workers = [out_q.get() for _ in procs]
        for pr in procs:
            pr.join()
        if any(pr.exitcode != 0 for pr in procs):
            raise RuntimeError("shm worker failed")
        final = bytes(shms[STEPS % 2].buf[1:length + 1])
    finally:
        for s in shms:
            s.close()
            s.unlink()
    return final, workers


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task2-log", default="logs/task2.jsonl",
                    help="reuse Task 2's calibrated L so the hashes are comparable")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--log", default="logs/task3.jsonl")
    a = ap.parse_args()

    import json
    with open(a.task2_log, encoding="utf-8") as fh:
        cal2 = next(json.loads(l) for l in fh if '"calibration"' in l)
    length = cal2["length"]
    log = kc.Log(a.log)
    log.calibration("task3", length=length, steps=STEPS, source="task2 calibration")
    print(f"[task3] L = {length} cells x {STEPS} steps (from Task 2)", flush=True)

    for p in (1, 2, 4, 8):
        for trial in range(1, a.trials + 1):
            with kc.Timer() as t:
                if p == 1:
                    cells, workers = bytes(run_serial(length)), [kc.worker_stats()]
                else:
                    cells, workers = run_shm(length, p)
            log.trial("task3", "shared_memory", p, trial, t, sorted(w["pid"] for w in workers),
                      workers, digest(cells), length=length, steps=STEPS)
    log.close()


if __name__ == "__main__":
    main()
