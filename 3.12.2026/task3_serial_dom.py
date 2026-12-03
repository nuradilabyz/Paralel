"""Task 3 - Non-negligible serial aggregation and an expanding alpha_p.

Parallel phase: each worker derives K1 candidates by iterated SHA-256
(key stretching, ROUNDS rounds), keeps ~1/8 of them (first digest byte < 32)
and sorts its survivors locally.

Serial phase (T_reduce, parent only): collect all p * K1 candidate lists,
do a deterministic pure-Python pairwise merge sort of the p sorted runs,
deduplicate, cross-correlate 24-bit prefix collisions between workers and
hash the merged stream. This work grows with p while the per-worker parallel
work stays constant, so alpha_p = (T_setup + T_reduce) / Tp grows with p.
"""
import argparse
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor

import labcore as lc

ROUNDS = 192
KEEP_BELOW = 32  # keep if first digest byte < 32  -> ~1/8 survive


def extract(worker_id, k):
    seed = lc.worker_seed(worker_id).encode()
    sha = hashlib.sha256
    out = []
    for i in range(k):
        h = sha(seed + i.to_bytes(8, "little")).digest()
        for _ in range(ROUNDS - 1):
            h = sha(h).digest()
        if h[0] < KEEP_BELOW:
            out.append((h, worker_id, i))
    out.sort()
    return out


def worker(args):
    worker_id, k = args
    cands = extract(worker_id, k)
    return {"pid": os.getpid(), "worker_id": worker_id, "k": k,
            "cands": cands, "rusage": lc.rusage("self")}


def merge_two(a, b):
    out = []
    append = out.append
    i = j = 0
    la, lb = len(a), len(b)
    while i < la and j < lb:
        if a[i] <= b[j]:
            append(a[i])
            i += 1
        else:
            append(b[j])
            j += 1
    out.extend(a[i:])
    out.extend(b[j:])
    return out


def serial_reduce(runs):
    # 1) deterministic pairwise merge sort of the p sorted runs (log2 p levels)
    while len(runs) > 1:
        nxt = [merge_two(runs[i], runs[i + 1]) for i in range(0, len(runs) - 1, 2)]
        if len(runs) % 2:
            nxt.append(runs[-1])
        runs = nxt
    merged = runs[0] if runs else []
    # 2) deduplicate on digest, 3) cross-correlate 24-bit prefix collisions,
    # 4) hash the final merged stream
    stream = hashlib.sha256()
    unique = dupes = pairs = cross_pairs = 0
    last_h = None
    run_prefix, run_counts = None, {}

    def close_run():
        nonlocal pairs, cross_pairs
        c = sum(run_counts.values())
        if c > 1:
            same = sum(v * (v - 1) // 2 for v in run_counts.values())
            total = c * (c - 1) // 2
            pairs += total
            cross_pairs += total - same

    for h, wid, i in merged:
        if h == last_h:
            dupes += 1
            continue
        last_h = h
        unique += 1
        stream.update(h)
        prefix = h[:3]  # sorted order keeps equal prefixes adjacent
        if prefix != run_prefix:
            close_run()
            run_prefix, run_counts = prefix, {}
        run_counts[wid] = run_counts.get(wid, 0) + 1
    close_run()
    return {"unique": unique, "dupes": dupes, "prefix_pairs": pairs,
            "cross_worker_pairs": cross_pairs, "digest": stream.hexdigest()}


def calibrate(target_s):
    k = 200
    while True:
        t0 = lc.now_ns()
        extract("calibration", k)
        dt = lc.ns_to_s(lc.now_ns() - t0)
        if dt >= max(2.0, target_s / 60.0) or k >= 10_000_000:
            break
        k *= 2
    return max(8, int(round(k * target_s / dt))), k, dt


def run_trial(p, k1, trial):
    ru_p0, ru_c0 = lc.rusage("self"), lc.rusage("children")
    t0 = lc.now_ns()
    ex = ProcessPoolExecutor(max_workers=p)
    futs = [ex.submit(worker, (wid, k1)) for wid in range(p)]
    t1 = lc.now_ns()
    results = [f.result() for f in futs]   # includes pickling back of candidate lists
    t2 = lc.now_ns()
    ex.shutdown(wait=True)
    runs = [r.pop("cands") for r in results]
    n_cands = sum(len(r) for r in runs)
    red = serial_reduce(runs)
    t3 = lc.now_ns()
    return lc.trial_record(
        "task3", "serial_merge", trial, p, p * k1, k1, t1 - t0, t2 - t1, t3 - t2,
        [r["pid"] for r in results], lc.rusage_delta(ru_p0, lc.rusage("self")),
        lc.rusage_delta(ru_c0, lc.rusage("children")),
        [{"pid": r["pid"], **(r["rusage"] or {})} for r in results], red["digest"],
        extra={"rounds": ROUNDS, "candidates_collected": n_cands,
               "unique": red["unique"], "duplicates": red["dupes"],
               "prefix24_pairs": red["prefix_pairs"],
               "cross_worker_pairs": red["cross_worker_pairs"]})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", type=float, default=150.0, help="target T1(K1) seconds")
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--procs", default="1,2,4,8")
    ap.add_argument("--log", default="logs/task3.jsonl")
    a = ap.parse_args()

    log = lc.JsonlLog(a.log)
    print(f"[task3] calibrating K1 for T1 ~ {a.target:.0f}s ...", flush=True)
    t0 = lc.now_ns()
    k1, pilot_k, pilot_s = calibrate(a.target)
    log.write({"type": "calibration", "task": "task3", "target_s": a.target,
               "pilot_k": pilot_k, "pilot_s": pilot_s, "k1": k1, "rounds": ROUNDS,
               "calibration_s": lc.ns_to_s(lc.now_ns() - t0), "host": lc.host_info()})
    print(f"[task3] K1 = {k1} candidates per worker", flush=True)

    t1 = lc.T1Tracker()
    for p in lc.parse_procs(a.procs):
        for trial in range(1, a.trials + 1):
            rec = lc.finalize(run_trial(p, k1, trial), t1)
            log.write(rec)
            lc.print_trial(rec)
            print(f"         collected={rec['candidates_collected']} "
                  f"prefix24 pairs={rec['prefix24_pairs']} "
                  f"(cross-worker {rec['cross_worker_pairs']})", flush=True)
    log.close()


if __name__ == "__main__":
    main()
