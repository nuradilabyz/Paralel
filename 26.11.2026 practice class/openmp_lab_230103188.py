# =============================================================================
# OpenMP Multithreading & Performance Engineering in Python
# Instructor - Sufyan bin Uzayr  |  Practice class 26.11.2026
# Student: Abyz Nuradil  |  ID: 230103188
#
# Run:  python openmp_lab_230103188.py
# Needs: numpy, numba (OpenMP threading layer available, e.g. libomp/libgomp)
# =============================================================================

# SECTION 0: LOCAL OPENMP ENVIRONMENT & DETERMINISTIC SEED HARNESS
import os
os.environ["NUMBA_THREADING_LAYER"] = "omp"  # Force native OpenMP runtime (libgomp / iomp)

import time, hashlib, json, math, platform
import numpy as np
import numba as nb
from numba import njit, prange, set_num_threads, get_num_threads, get_thread_id

STUDENT_NAME = "Abyz Nuradil"   # <-- Enter your full name
STUDENT_ID = 230103188          # <-- Enter your numeric Student ID

assert isinstance(STUDENT_ID, int) and STUDENT_ID > 0, "Set a valid numeric STUDENT_ID!"
assert (os.cpu_count() or 1) >= 4, "Local multi-core CPU (>=4 logical cores) required; no Colab!"


# Trigger OpenMP layer initialization and verify backend
@njit(parallel=True)
def _omp_probe():
    acc = 0
    for i in prange(64):
        acc += get_thread_id() + 1
    return acc


_ = _omp_probe()
assert nb.threading_layer() == "omp", f"Expected 'omp' layer, got {nb.threading_layer()}"

rng = np.random.default_rng(STUDENT_ID)

# Student-specific OpenMP parameters
N_T1       = 4_000_000 + (STUDENT_ID % 991) * 1024
BINS_T1    = 48 + (STUDENT_ID % 17)
ITERS_T2   = 35_000_000 + (STUDENT_ID % 503) * 10_000
PAD_STRIDE = 8 + (STUDENT_ID % 5) * 8   # >= 8 int64 slots (>= 64 bytes cache-line isolation)
ROWS_T3    = 12_000 + (STUDENT_ID % 257) * 16
SKEW_MOD   = 37 + (STUDENT_ID % 19)
GRID_H     = 384 + (STUDENT_ID % 4) * 32
GRID_W     = 512 + (STUDENT_ID % 5) * 32
OMEGA_SOR  = np.float64(1.72 + (STUDENT_ID % 11) * 0.015)

data_t1    = rng.integers(0, BINS_T1, size=N_T1, dtype=np.int32)
weights_t1 = rng.uniform(0.25, 2.50, size=N_T1).astype(np.float64)

print(f"Backend: {nb.threading_layer()} | Logical Cores: {os.cpu_count()} | Student: {STUDENT_ID}")

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
MAX_POOL = nb.config.NUMBA_NUM_THREADS
THREAD_SWEEP = [t for t in (1, 2, 4, 8) if t <= MAX_POOL]
TELEMETRY = {"params": {
    "N_T1": N_T1, "BINS_T1": BINS_T1, "ITERS_T2": ITERS_T2, "PAD_STRIDE": PAD_STRIDE,
    "ROWS_T3": ROWS_T3, "SKEW_MOD": SKEW_MOD, "GRID_H": GRID_H, "GRID_W": GRID_W,
    "OMEGA_SOR": float(OMEGA_SOR)},
    "host": {"platform": platform.platform(), "machine": platform.machine(),
             "python": platform.python_version(), "numpy": np.__version__,
             "numba": nb.__version__, "numba_pool_threads": MAX_POOL}}

print(f"Thread sweep: {THREAD_SWEEP} | Numba pool size: {MAX_POOL}")
print("Params:", json.dumps(TELEMETRY["params"]))


def wall(fn, *args, repeats=3):
    """Best-of-N wall-clock time (seconds) and the last result."""
    best, res = float("inf"), None
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = fn(*args)
        best = min(best, time.perf_counter() - t0)
    return best, res


def banner(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# =============================================================================
# TASK 1: Race-Condition Forensics & Thread-Private Histogram Reduction
# =============================================================================
banner("TASK 1: Race-condition forensics & thread-private histogram reduction")


# TASK 1 STARTER: UNSAFE CONCURRENT ACCUMULATION (kept exactly as given)
@njit(parallel=True)
def buggy_hist_omp(indices, weights, num_bins):
    hist = np.zeros(num_bins, dtype=np.int64)
    w_sums = np.zeros(num_bins, dtype=np.float64)
    for i in prange(indices.shape[0]):
        b = indices[i]
        hist[b] += 1                # Data race across OpenMP threads
        w_sums[b] += weights[i]     # Non-associative floating-point race
    return hist, w_sums


# Fixed-point scale for reproducible weight summation (2^32).
# Each weight is converted once to an exact int64 "tick" count; integer addition
# is associative, so the per-thread partials can be merged in ANY grouping and
# still give bit-identical totals for 1, 2, 4 and 8 threads.
FX_SCALE = np.float64(2.0 ** 32)


@njit(parallel=True)
def safe_hist_omp(indices, weights, num_bins):
    max_threads = get_num_threads()
    # Thread-private buffers: each worker owns exactly one row.
    local_hist = np.zeros((max_threads, num_bins), dtype=np.int64)
    local_wfx = np.zeros((max_threads, num_bins), dtype=np.int64)
    # worker_hits padded to 8 int64 (64 B) per thread so the counter itself
    # does not create false sharing; worker_hits[tid, 0] is the counter.
    worker_hits = np.zeros((max_threads, 8), dtype=np.int64)
    n = indices.shape[0]
    for i in prange(n):
        tid = get_thread_id()
        b = indices[i]
        local_hist[tid, b] += 1
        local_wfx[tid, b] += np.int64(weights[i] * FX_SCALE + 0.5)
        worker_hits[tid, 0] += 1
    # Deterministic row-wise reduction 0 .. max_threads-1 (after the implicit barrier)
    hist = np.zeros(num_bins, dtype=np.int64)
    wfx = np.zeros(num_bins, dtype=np.int64)
    for t in range(max_threads):
        for b in range(num_bins):
            hist[b] += local_hist[t, b]
            wfx[b] += local_wfx[t, b]
    w_sums = np.empty(num_bins, dtype=np.float64)
    for b in range(num_bins):
        w_sums[b] = wfx[b] / FX_SCALE
    return hist, w_sums, worker_hits[:, 0].copy()


# --- Part 1: empirical race demonstration ----------------------------------
set_num_threads(1)
buggy_hist_omp(data_t1[:1024], weights_t1[:1024], BINS_T1)          # JIT warm-up
ref_hist, ref_w = buggy_hist_omp(data_t1, weights_t1, BINS_T1)       # 1 thread => race-free
assert int(ref_hist.sum()) == N_T1
exact_hist = np.bincount(data_t1, minlength=BINS_T1).astype(np.int64)
assert np.array_equal(ref_hist, exact_hist)

T1_RACE_THREADS = THREAD_SWEEP[-1]
set_num_threads(T1_RACE_THREADS)
race_runs = []
for run in range(10):
    h, w = buggy_hist_omp(data_t1, weights_t1, BINS_T1)
    lost = int(N_T1 - np.sum(h))
    max_count_diff = int(np.max(np.abs(h - ref_hist)))
    max_w_diff = float(np.max(np.abs(w - ref_w)))
    race_runs.append({"run": run + 1, "lost_counts": lost,
                      "max_bin_count_discrepancy": max_count_diff,
                      "max_weight_sum_discrepancy": max_w_diff})
    print(f"  buggy run {run + 1:2d} @ {T1_RACE_THREADS} thr: lost={lost:8d} | "
          f"max |Δcount|={max_count_diff:7d} | max |Δw|={max_w_diff:14.6f}")
total_lost = sum(r["lost_counts"] for r in race_runs)
print(f"  TOTAL lost counts over 10 runs: {total_lost} "
      f"(avg {total_lost / 10:.1f} per run = {100 * total_lost / (10 * N_T1):.3f}% of N_T1)")

# --- Part 2: deterministic thread-private kernel -------------------------
safe_results = {}
for nt in THREAD_SWEEP:
    set_num_threads(nt)
    safe_hist_omp(data_t1[:1024], weights_t1[:1024], BINS_T1)       # warm-up
    t, (h, w, hits) = wall(safe_hist_omp, data_t1, weights_t1, BINS_T1)
    active = int(np.count_nonzero(hits))
    safe_results[nt] = (h, w, hits)
    print(f"  safe_hist_omp @ {nt} thr: {t * 1e3:8.2f} ms | active workers={active}/{nt} | "
          f"worker_hits={hits.tolist()}")
    assert int(h.sum()) == N_T1 and np.array_equal(h, exact_hist)
    assert hits.sum() == N_T1
    assert active == nt, "Not every OpenMP worker participated!"

h0, w0, _ = safe_results[THREAD_SWEEP[0]]
for nt in THREAD_SWEEP[1:]:
    h, w, _ = safe_results[nt]
    assert np.array_equal(h, h0), "hist not identical across thread counts"
    assert w.tobytes() == w0.tobytes(), "w_sums not bit-identical across thread counts"
w_vs_float_ref = float(np.max(np.abs(w0 - ref_w)))
print(f"  Bit-identical hist & w_sums across {THREAD_SWEEP}: OK")
print(f"  max |w_sums(safe) - w_sums(1-thread float ref)| = {w_vs_float_ref:.3e}  (fixed-point rounding only)")

hist_t1, wsums_t1, _ = safe_results[THREAD_SWEEP[-1]]
TELEMETRY["task1"] = {"race_threads": T1_RACE_THREADS, "race_runs": race_runs,
                      "total_lost_10_runs": total_lost,
                      "safe_bit_identical_threads": THREAD_SWEEP,
                      "safe_vs_float_ref_max_abs": w_vs_float_ref}

DIAGNOSIS_T1 = (
    "Even if every hist[b] += 1 were made atomic, the w_sums result would still be "
    "non-deterministic because IEEE-754 floating-point addition is not associative: "
    "(a + b) + c is rounded after every step, so it can differ from a + (b + c) in the last bits. "
    "With OpenMP the order in which threads reach a bin, and the way prange splits the index range "
    "across 1, 2, 4 or 8 workers, changes from run to run, so each bin sums the same weights in a "
    "different order and picks up different rounding errors. Thread-private buffers remove the lost "
    "updates, but per-thread float partials would still change with the thread count, because the "
    "grouping of partial sums changes. My safe_hist_omp therefore accumulates weights as exact int64 "
    "fixed-point ticks (2^32 per unit) in the private rows and merges rows 0..max_threads-1 in a fixed "
    "order; integer addition is associative, so the output is bit-identical for 1, 2, 4 and 8 threads."
)

# =============================================================================
# TASK 2: Eliminating Cache-Line False Sharing in OpenMP
# =============================================================================
banner("TASK 2: Cache-line false sharing vs padded thread state")


# TASK 2 BASELINE: CONTIGUOUS CACHE-LINE CONTENTION (kept exactly as given)
@njit(parallel=True)
def unpadded_state_omp(iters, seed_val):
    n_threads = get_num_threads()
    state = np.zeros(n_threads, dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for step in range(iters):
            x = (x * np.int64(6364136223846793005) + np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            state[tid] ^= (x >> 17)  # Writes directly to shared cache line on every iteration!
    return state


@njit(parallel=True)
def padded_state_omp(iters, seed_val, pad_stride):
    n_threads = get_num_threads()
    # Each worker's active slot padded_state[tid, 0] is pad_stride * 8 bytes away
    # from the next worker's slot => never on the same 64-byte cache line.
    padded_state = np.zeros((n_threads, pad_stride), dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for step in range(iters):
            x = (x * np.int64(6364136223846793005) + np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            padded_state[tid, 0] ^= (x >> 17)  # store still inside the loop (not hoisted)
    return padded_state


assert PAD_STRIDE * 8 >= 64
set_num_threads(1)
unpadded_state_omp(1000, STUDENT_ID)                 # warm-up / JIT
padded_state_omp(1000, STUDENT_ID, PAD_STRIDE)
t2_rows = []
t2_states = {}
for nt in THREAD_SWEEP:
    set_num_threads(nt)
    unpadded_state_omp(1000, STUDENT_ID)             # warm-up at this thread count
    padded_state_omp(1000, STUDENT_ID, PAD_STRIDE)
    t_un, s_un = wall(unpadded_state_omp, ITERS_T2, STUDENT_ID, repeats=3)
    t_pd, s_pd = wall(padded_state_omp, ITERS_T2, STUDENT_ID, PAD_STRIDE, repeats=3)
    assert np.array_equal(s_un, s_pd[:, 0]), f"padded != unpadded at {nt} threads"
    t2_states[nt] = s_pd[:, 0].copy()
    ratio = t_un / t_pd
    t2_rows.append({"threads": nt, "unpadded_s": t_un, "padded_s": t_pd, "padded_speedup": ratio})
    print(f"  {nt} thr: unpadded {t_un:7.3f} s | padded {t_pd:7.3f} s | padded speedup x{ratio:5.2f} | equal=OK")

base_un = t2_rows[0]["unpadded_s"]
base_pd = t2_rows[0]["padded_s"]
print("  Throughput scaling (each thread does ITERS_T2 steps; ideal time stays flat):")
for r in t2_rows:
    nt = r["threads"]
    print(f"    {nt} thr: unpadded aggregate speedup {nt * base_un / r['unpadded_s']:5.2f} | "
          f"padded aggregate speedup {nt * base_pd / r['padded_s']:5.2f} (ideal {nt})")
SPEEDUP_T2_MAX = t2_rows[-1]["padded_speedup"]
print(f"  Padded vs unpadded speedup at {t2_rows[-1]['threads']} threads: x{SPEEDUP_T2_MAX:.2f}")


# --- Control experiment: store provably kept in memory ----------------------
# LLVM is allowed to promote state[tid] into a register for the whole inner loop
# (loop-invariant address, no other memory traffic), which can hide false sharing.
# The variants below add an index offset read from a small int64 array `guard`
# (all zeros, so results are unchanged). Because guard may alias state, the
# compiler can no longer keep state[tid] in a register: every iteration does a
# real load + store to the shared cache line.
@njit(parallel=True)
def unpadded_state_mem_omp(iters, seed_val, guard):
    n_threads = get_num_threads()
    state = np.zeros(n_threads, dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for step in range(iters):
            x = (x * np.int64(6364136223846793005) + np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            state[tid + guard[step & 7]] ^= (x >> 17)
    return state


@njit(parallel=True)
def padded_state_mem_omp(iters, seed_val, pad_stride, guard):
    n_threads = get_num_threads()
    padded_state = np.zeros((n_threads, pad_stride), dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for step in range(iters):
            x = (x * np.int64(6364136223846793005) + np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            padded_state[tid, guard[step & 7]] ^= (x >> 17)
    return padded_state


guard_t2 = np.zeros(8, dtype=np.int64)
print("  Control (store forced to memory every iteration):")
t2_mem_rows = []
for nt in THREAD_SWEEP:
    set_num_threads(nt)
    unpadded_state_mem_omp(1000, STUDENT_ID, guard_t2)
    padded_state_mem_omp(1000, STUDENT_ID, PAD_STRIDE, guard_t2)
    t_un, s_un = wall(unpadded_state_mem_omp, ITERS_T2, STUDENT_ID, guard_t2, repeats=3)
    t_pd, s_pd = wall(padded_state_mem_omp, ITERS_T2, STUDENT_ID, PAD_STRIDE, guard_t2, repeats=3)
    assert np.array_equal(s_un, s_pd[:, 0]) and np.array_equal(s_un, t2_states[nt])
    t2_mem_rows.append({"threads": nt, "unpadded_s": t_un, "padded_s": t_pd, "padded_speedup": t_un / t_pd})
    print(f"    {nt} thr: unpadded {t_un:7.3f} s | padded {t_pd:7.3f} s | padded speedup x{t_un / t_pd:5.2f} | equal=OK")
SPEEDUP_T2_MEM_MAX = t2_mem_rows[-1]["padded_speedup"]
print(f"  Control padded vs unpadded speedup at {t2_mem_rows[-1]['threads']} threads: x{SPEEDUP_T2_MEM_MAX:.2f}")

state_t2 = t2_states[THREAD_SWEEP[-1]]
TELEMETRY["task2"] = {"rows": t2_rows, "speedup_at_max_threads": SPEEDUP_T2_MAX,
                      "control_store_in_memory_rows": t2_mem_rows,
                      "control_speedup_at_max_threads": SPEEDUP_T2_MEM_MAX,
                      "pad_bytes": PAD_STRIDE * 8}

DIAGNOSIS_T2 = (
    "In unpadded_state_omp the eight int64 slots state[0..7] occupy 64 contiguous bytes, i.e. one "
    "cache line. Under the MESI protocol a core must own a line in the Modified/Exclusive state before "
    "it can store to it, so every store by one thread sends an invalidation to the other cores and their "
    "copies drop to Invalid; their next store has to fetch the line back (a coherence miss) and invalidate "
    "everyone else. The threads never touch the same element, yet the line ping-pongs between L1 caches "
    "on every iteration, so wall-clock time grows with the thread count instead of staying flat. "
    f"padded_state_omp keeps each worker's slot padded_state[tid, 0] {PAD_STRIDE * 8} bytes apart "
    f"(PAD_STRIDE={PAD_STRIDE} int64), so each line stays Modified in one core's L1 and the stores are "
    "local hits; the result is bit-identical and only the coherence traffic is removed. Caveat: LLVM may "
    "promote state[tid] to a register for the whole loop, which hides the effect in the given baseline, so "
    "the *_mem_omp control pair forces a real store every iteration to expose the pure padding effect."
)

# =============================================================================
# TASK 3: Irregular Workload Skew & Dynamic Chunk-Stealing Scheduler
# =============================================================================
banner("TASK 3: Workload skew, static stragglers and a balanced scheduler")

work_units_t3 = np.array(
    [40 + ((r * 7919 + STUDENT_ID) % SKEW_MOD) ** 2 for r in range(ROWS_T3)], dtype=np.int64)
CHUNK_T3 = 16


@njit(inline="always")
def _row_score(r, wu):
    acc = 0.0
    x0 = 0.001 * (r + 1)
    for k in range(wu):
        x = x0 + 0.0001 * k
        acc += math.sin(x) * math.cos(x) + math.sqrt(abs(x) + 1.0)
    return acc


@njit(parallel=True)
def static_skew_omp(work_units):
    rows = work_units.shape[0]
    max_threads = get_num_threads()
    out = np.zeros(rows, dtype=np.float64)
    ops = np.zeros((max_threads, 8), dtype=np.int64)     # padded per-thread op counters
    for r in prange(rows):                                # default static contiguous blocks
        tid = get_thread_id()
        wu = work_units[r]
        out[r] = _row_score(r, wu)
        ops[tid, 0] += wu
    return out, ops[:, 0].copy()


def build_balanced_schedule(work_units, n_workers, chunk):
    """Deterministic cost-aware chunk schedule.

    1) Stride-interleaved permutation: rows are cut into chunks of `chunk` rows taken with stride
       n_chunks (row r -> chunk r % n_chunks), so every chunk mixes cheap and expensive rows.
    2) Longest-Processing-Time list scheduling: chunks are handed out heaviest-first, each to the
       worker whose queue currently has the least work - exactly what a dynamic chunk cursor does
       when all cores run at the same speed, but computed up front so it is reproducible and needs
       no atomics (Numba has no CPU atomic RMW).
    Returns a flat row list plus per-worker [start, end) offsets.
    """
    rows = work_units.shape[0]
    n_chunks = max(1, -(-rows // chunk))
    chunks = [np.arange(c, rows, n_chunks, dtype=np.int64) for c in range(n_chunks)]
    costs = np.array([int(work_units[c].sum()) for c in chunks], dtype=np.int64)
    order = np.argsort(-costs, kind="stable")
    loads = np.zeros(n_workers, dtype=np.int64)
    queues = [[] for _ in range(n_workers)]
    for c in order:
        w = int(np.argmin(loads))
        queues[w].append(chunks[c])
        loads[w] += costs[c]
    flat, offsets = [], [0]
    for q in queues:
        rows_w = np.concatenate(q) if q else np.zeros(0, dtype=np.int64)
        flat.append(rows_w)
        offsets.append(offsets[-1] + rows_w.shape[0])
    return np.concatenate(flat), np.array(offsets, dtype=np.int64)


@njit(parallel=True)
def balanced_skew_omp(work_units, sched_rows, sched_offsets):
    rows = work_units.shape[0]
    n_workers = sched_offsets.shape[0] - 1
    max_threads = get_num_threads()
    out = np.zeros(rows, dtype=np.float64)
    ops = np.zeros((max_threads, 8), dtype=np.int64)
    for w in prange(n_workers):                           # one queue per OpenMP worker
        tid = get_thread_id()
        for j in range(sched_offsets[w], sched_offsets[w + 1]):
            r = sched_rows[j]
            wu = work_units[r]
            out[r] = _row_score(r, wu)
            ops[tid, 0] += wu
    return out, ops[:, 0].copy()


def imbalance(ops):
    active = ops[ops > 0]
    return float(active.max() / active.min()), int(active.size)


t3_rows = []
for nt in THREAD_SWEEP:
    set_num_threads(nt)
    sched_rows, sched_off = build_balanced_schedule(work_units_t3, nt, CHUNK_T3)
    static_skew_omp(work_units_t3[:64])
    balanced_skew_omp(work_units_t3, sched_rows, sched_off)
    t_st, (out_static, ops_st) = wall(static_skew_omp, work_units_t3)
    t_bl, (out_balanced, ops_bl) = wall(balanced_skew_omp, work_units_t3, sched_rows, sched_off)
    lir_st, act_st = imbalance(ops_st)
    lir_bl, act_bl = imbalance(ops_bl)
    diff = float(np.max(np.abs(out_static - out_balanced)))
    assert diff < 1e-11, f"static vs balanced mismatch {diff}"
    assert int(ops_st.sum()) == int(work_units_t3.sum()) == int(ops_bl.sum())
    t3_rows.append({"threads": nt, "static_s": t_st, "balanced_s": t_bl,
                    "static_LIR": lir_st, "balanced_LIR": lir_bl,
                    "static_active": act_st, "balanced_active": act_bl, "max_abs_diff": diff,
                    "static_ops": ops_st.tolist(), "balanced_ops": ops_bl.tolist()})
    print(f"  {nt} thr: static {t_st * 1e3:8.1f} ms LIR {lir_st:6.3f}x ({act_st} active) | "
          f"balanced {t_bl * 1e3:8.1f} ms LIR {lir_bl:6.3f}x ({act_bl} active) | max|Δ|={diff:.1e}")

last = t3_rows[-1]
print(f"  static ops/thread   @ {last['threads']}: {last['static_ops']}")
print(f"  balanced ops/thread @ {last['threads']}: {last['balanced_ops']}")
assert last["balanced_LIR"] < 1.15, "Balanced LIR gate failed"
print(f"  Gate: balanced LIR {last['balanced_LIR']:.4f}x < 1.15x  -> PASS")
out_t3 = out_balanced
TELEMETRY["task3"] = {"chunk": CHUNK_T3, "total_ops": int(work_units_t3.sum()),
                      "work_units_min": int(work_units_t3.min()),
                      "work_units_max": int(work_units_t3.max()), "rows": t3_rows}

DIAGNOSIS_T3 = (
    "Each row costs 40 + ((r*7919 + ID) % SKEW_MOD)^2 inner steps, so row costs vary by about 30x. "
    "Numba's prange splits the rows statically into one contiguous block per thread with no knowledge of "
    "cost, so a block that holds more expensive rows becomes a straggler and all other threads idle at the "
    "implicit barrier (the r*7919 hash spreads costs fairly evenly, which is why the measured static op "
    "imbalance is modest, but nothing in the static schedule guarantees it). balanced_skew_omp uses a "
    "deterministic cost-aware chunk schedule instead: rows are stride-interleaved into chunks of 16 "
    "(row r goes to chunk r % n_chunks), then chunks are dealt heaviest-first to the worker with the least "
    "accumulated work (LPT list scheduling). That is what a shared chunk cursor achieves on equal-speed "
    "cores, but it is reproducible and needs no atomics, which Numba lacks on CPU. One prange iteration per "
    "worker drains its own queue, per-thread op counters are padded to 64 bytes, scores match the static "
    "kernel exactly, and the op-count imbalance stays far below the 1.15x gate. On the M2 the remaining "
    "wall-clock gap comes from the 4 slower efficiency cores, not from uneven work."
)

# =============================================================================
# TASK 4: Parallel Red-Black SOR Wavefront PDE Solver
# =============================================================================
banner("TASK 4: Parallel Red-Black SOR solver (600 sweeps)")

SWEEPS_T4 = 600


def init_grid(h, w):
    U = np.zeros((h, w), dtype=np.float64)
    U[0, :] = 100.0
    U[-1, :] = -50.0
    U[:, 0] = 25.0 * np.sin(np.linspace(0, np.pi, h))
    U[:, -1] = 75.0 * np.cos(np.linspace(0, np.pi / 2, h))
    return U


@njit(parallel=True)
def sor_red_black_step(U, omega, color, tmax):
    """One colour sweep. color 0 = Red ((r+c)%2==0), color 1 = Black.
    All neighbours of a cell have the other colour and are read-only during this sweep,
    so the rows can be updated in parallel without races. tmax[tid, 0] keeps a per-thread
    max |update| (padded to 64 B). Returns nothing; the implicit barrier at the end of the
    prange region separates the Red and Black sweeps."""
    h, w = U.shape
    for r in prange(1, h - 1):
        tid = get_thread_id()
        c0 = 1 + ((r + 1 + color) % 2)
        local = tmax[tid, 0]
        for c in range(c0, w - 1, 2):
            old = U[r, c]
            new = (1.0 - omega) * old + 0.25 * omega * (U[r - 1, c] + U[r + 1, c] + U[r, c - 1] + U[r, c + 1])
            U[r, c] = new
            d = abs(new - old)
            if d > local:
                local = d
        tmax[tid, 0] = local


@njit
def solve_pde_omp(U, omega, sweeps):
    max_threads = get_num_threads()
    tmax = np.zeros((max_threads, 8), dtype=np.float64)
    history = np.zeros(sweeps, dtype=np.float64)
    for it in range(sweeps):
        tmax[:, 0] = 0.0
        sor_red_black_step(U, omega, 0, tmax)   # Red sweep  (parallel region + barrier)
        sor_red_black_step(U, omega, 1, tmax)   # Black sweep (uses the new Red values)
        m = 0.0
        for t in range(max_threads):
            if tmax[t, 0] > m:
                m = tmax[t, 0]
        history[it] = m
    return history


def run_pde(nt):
    set_num_threads(nt)
    U = init_grid(GRID_H, GRID_W)
    hist = solve_pde_omp(U, OMEGA_SOR, SWEEPS_T4)
    return U, hist


set_num_threads(1)
solve_pde_omp(init_grid(GRID_H, GRID_W), OMEGA_SOR, 2)  # warm-up / JIT
t4_rows, grids, hists = [], {}, {}
for nt in THREAD_SWEEP:
    set_num_threads(nt)
    solve_pde_omp(init_grid(GRID_H, GRID_W), OMEGA_SOR, 2)
    t, (U, hist) = wall(run_pde, nt)
    grids[nt], hists[nt] = U, hist
    t4_rows.append({"threads": nt, "seconds": t})

t1_pde = t4_rows[0]["seconds"]
U_ref, hist_ref = grids[THREAD_SWEEP[0]], hists[THREAD_SWEEP[0]]
for row in t4_rows:
    nt = row["threads"]
    d = float(np.max(np.abs(grids[nt] - U_ref)))
    row["speedup"] = t1_pde / row["seconds"]
    row["efficiency"] = row["speedup"] / nt
    row["max_abs_diff_vs_1thr"] = d
    assert d < 1e-9, f"PDE mismatch at {nt} threads: {d}"
    assert np.array_equal(hists[nt], hist_ref)
    print(f"  {nt} thr: {row['seconds']:7.3f} s | speedup x{row['speedup']:5.2f} | "
          f"eff {100 * row['efficiency']:5.1f}% | max|ΔU| vs 1 thr = {d:.1e}")
print(f"  Residual (max |Δ| per Red-Black iteration): sweep 1 = {hist_ref[0]:.4e}, "
      f"sweep 100 = {hist_ref[99]:.4e}, sweep 300 = {hist_ref[299]:.4e}, sweep 600 = {hist_ref[-1]:.4e}")
assert hist_ref[-1] < hist_ref[0]
grid_t4 = grids[THREAD_SWEEP[-1]]
TELEMETRY["task4"] = {"sweeps": SWEEPS_T4, "rows": t4_rows,
                      "residual_first": float(hist_ref[0]), "residual_last": float(hist_ref[-1]),
                      "residual_every_50": [float(x) for x in hist_ref[49::50]]}

# Save full telemetry next to the script
TELEMETRY["diagnosis"] = {"T1": DIAGNOSIS_T1, "T2": DIAGNOSIS_T2, "T3": DIAGNOSIS_T3}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "telemetry_230103188.json"), "w") as f:
    json.dump(TELEMETRY, f, indent=2)

# =============================================================================
# FINAL SECTION: DETERMINISTIC VERIFICATION & TELEMETRY BUNDLE
# =============================================================================
set_num_threads(8 if (os.cpu_count() or 1) >= 8 else os.cpu_count())

for idx, diag in enumerate([DIAGNOSIS_T1, DIAGNOSIS_T2, DIAGNOSIS_T3], start=1):
    assert isinstance(diag, str) and len(diag.strip()) >= 80, f"Complete DIAGNOSIS_T{idx}!"

checksum_blob = (
    f"{STUDENT_ID}|"
    f"{int(np.sum(hist_t1))}|{float(np.sum(wsums_t1)):.4f}|"
    f"{int(np.bitwise_xor.reduce(state_t2))}|"
    f"{float(np.sum(out_t3)):.6f}|"
    f"{float(np.sum(grid_t4)):.6f}"
)
lab_digest = hashlib.sha256(checksum_blob.encode()).hexdigest()[:20].upper()

bundle = {
    "instructor": "Instructor - Sufyan bin Uzayr",
    "student_name": STUDENT_NAME,
    "student_id": STUDENT_ID,
    "omp_layer": nb.threading_layer(),
    "cpu_cores": os.cpu_count(),
    "verification_digest": lab_digest,
}
print("=== OPENMP PYTHON LAB VERIFICATION BUNDLE ===")
print(json.dumps(bundle, indent=2))
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "verification_bundle_230103188.json"), "w") as f:
    json.dump(bundle, f, indent=2)
