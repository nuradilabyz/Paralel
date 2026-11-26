# OpenMP Multithreading & Performance Engineering in Python — Practice class 26.11.2026

**Instructor:** Sufyan bin Uzayr  
**Student:** Abyz Nuradil — **ID:** 230103188  
**Verification digest:** `CBF1559CDDF3213BCD0D`

## Files

| File | What it is |
|---|---|
| `openmp_lab_230103188.py` | Full solution: Section 0 harness, Tasks 1–4, `DIAGNOSIS_T1..T3`, final verification block |
| `run_output_230103188.txt` | Complete console output of a clean top-to-bottom run |
| `verification_bundle_230103188.json` | The printed JSON verification bundle |
| `telemetry_230103188.json` | All timings / counters for 1, 2, 4, 8 OpenMP threads + diagnosis strings |

## Environment

- Apple M2 (4 performance + 4 efficiency cores), 8 logical cores, macOS, local run (no Colab)
- Python 3.13, NumPy, Numba 0.68.1, `NUMBA_THREADING_LAYER="omp"` (LLVM libomp), `nb.threading_layer() == "omp"`

Run: `python openmp_lab_230103188.py` (libomp must be loadable, e.g. `brew install libomp` and
`DYLD_LIBRARY_PATH=$(brew --prefix libomp)/lib` on macOS).

## Results (8 threads unless stated)

| Task | Kernel(s) | Result |
|---|---|---|
| 1 | `buggy_hist_omp` | 10 runs @ 8 thr: 19,478,254 lost counts in total (≈39 % of N per run), max bin discrepancy up to 54,687 |
| 1 | `safe_hist_omp` | `hist` and `w_sums` **bit-identical** at 1/2/4/8 threads, all workers active (`worker_hits` = 617,248 each @ 8 thr) |
| 2 | `unpadded_state_omp` vs `padded_state_omp` | equal element-wise at every thread count; padded speedup ×1.11 @ 8 thr |
| 2 | control pair (store forced to memory) | padded speedup ×1.27 @ 8 thr, ×1.35 @ 4 thr |
| 3 | `static_skew_omp` vs `balanced_skew_omp` | max \|Δ\| = 0.0; balanced Load Imbalance Ratio **1.0086×** < 1.15× |
| 4 | `sor_red_black_step` / `solve_pde_omp` | 600 sweeps, max \|ΔU\| vs 1 thread = 0.0; speedup ×1.65 (2 thr), ×2.23 (4 thr), ×1.65 (8 thr) |

## Notes on design choices

- **Task 1 — bit-identical floats.** Per-thread float partials change with the thread count (different
  grouping ⇒ different rounding), so plain thread-private float buffers cannot be bit-identical across
  1/2/4/8 threads. `safe_hist_omp` keeps the required `(max_threads, num_bins)` private rows and
  `worker_hits[tid]`, but accumulates weights as exact int64 fixed-point ticks (2³² per unit). Integer
  addition is associative, so the row-wise merge is bit-identical; the deviation from a plain float sum
  is 5.4·10⁻⁸.
- **Task 2 — register promotion.** LLVM can keep `state[tid]` in a register for the whole inner loop,
  which mostly hides false sharing in the given baseline (only ×1.11). The extra `*_mem_omp` pair reads
  an all-zero offset from a `guard` array so the store must hit memory each iteration; that exposes the
  coherence cost more clearly (×1.27–1.35). Results are identical in all four kernels. Apple M-series cores
  use 128-byte lines; `PAD_STRIDE = 32` int64 = 256 bytes covers that too.
- **Task 3 — scheduler.** Numba has no CPU atomics, so instead of a shared atomic cursor the balanced
  kernel uses a deterministic cost-aware schedule: stride-interleaved chunks of 16 rows, assigned
  heaviest-first to the least-loaded worker (LPT), one `prange` iteration per worker. With this ID the
  `r*7919` hash already spreads cost well, so the static kernel is also nearly balanced (1.006×);
  wall-clock at 8 threads is limited by the 4 slower efficiency cores, not by uneven work.
- **Task 4 — scaling.** Red-Black ordering makes the update independent of thread count, so the grid is
  bit-identical. The 384×608 grid is small (≈0.17 s for 600 sweeps on 1 thread), so 1,200 parallel
  regions' fork/join overhead and the efficiency cores limit scaling past 4 threads.
