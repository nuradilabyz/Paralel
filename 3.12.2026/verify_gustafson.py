"""Hash auditor, 95-minute runtime gate and ASCII summary for the lab.

    python3 verify_gustafson.py | tee RESULTS.txt
"""
import argparse
import json
import math
import os
import sys

TASKS = {
    "task1": {"file": "task1.jsonl", "title": "Task 1  Monte Carlo path integral (embarrassingly parallel)",
              "trials": 3},
    "task2": {"file": "task2.jsonl", "title": "Task 2  Memory bandwidth / L3-DRAM contention",
              "trials": 2},
    "task3": {"file": "task3.jsonl", "title": "Task 3  Parallel extraction + serial merge",
              "trials": 2},
    "task4": {"file": "task4.jsonl", "title": "Task 4  N-body N(p)=sqrt(p)*N1, ipc vs shm",
              "trials": 1},
}
PROCS = (1, 2, 4, 8)
REQUIRED = ("task", "variant", "trial", "p", "work_units", "w1", "work_ratio",
            "parent_pid", "worker_pids", "t_setup_s", "t_parallel_s", "t_reduce_s",
            "t_total_s", "t_setup_ns", "t_parallel_ns", "t_reduce_ns",
            "rusage_parent", "rusage_children", "worker_rusage", "digest_sha256", "host")


class Audit:
    def __init__(self):
        self.failures, self.notes = [], []

    def check(self, ok, msg):
        (self.notes if ok else self.failures).append(("PASS " if ok else "FAIL ") + msg)
        return ok


def load(path, audit):
    recs = []
    if not audit.check(os.path.exists(path), f"{path} exists"):
        return recs
    with open(path, encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError as e:
                audit.check(False, f"{path}:{ln} is not valid JSON ({e})")
    return recs


def validate(name, recs, audit):
    cal = [r for r in recs if r.get("type") == "calibration"]
    trials = [r for r in recs if r.get("type") == "trial"]
    audit.check(len(cal) == 1, f"{name}: one calibration record ({len(cal)} found)")
    bad = [r for r in trials if any(k not in r for k in REQUIRED)]
    audit.check(not bad, f"{name}: all {len(trials)} trial records carry required telemetry")
    for r in trials:
        p = r.get("p")
        pids = r.get("worker_pids") or []
        if len(set(pids)) != p or r.get("parent_pid") in pids:
            audit.check(False, f"{name} p={p} trial={r.get('trial')} {r.get('variant')}: "
                               f"expected {p} distinct worker PIDs != parent PID, got {pids}")
        phases = r["t_setup_s"] + r["t_parallel_s"] + r["t_reduce_s"]
        if not math.isclose(phases, r["t_total_s"], rel_tol=1e-6):
            audit.check(False, f"{name} p={p}: phase timings do not sum to Tp")
        if len(r.get("digest_sha256", "")) != 64:
            audit.check(False, f"{name} p={p}: missing SHA-256 digest")
    variants = sorted({r["variant"] for r in trials})
    for v in variants:
        for p in PROCS:
            n = sum(1 for r in trials if r["variant"] == v and r["p"] == p)
            audit.check(n >= TASKS[name]["trials"],
                        f"{name}/{v}: p={p} has {n} trial(s) (need {TASKS[name]['trials']})")
    return trials


def summarise(trials):
    rows = []
    for v in sorted({r["variant"] for r in trials}):
        sub = [r for r in trials if r["variant"] == v]
        base = [r["t_total_s"] for r in sub if r["p"] == 1]
        t1 = sum(base) / len(base) if base else None
        for p in sorted({r["p"] for r in sub}):
            g = [r for r in sub if r["p"] == p]
            tp = sum(r["t_total_s"] for r in g) / len(g)
            alpha = sum((r["t_setup_s"] + r["t_reduce_s"]) / r["t_total_s"] for r in g) / len(g)
            ratio = sum(r["work_ratio"] for r in g) / len(g)
            rows.append({"variant": v, "p": p, "ratio": ratio, "tp": tp, "alpha": alpha,
                         "e_weak": (t1 / tp) if t1 else float("nan"),
                         "s_scaled": p - alpha * (p - 1), "n": len(g),
                         "sd": (math.sqrt(sum((r["t_total_s"] - tp) ** 2 for r in g) / (len(g) - 1))
                                if len(g) > 1 else 0.0)})
    return rows


def table(rows):
    head = ("variant", "p", "W(p)/W1", "Tp mean [s]", "+/- sd", "alpha_p", "E_weak", "S_scaled", "runs")
    body = [(r["variant"], str(r["p"]), f"{r['ratio']:.3f}", f"{r['tp']:.2f}", f"{r['sd']:.2f}",
             f"{r['alpha']:.5f}", f"{r['e_weak']:.4f}", f"{r['s_scaled']:.4f}", str(r["n"]))
            for r in rows]
    widths = [max(len(h), *(len(b[i]) for b in body)) if body else len(h)
              for i, h in enumerate(head)]
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    fmt = lambda cells: "| " + " | ".join(c.rjust(w) for c, w in zip(cells, widths)) + " |"
    return "\n".join([sep, fmt(head), sep, *(fmt(b) for b in body), sep])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logdir", default="logs")
    ap.add_argument("--min-total-seconds", type=float, default=5700.0)
    a = ap.parse_args()

    audit = Audit()
    all_trials, host = [], None
    print("=" * 78)
    print("GUSTAFSON WEAK-SCALING LAB - VERIFICATION REPORT")
    print("=" * 78)
    for name, meta in TASKS.items():
        recs = load(os.path.join(a.logdir, meta["file"]), audit)
        trials = validate(name, recs, audit) if recs else []
        all_trials += trials
        cal = next((r for r in recs if r.get("type") == "calibration"), None)
        host = host or (cal or {}).get("host")
        print(f"\n{meta['title']}")
        if cal:
            keys = [k for k in ("n1", "m1", "k1", "target_s", "calibration_s", "capped_by_ram")
                    if k in cal]
            print("  calibration: " + ", ".join(f"{k}={cal[k]:.2f}" if isinstance(cal[k], float)
                                                else f"{k}={cal[k]}" for k in keys))
        if trials:
            print(table(summarise(trials)))
        if name == "task1" and trials:
            last = trials[-1]
            print(f"  estimate={last['estimate']:.6f} +/- {last['stderr']:.6f}, "
                  f"exact 1/sqrt(cosh 1)={last['exact']:.6f}")
        if name == "task4" and trials:
            for p in PROCS:
                d = {r["variant"]: r["digest_sha256"] for r in trials if r["p"] == p}
                if {"ipc", "shm"} <= set(d):
                    ok = d["ipc"] == d["shm"]
                    audit.check(ok, f"task4 p={p}: ipc and shm final-state hashes identical")
                    print(f"  p={p}: ipc {d['ipc'][:16]}  shm {d['shm'][:16]}  "
                          f"{'MATCH' if ok else 'MISMATCH'}")
                else:
                    audit.check(False, f"task4 p={p}: both ipc and shm runs present")

    total = sum(r["t_total_s"] for r in all_trials)
    print("\nRuntime gate")
    print(f"  cumulative recorded trial execution: {total:.1f} s ({total / 60:.1f} min)")
    audit.check(total >= a.min_total_seconds,
                f"cumulative trial time {total:.0f}s >= {a.min_total_seconds:.0f}s")
    if host:
        print(f"\nHost: {host.get('hostname')} | user {host.get('user')} | {host.get('platform')} | "
              f"Python {host.get('python')} | {host.get('cpu_count')} logical CPUs")

    print("\nChecks")
    for line in audit.notes + audit.failures:
        print("  " + line)
    verdict = "ALL CHECKS PASSED" if not audit.failures else f"{len(audit.failures)} CHECK(S) FAILED"
    print("\n" + "=" * 78 + f"\n{verdict}\n" + "=" * 78)
    sys.exit(0 if not audit.failures else 1)


if __name__ == "__main__":
    main()
