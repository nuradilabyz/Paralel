"""Hash verifier, runtime auditor and ASCII Karp-Flatt table.

    python3 verify_lab.py | tee RESULTS.txt
"""
import argparse
import json
import os
import sys

FILES = ("task1", "task2", "task3", "task4")
REQUIRED = ("task", "variant", "p", "trial", "parent_pid", "worker_pids", "wall_ns",
            "parent_process_time_ns", "rusage", "digest_sha256", "workers")


def load(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logdir", default="logs")
    ap.add_argument("--min-total-seconds", type=float, default=7000.0)
    a = ap.parse_args()

    fails, passes, total = [], [], 0.0
    check = lambda ok, msg: (passes if ok else fails).append(("PASS " if ok else "FAIL ") + msg)
    digests = {}
    print("=" * 84)
    print("KARP-FLATT LAB - VERIFICATION REPORT")
    print("=" * 84)
    for name in FILES:
        path = os.path.join(a.logdir, f"{name}.jsonl")
        if not os.path.exists(path):
            check(False, f"{path} exists")
            continue
        recs = load(path)
        trials = [r for r in recs if r.get("type") == "trial"]
        check(all(all(k in r for k in REQUIRED) for r in trials),
              f"{name}: {len(trials)} trial records carry required telemetry")
        base = [r for r in trials if r["p"] == 1]
        check(bool(base), f"{name}: has p=1 baseline")
        if not base:
            continue
        bh = {r["digest_sha256"] for r in base}
        check(len(bh) == 1, f"{name}: p=1 baseline hashes are identical across trials")
        ref = base[0]["digest_sha256"]
        digests[name] = ref
        bad = [r for r in trials if r["digest_sha256"] != ref]
        check(not bad, f"{name}: every multi-worker output hash matches the p=1 baseline"
                       + (f" ({len(bad)} mismatches)" if bad else ""))
        t1 = sum(r["wall_ns"] for r in base) / len(base) / 1e9
        total += sum(r["wall_ns"] for r in trials) / 1e9
        cal = next((r for r in recs if r.get("type") == "calibration"), {})
        info = {k: v for k, v in cal.items() if k not in ("type", "task", "host")}
        print(f"\n{name.upper()}  T1 = {t1:.2f} s   calibration: "
              + ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
                          for k, v in sorted(info.items())))
        groups = {}
        for r in trials:
            groups.setdefault((r["variant"], r["p"]), []).append(r["wall_ns"] / 1e9)
        rows = []
        for (variant, p), ts in sorted(groups.items(), key=lambda kv: (kv[0][1] != 1, kv[0][0], kv[0][1])):
            tp = sum(ts) / len(ts)
            s = t1 / tp
            e = s / p
            kf = (p * tp - t1) / (t1 * (p - 1)) if p > 1 else None
            rows.append((variant, str(p), str(len(ts)), f"{t1:.2f}", f"{tp:.2f}", f"{s:.3f}",
                         f"{e:.3f}", "-" if kf is None else f"{kf:.4f}"))
        head = ("variant", "p", "runs", "T1 [s]", "Tp [s]", "S(p)", "E(p)", "e(p)")
        w = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(head)]
        sep = "+" + "+".join("-" * (x + 2) for x in w) + "+"
        fmt = lambda c: "| " + " | ".join(v.rjust(x) for v, x in zip(c, w)) + " |"
        print("\n".join([sep, fmt(head), sep, *map(fmt, rows), sep]))
    if "task2" in digests and "task3" in digests:
        same = digests["task2"] == digests["task3"]
        check(same, "task3 SharedMemory grid hash == task2 Pool.map grid hash (bit-for-bit)")
        print(f"\nTask2 vs Task3 final grid: {digests['task2'][:16]} / {digests['task3'][:16]} "
              f"{'MATCH' if same else 'MISMATCH'}")
    print(f"\nTotal recorded wall-clock across all trials: {total:.1f} s ({total / 60:.1f} min)")
    check(total >= a.min_total_seconds, f"total trial time {total:.0f}s >= {a.min_total_seconds:.0f}s")
    print("\nChecks")
    for line in passes + fails:
        print("  " + line)
    print("\n" + "=" * 84)
    print("ALL CHECKS PASSED" if not fails else f"{len(fails)} CHECK(S) FAILED")
    print("=" * 84)
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
