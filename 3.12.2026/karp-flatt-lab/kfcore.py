"""Shared helpers for the Karp-Flatt lab (standard library only)."""
import getpass
import hashlib
import json
import os
import platform
import sys
import time

try:
    import resource
except ImportError:  # pragma: no cover
    resource = None


def machine_seed(extra=""):
    try:
        node = os.uname().nodename
    except AttributeError:
        node = platform.node()
    try:
        login = os.getlogin()
    except OSError:
        login = getpass.getuser()
    base = hashlib.sha256(f"{node}:{login}".encode()).hexdigest()
    return hashlib.sha256(f"{base}:{extra}".encode()).hexdigest() if extra else base


def rusage():
    if resource is None:
        return None
    r = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {"self_utime_s": r.ru_utime, "self_stime_s": r.ru_stime,
            "self_nvcsw": r.ru_nvcsw, "self_nivcsw": r.ru_nivcsw,
            "children_utime_s": c.ru_utime, "children_stime_s": c.ru_stime,
            "children_nvcsw": c.ru_nvcsw, "children_nivcsw": c.ru_nivcsw}


def delta(a, b):
    if a is None or b is None:
        return None
    return {k: b[k] - a[k] for k in a}


def worker_stats():
    """Per-worker telemetry returned from inside a worker (process or thread)."""
    r = resource.getrusage(resource.RUSAGE_SELF) if resource else None
    return {"pid": os.getpid(), "process_time_ns": time.process_time_ns(),
            "nvcsw": r.ru_nvcsw if r else None, "nivcsw": r.ru_nivcsw if r else None}


def host_info():
    return {"hostname": platform.node(), "platform": platform.platform(),
            "machine": platform.machine(), "python": platform.python_version(),
            "cpu_count": os.cpu_count()}


class Timer:
    def __enter__(self):
        self.ru0 = rusage()
        self.w0 = time.perf_counter_ns()
        self.c0 = time.process_time_ns()
        return self

    def __exit__(self, *exc):
        self.wall_ns = time.perf_counter_ns() - self.w0
        self.cpu_ns = time.process_time_ns() - self.c0
        self.ru = delta(self.ru0, rusage())
        return False


def karp_flatt(p, t1, tp):
    s = t1 / tp
    e = s / p
    kf = ((p * tp - t1) / (t1 * (p - 1))) if p > 1 else None
    return s, e, kf


class Log:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.fh = open(path, "w", encoding="utf-8")
        self.t1 = {}

    def calibration(self, task, **kw):
        self._write({"type": "calibration", "task": task, "host": host_info(), **kw})

    def trial(self, task, variant, p, trial, timer, worker_pids, workers, digest,
              baseline_key=None, **extra):
        tp = timer.wall_ns / 1e9
        key = baseline_key or variant
        if p == 1:
            self.t1.setdefault(key, []).append(tp)
        t1s = self.t1.get(key)
        t1 = sum(t1s) / len(t1s) if t1s else None
        s, e, kf = karp_flatt(p, t1, tp) if t1 else (None, None, None)
        rec = {"type": "trial", "task": task, "variant": variant, "baseline": key,
               "p": p, "trial": trial, "parent_pid": os.getpid(),
               "worker_pids": worker_pids, "workers": workers,
               "wall_ns": timer.wall_ns, "wall_s": tp, "parent_process_time_ns": timer.cpu_ns,
               "rusage": timer.ru, "digest_sha256": digest, "t1_s": t1,
               "speedup": s, "efficiency": e, "karp_flatt_e": kf,
               "timestamp_unix": time.time(), **extra}
        self._write(rec)
        print(f"[{task}/{variant}] p={p} trial={trial} Tp={tp:.2f}s "
              f"S={'-' if s is None else f'{s:.3f}'} E={'-' if e is None else f'{e:.3f}'} "
              f"e={'-' if kf is None else f'{kf:.4f}'} sha={digest[:12]}", flush=True)
        return rec

    def _write(self, rec):
        self.fh.write(json.dumps(rec, sort_keys=True) + "\n")
        self.fh.flush()
        os.fsync(self.fh.fileno())

    def close(self):
        self.fh.close()


def chunks(n, p):
    b = [n * i // p for i in range(p + 1)]
    return [(b[i], b[i + 1]) for i in range(p)]


def sha_ints(values):
    h = hashlib.sha256()
    for v in values:
        h.update(v.to_bytes(64, "little"))
    return h.hexdigest()


def calibrate(fn, target_s, start, grow=2, min_pilot=1.5, cap=10**9):
    """Find a workload size whose run time ~ target_s, assuming linear cost."""
    n = start
    while True:
        t0 = time.perf_counter()
        fn(n)
        dt = time.perf_counter() - t0
        if dt >= min_pilot or n >= cap:
            break
        n *= grow
    return max(1, int(n * target_s / dt)), n, dt


def stdout_ok():
    sys.stdout.flush()
