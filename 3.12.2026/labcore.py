"""Shared helpers for the Gustafson weak-scaling lab (standard library only).

Telemetry, deterministic machine-bound seeding, Gustafson metrics and
JSONL logging used by task1..task4.
"""
import getpass
import hashlib
import json
import os
import platform
import sys
import time

try:
    import resource  # POSIX only (Linux / macOS)
except ImportError:  # pragma: no cover - Windows
    resource = None

PROCS_DEFAULT = (1, 2, 4, 8)


# ---------------------------------------------------------------- identity
def machine_identity():
    try:
        node = os.uname().nodename
    except AttributeError:
        node = platform.node()
    try:
        login = os.getlogin()
    except OSError:  # no controlling terminal (cron, IDE runners, ...)
        login = getpass.getuser()
    return node, login


def worker_seed(worker_id):
    """Seed bound to this machine and user, as required by the lab."""
    node, login = machine_identity()
    return hashlib.sha256(f"{node}:{login}:{worker_id}".encode()).hexdigest()


# --------------------------------------------------------------- telemetry
def _maxrss_kb(raw):
    # Linux reports kilobytes, macOS reports bytes.
    return raw // 1024 if sys.platform == "darwin" else raw


def rusage(who="self"):
    if resource is None:
        return None
    flag = resource.RUSAGE_SELF if who == "self" else resource.RUSAGE_CHILDREN
    r = resource.getrusage(flag)
    return {
        "utime_s": r.ru_utime,
        "stime_s": r.ru_stime,
        "maxrss_kb": _maxrss_kb(r.ru_maxrss),
        "nvcsw": r.ru_nvcsw,
        "nivcsw": r.ru_nivcsw,
    }


def rusage_delta(before, after):
    if before is None or after is None:
        return None
    out = {k: after[k] - before[k] for k in ("utime_s", "stime_s", "nvcsw", "nivcsw")}
    out["maxrss_kb"] = after["maxrss_kb"]  # peak, not a counter
    return out


def now_ns():
    return time.perf_counter_ns()


def ns_to_s(ns):
    return ns / 1e9


def host_info():
    node, login = machine_identity()
    return {
        "hostname": node,
        "user": login,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }


def total_ram_bytes():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


# ----------------------------------------------------------------- metrics
def gustafson_metrics(p, t_setup, t_reduce, t_total, t1_ref):
    alpha = (t_setup + t_reduce) / t_total if t_total > 0 else 0.0
    e_weak = (t1_ref / t_total) if (t1_ref and t_total > 0) else None
    s_scaled = p - alpha * (p - 1)
    return alpha, e_weak, s_scaled


# ----------------------------------------------------------------- logging
class JsonlLog:
    """Truncates the task log on open, appends + fsyncs one record per line."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.path = path
        self.fh = open(path, "w", encoding="utf-8")

    def write(self, record):
        record.setdefault("timestamp_unix", time.time())
        self.fh.write(json.dumps(record, sort_keys=True) + "\n")
        self.fh.flush()
        os.fsync(self.fh.fileno())

    def close(self):
        self.fh.close()


class T1Tracker:
    """Mean p=1 wall time per variant: the T1(W1) reference for E_weak."""

    def __init__(self):
        self.samples = {}

    def add(self, variant, p, t_total):
        if p == 1:
            self.samples.setdefault(variant, []).append(t_total)

    def ref(self, variant):
        s = self.samples.get(variant)
        return sum(s) / len(s) if s else None


def parse_procs(text):
    return tuple(int(x) for x in text.split(",") if x.strip())


def trial_record(task, variant, trial, p, work_units, w1, t_setup_ns, t_par_ns,
                 t_red_ns, worker_pids, ru_parent, ru_children, worker_rusage,
                 digest, extra=None):
    t_setup, t_par, t_red = ns_to_s(t_setup_ns), ns_to_s(t_par_ns), ns_to_s(t_red_ns)
    t_total = t_setup + t_par + t_red
    rec = {
        "type": "trial",
        "task": task,
        "variant": variant,
        "trial": trial,
        "p": p,
        "work_units": work_units,
        "w1": w1,
        "work_ratio": work_units / w1,
        "parent_pid": os.getpid(),
        "worker_pids": worker_pids,
        "t_setup_s": t_setup,
        "t_parallel_s": t_par,
        "t_reduce_s": t_red,
        "t_total_s": t_total,
        "t_setup_ns": t_setup_ns,
        "t_parallel_ns": t_par_ns,
        "t_reduce_ns": t_red_ns,
        "rusage_parent": ru_parent,
        "rusage_children": ru_children,
        "worker_rusage": worker_rusage,
        "digest_sha256": digest,
        "host": host_info(),
    }
    if extra:
        rec.update(extra)
    return rec


def finalize(rec, tracker):
    """Attach alpha_p, E_weak and S_scaled using the running p=1 reference."""
    tracker.add(rec["variant"], rec["p"], rec["t_total_s"])
    rec["t1_ref_s"] = tracker.ref(rec["variant"])
    rec["alpha_p"], rec["e_weak"], rec["s_scaled"] = gustafson_metrics(
        rec["p"], rec["t_setup_s"], rec["t_reduce_s"], rec["t_total_s"], rec["t1_ref_s"])
    return rec


def print_trial(rec):
    e = rec["e_weak"]
    print(
        f"[{rec['task']}/{rec['variant']}] p={rec['p']} trial={rec['trial']} "
        f"Tp={rec['t_total_s']:.2f}s (setup {rec['t_setup_s']:.2f} | par "
        f"{rec['t_parallel_s']:.2f} | reduce {rec['t_reduce_s']:.2f}) "
        f"alpha={rec['alpha_p']:.4f} E_weak={'n/a' if e is None else f'{e:.3f}'} "
        f"S_scaled={rec['s_scaled']:.3f} sha={rec['digest_sha256'][:12]}",
        flush=True,
    )


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()
