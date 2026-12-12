"""Per-file diagnostics printed after each `per-file` scan log.

Reports:
- GPU-feeding thread activity: CPU time, scheduling delays, preemptions,
  voluntary waits, page faults, and time spent waiting on the GPU.
- The dense host pool: reader seconds waiting for a buffer, buffers
  created, grown and reused.
- Reader backlog.
- Row counts before and after filtering, and surviving queries.
- Download, pruning, garbage collection, host memory, and GPU allocator counters.

Values are per-file deltas, except rss_gb, cuda_*_gb, and backlog_peak_mb,
which report current values.

All counters are read from the host without GPU synchronization.
NOVA_BF_LOG_THRESHOLDS optionally logs each search's running k-th score,
requiring a small device read per file.

Pruning counters are read through callbacks in `counter_sources`.
"""

from __future__ import annotations

import gc
import os
import time
from typing import Callable

# Run-counter entries that are settings or maxima, not running totals.
_NOT_COUNTERS = frozenset({"cutoff", "model_probe_worst"})


def plain_counters(d: dict) -> dict:
    """The running-total entries of a run-counter dict: plain Python numbers
    only. Settings, maxima, `peak_*` entries, nested dicts and device tensors
    are left out, so taking a snapshot never synchronises the GPU."""
    return {k: v for k, v in d.items()
            if type(v) in (int, float) and not k.startswith("peak_")
            and k not in _NOT_COUNTERS}


def counter_deltas(now: dict, prev: dict) -> str:
    """`k:v` pairs of the counters that moved since `prev`, comma-joined."""
    out = []
    for k in sorted(now):
        d = now[k] - prev.get(k, 0)
        if d:
            out.append(f"{k}:{d:.3f}" if isinstance(d, float) else f"{k}:{d}")
    return ",".join(out)


def thread_usage() -> dict:
    """The calling thread's resource counters so far: CPU seconds (user +
    system), involuntary and voluntary context switches, minor and major page
    faults, and seconds spent runnable but waiting for a CPU (`runq`, from
    schedstat; absent when the kernel does not provide it). Linux only; empty
    elsewhere."""
    try:
        import resource
        ru = resource.getrusage(resource.RUSAGE_THREAD)
    except (ImportError, AttributeError, OSError):
        return {}
    out = {"cpu": ru.ru_utime + ru.ru_stime, "preempt": ru.ru_nivcsw,
           "vcsw": ru.ru_nvcsw, "minflt": ru.ru_minflt, "majflt": ru.ru_majflt}
    try:
        with open("/proc/thread-self/schedstat") as fh:
            out["runq"] = int(fh.read().split()[1]) / 1e9
    except (OSError, ValueError, IndexError):
        pass
    return out


def rss_gb() -> float | None:
    """This process's resident memory in GB, None where /proc is missing."""
    try:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def cuda_memory(device) -> dict:
    """The caching allocator's counters for `device` (host-side, no sync):
    allocation retries (each one frees cached blocks and synchronises the
    device), reserved and allocated GB. Empty off CUDA."""
    if not str(device).startswith("cuda"):
        return {}
    try:
        import torch
        st = torch.cuda.memory_stats(device)
    except Exception:                       # noqa: BLE001 - logging only
        return {}
    return {"retries": st.get("num_alloc_retries", 0),
            "reserved_gb": st.get("reserved_bytes.all.current", 0) / 1e9,
            "allocated_gb": st.get("allocated_bytes.all.current", 0) / 1e9}


class GcPauses:
    """Counts and times full (generation 2) garbage collections, whichever
    thread runs them, while installed as a `gc.callbacks` entry. A full
    collection holds the GIL throughout, so it pauses every Python thread."""

    def __init__(self):
        self.n, self.secs, self._t0 = 0, 0.0, None

    def __call__(self, phase, info):
        if info.get("generation") != 2:
            return
        if phase == "start":
            self._t0 = time.perf_counter()
        elif self._t0 is not None:
            self.secs += time.perf_counter() - self._t0
            self.n += 1
            self._t0 = None

    def install(self) -> "GcPauses":
        gc.callbacks.append(self)
        return self

    def uninstall(self) -> None:
        if self in gc.callbacks:
            gc.callbacks.remove(self)


class FileStats:
    """Builds one `per-file-extra` line per file from snapshots taken at the
    previous file (or at construction).

    Construct it on the thread that will call `line` (the GPU-feeding thread),
    since the thread counters are that thread's own. `close` removes the GC
    hook; call it on every exit path."""

    def __init__(self, device, specs, fetch_counters: Callable[[], dict],
                 backlog_counters: Callable[[], dict],
                 counter_sources: dict[str, Callable[[], dict]],
                 log_thresholds: bool | None = None):
        self.device = device
        self.specs = specs
        self._fetch = fetch_counters
        self._backlog = backlog_counters
        self._sources = counter_sources
        self.log_thresholds = (bool(os.environ.get("NOVA_BF_LOG_THRESHOLDS"))
                               if log_thresholds is None else log_thresholds)
        self._gc = GcPauses().install()
        self._prev_usage = thread_usage()
        self._prev_fetch = plain_counters(self._fetch())
        self._prev_counters = {k: plain_counters(f()) for k, f in self._sources.items()}
        self._prev_cuda_retries = cuda_memory(device).get("retries", 0)
        self._prev_gc = (0, 0.0)

    def close(self) -> None:
        self._gc.uninstall()

    def line(self, gidx: int, ahead: int, rows_in: dict, rows_kept: dict,
             file_live: dict, spec_thr=None) -> str:
        """The fields after `per-file-extra ` for file `gidx`.

        `ahead`: files read and waiting behind this one when it was taken.
        `rows_in` / `rows_kept`: rows per vector type before / after the filter.
        `file_live`: filter -> superset of its queries live in this file (or
        None). `spec_thr`: the running k-th score keys per search, read only
        with thresholds on."""
        fields = [f"file={gidx}"]

        usage = thread_usage()
        if usage:
            du = {k: usage[k] - self._prev_usage.get(k, 0) for k in usage}
            fields += [f"cpu={du['cpu']:.2f}", f"preempt={du['preempt']}",
                       f"vcsw={du['vcsw']}", f"minflt={du['minflt']}",
                       f"majflt={du['majflt']}"]
            if "runq" in du:
                fields.append(f"runq={du['runq']:.3f}")
        self._prev_usage = usage

        fields.append(f"ahead={ahead}")
        fields.append("rows_in=" + ",".join(f"{k}:{v}" for k, v in sorted(rows_in.items())))
        fields.append("rows_kept=" + ",".join(f"{k}:{v}" for k, v in sorted(rows_kept.items())))
        live_q = [f"{s.name}:{len(file_live[s.filter])}" for s in self.specs
                  if s.filter is not None and file_live.get(s.filter) is not None]
        if live_q:
            fields.append("live_q=" + ",".join(live_q))

        fetch = plain_counters(self._fetch())
        moved = counter_deltas(fetch, self._prev_fetch)
        if moved:
            fields.append("fetch=" + moved)
        self._prev_fetch = fetch
        backlog = self._backlog().get("peak_backlog_bytes")
        if backlog is not None:
            fields.append(f"backlog_peak_mb={backlog / 2**20:.0f}")

        for name, source in self._sources.items():
            now = plain_counters(source())
            moved = counter_deltas(now, self._prev_counters.get(name, {}))
            if moved:
                fields.append(f"{name}={moved}")
            self._prev_counters[name] = now

        gc_n, gc_s = self._gc.n - self._prev_gc[0], self._gc.secs - self._prev_gc[1]
        self._prev_gc = (self._gc.n, self._gc.secs)
        fields += [f"gc2={gc_n}", f"gc2_ms={gc_s * 1e3:.1f}"]

        rss = rss_gb()
        if rss is not None:
            fields.append(f"rss_gb={rss:.1f}")
        cuda = cuda_memory(self.device)
        if cuda:
            fields += [f"cuda_retries={cuda['retries'] - self._prev_cuda_retries}",
                       f"cuda_reserved_gb={cuda['reserved_gb']:.1f}",
                       f"cuda_allocated_gb={cuda['allocated_gb']:.1f}"]
            self._prev_cuda_retries = cuda["retries"]

        if self.log_thresholds and spec_thr is not None:
            fields.append("thr=" + ",".join(self._thresholds(spec_thr)))
        return " ".join(fields)

    def _thresholds(self, spec_thr) -> list[str]:
        """`name:min/median/n` of each search's finite running k-th scores."""
        import torch

        from nova_bf.tiebreak import unpack_score

        out = []
        for m, s in enumerate(self.specs):
            v = unpack_score(spec_thr[m])
            v = v[torch.isfinite(v)]
            out.append(f"{s.name}:{v.min().item():.4f}/{v.median().item():.4f}/{v.numel()}"
                       if v.numel() else f"{s.name}:-/-/0")
        return out
