#!/usr/bin/env python3
"""io_tune: benchmark corpus I/O independently of GPU search.

Run on the benchmark node before timed experiments (`bench tune` does this
automatically):

    python -m bench.data.io_tune s3://bucket/corpus/ --column embedding --recursive \\
        --max-files 200 --out tune/
    python -m bench.data.io_tune --config my-nova-bf.yaml --max-files 200 --out tune/

`--config` loads corpus paths, column names, modality, and I/O settings from
a nova-bf config. Configured settings are included in the sweep; CLI flags
take precedence. Auxiliary column sizes are obtained from Parquet footers.

Measurements (settings run in seeded random order):

1. Network ceiling:
   Download whole objects using concurrent ranged GETs and reusable buffers
   without decoding. Memory usage is approximately 2 * GETs * part size.
   The highest median steady-state throughput defines the ceiling.
   Skip with `--no-floor`.

2. Harness reader sweep:
   Measure the ParquetSource pipeline, including downloads, decoding, and
   shared-memory buffering. Sweep prefetch, readers, GET concurrency,
   part size, and explicit `--point` settings. Each setting receives a
   warm-up followed by `--passes` timed passes.

3. nova-bf comparison:
   Measure nova-bf's actual corpus reader at the recommended setting,
   or every setting with `--novabf-points all`. Repeat the harness
   measurements at each compared setting, releasing its resources before
   starting nova-bf. Compare against these paired measurements.

4. Recommendation:
   Select the least resource-intensive setting (files in flight, GETs,
   readers, then part size) meeting the throughput target:

   - With GPU rate: GPU rate * (1 + headroom).
   - Otherwise: (1 - within) * min(network ceiling, best pipeline median).

   Report settings within their measured variability of the target as
   close calls. Single-pass screens use `--close-band` instead.
   Refine close calls with at least three passes.

Memory containment:
   Each reader setting runs in a separate, memory-capped cgroup when
   available. OOM settings are recorded without interrupting the sweep.
   Without cgroup support, estimated memory usage determines whether
   a setting can run.

Outputs (`--out`):
    floor.csv         Network ceiling measurements.
    sweep.csv         Per-pass harness, paired harness, and nova-bf results.
    *_receipts.jsonl  File receipts, NIC samples, and object timings.
    summary.json      Measurements and recommendation.
    summary.txt       Human-readable summary.
    novabf_*.log      nova-bf reader logs.

Equivalent I/O settings (R readers, W slots per reader, C GETs, M MiB):

    Harness:
        --workers R --prefetch W*R --range-concurrency C
        --range-scope total --range-mib M --read-mode native

    Experiment:
        io: {files_in_flight: R, window_per_reader: W, gets: C, part_mib: M}

    nova-bf:
        io_workers: R
        rust_fetch_concurrency: C
        rust_fetch_part_mib: M
        rust_fetch_dense: true      (dense)
        rust_fetch_sparse: true     (sparse)
        rust_fetch_columns: true    (multivector)
        rust_fetch_multivector: true   (multivector; false pairs with the harness run
                                        under NOVA_BF_RUST_FETCH_MULTIVECTOR=0)

Harness prefetch must be divisible by the reader count. nova-bf uses
a window of 2 * io_workers regardless of harness prefetch.

Read-ahead and column overlap:
   Both readers honor NOVA_BF_IO_READ_AHEAD and NOVA_BF_RUST_FETCH_OVERLAP.
   Read-ahead doubles the reader count without increasing concurrent
   downloads, expanding the harness window to max(prefetch, 2 * downloads).
   Equivalent resolved settings are collapsed. Paired comparisons require
   matching effective reader settings.

   With multivector this includes the native multivector decoder: the
   harness readers take it from NOVA_BF_RUST_FETCH_MULTIVECTOR (unset:
   on), nova-bf from the same variable over its
   params.rust_fetch_multivector, so a config that turns it off needs the
   variable set for the harness too, or the pair is refused.

Steady-state throughput:
   Exclude the first and last k file receipts to avoid pipeline fill and
   drain, where k is the number of files held by the reader pipeline.
   Measure throughput using the bytes received within this window and
   the mean receipt times of its first and last k files.

   Require N >= (2 + W) * k files, where W is `--steady-min-waves`
   (default 3). Settings without a valid steady window are recorded but
   excluded from rankings and comparisons. Whole-pass measurements are
   retained separately.

   Check steady-state throughput against NIC receive counters. Flag
   discrepancies exceeding NIC_TOLERANCE and exclude settings exceeding
   NIC_MARGIN. Apply the same estimator to all three measurement paths.

Reader equivalence:
   The harness uses separate reader processes, while nova-bf uses threads
   sharing one rust_fetch Client. Each harness client receives at least
   the resources available to an individual nova-bf reader.

Confirm recommended settings with actual search runs. GPU computation,
host-to-device transfers, and result merging are not measured.
"""

from __future__ import annotations

import argparse
import csv
import glob
import itertools
import json
import os
import pickle
import queue
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

if not __package__:  # run as a plain script: put the repo root on sys.path so `bench` imports
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from bench.data import contain
from bench.data import sources
from bench.data.formats import multivector as multivec
from bench.data.formats import sparse
from bench.data.sources import ParquetSource, list_parquet, native_import, native_url, read_footer

# Measure each modality's actual harness read path, from download through
# decoding into the shared-memory ring. The consumer discards each file.
#   dense: rust_fetch decodes directly into an (n, d) array.
#   sparse: rust_fetch decodes directly into SparseCodec's packed CSR block.
#   multivector: rust_fetch downloads, PyArrow decodes, and MultiVectorCodec
#     packs ragged document vectors.
# Query-vocabulary projection is excluded from both harness and nova-bf timings.
CODECS = {"dense": None, "sparse": sparse.CODEC, "multivector": multivec.CODEC}
# the nova-bf rust_fetch switch each modality's read goes through (its resolved value must be on)
NOVABF_NATIVE_KEY = {"dense": "dense", "sparse": "sparse", "multivector": "columns"}

LINE_RATE_GBPS = {"g5.8xlarge": 3.125, "g5.16xlarge": 3.125, "g5.12xlarge": 5.0,
                  "g5.24xlarge": 6.25, "g5.48xlarge": 12.5, "g5.xlarge": 1.25,
                  "g5.2xlarge": 1.25, "g5.4xlarge": 3.125}  # "up to"/sustained NIC GB/s
DEFAULT_NODE = "g5.8xlarge"   # the paper node: its line rate when this host's is unknown


# ---------------------------------------------------------------- helpers
def default_iface():
    """Name of the NIC that carries the default route, or None."""
    try:
        for line in open("/proc/net/route").read().splitlines()[1:]:
            f = line.split()
            if f[1] == "00000000":
                return f[0]
    except OSError:
        pass
    return None


def nic_rx(iface):
    """Bytes received so far on `iface` (0 when unknown)."""
    if not iface:
        return 0
    try:
        for line in open("/proc/net/dev").read().splitlines()[2:]:
            name, rest = line.split(":", 1)
            if name.strip() == iface:
                return int(rest.split()[0])
    except OSError:
        pass
    return 0


def mem_used_gb():
    """(used, total) system memory in GB, used = MemTotal - MemAvailable.

    Counts every process, the shared-memory ring and unreclaimable page cache.
    Returns (None, None) when /proc/meminfo cannot be read."""
    try:
        m = {}
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            m[k] = int(v.split()[0])
        return (m["MemTotal"] - m["MemAvailable"]) / 2**20, m["MemTotal"] / 2**20
    except (OSError, KeyError, ValueError):
        return None, None


class MemPeak:
    """Peak of mem_used_gb() while the block runs (sampled every `dt` s)."""

    def __init__(self, dt=0.1):
        self.dt, self.peak, self._stop = dt, None, threading.Event()

    def _run(self):
        while not self._stop.is_set():
            u, _ = mem_used_gb()
            if u is not None:
                self.peak = u if self.peak is None else max(self.peak, u)
            self._stop.wait(self.dt)

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def instance_type():
    """EC2 instance type via IMDSv2, or None off EC2 (0.5 s timeout)."""
    import urllib.request
    try:
        tok = urllib.request.urlopen(urllib.request.Request(
            "http://169.254.169.254/latest/api/token", method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"}), timeout=0.5).read().decode()
        return urllib.request.urlopen(urllib.request.Request(
            "http://169.254.169.254/latest/meta-data/instance-type",
            headers={"X-aws-ec2-metadata-token": tok}), timeout=0.5).read().decode()
    except Exception:
        return None


def gpu_rate_from(path):
    """GB/s of column bytes the compute side consumed in a finished run: the rate the reader
    has to keep up with.

    Harness CSV: median of bytes / (engine_call_s + merge_s) over timed (warmup=0) rows.
    nova-bf log: gb / compute_stage_s of the last bf-bench line. That is the scan thread's
    wall time in its compute stage, host-side work in that stage included, not GPU-busy
    time, so it can read lower than what the GPU alone could take. Older logs call the
    field gpu_s; both are read."""
    txt = open(path, errors="replace").read()
    if path.endswith(".csv"):
        rates = []
        for r in csv.DictReader(open(path)):
            if str(r.get("warmup")) not in ("0", "False", "false"):
                continue
            try:
                b, e = float(r["bytes"]), float(r["engine_call_s"]) + float(r.get("merge_s") or 0)
            except (KeyError, TypeError, ValueError):
                continue
            if e > 0:
                rates.append(b / e / 1e9)
        if not rates:
            raise SystemExit(f"--gpu-rate-from {path}: no timed rows with bytes / engine_call_s")
        return statistics.median(rates)
    ms = list(re.finditer(r"bf-bench .*?gb=([\d.]+) .*?(?:compute_stage_s|gpu_s)=([\d.]+)", txt))
    if not ms:
        raise SystemExit(f"--gpu-rate-from {path}: not a harness CSV and no bf-bench line")
    gb, gpu = map(float, ms[-1].groups())
    return gb / gpu


def from_nova_bf_config(path):
    """What io_tune needs from a nova-bf YAML.

    Uses nova-bf's own loader so ${VAR} expansion and validation match a real run."""
    from nova_bf.config import load_config  # needs nova-bf importable
    cfg = load_config(path)
    c, p = cfg.corpus, cfg.params
    side = set()
    if c.id_column:
        side.add(c.id_column)
    for spec in cfg.searches:
        f = spec.filter
        if f is not None:
            for cond in (*f.must, *f.should, *f.must_not):
                side.add(cond.field)
    kinds = sorted({spec.vector_type for spec in cfg.searches})
    modality = kinds[0] if len(kinds) == 1 else "dense"
    column = {"dense": c.dense_column, "sparse": c.sparse_column,
              "multivector": c.multivector_column}[modality]
    return {"corpus": c.path, "column": column, "modality": modality, "include": c.include,
            "exclude": c.exclude, "side_columns": sorted(side), "vector_types": kinds,
            "io_workers": p.io_workers, "conc": p.rust_fetch_concurrency,
            "part_mib": p.rust_fetch_part_mib, "rust_fetch_dense": p.rust_fetch_dense,
            "rust_fetch_sparse": p.rust_fetch_sparse, "rust_fetch_columns": p.rust_fetch_columns,
            "rust_fetch_multivector": p.rust_fetch_multivector}


def filter_files(files, include, exclude):
    """Same rule as nova-bf's ``filter_corpus_files``: re.search on the full path,
    include first, then exclude."""
    if include:
        rx = re.compile(include)
        files = [f for f in files if rx.search(f.path)]
    if exclude:
        rx = re.compile(exclude)
        files = [f for f in files if not rx.search(f.path)]
    return files


def side_column_bytes(fs, files, columns, threads=32):
    """Compressed bytes of ``columns`` across ``files`` (footers only)."""
    import pyarrow.parquet as pq

    def one(ref):
        with fs.open_input_file(ref.path) as fh:
            md = pq.ParquetFile(fh).metadata
        out = dict.fromkeys(columns, 0)
        for rg in range(md.num_row_groups):
            g = md.row_group(rg)
            for j in range(g.num_columns):
                top = g.column(j).path_in_schema.split(".")[0]
                if top in out:
                    out[top] += g.column(j).total_compressed_size
        return out
    tot = dict.fromkeys(columns, 0)
    with ThreadPoolExecutor(threads) as ex:
        for d in ex.map(one, files):
            for k, v in d.items():
                tot[k] += v
    return tot


# ---------------------------------------------------------------- 1. floor
def mem_available_bytes():
    """MemAvailable in bytes, or None when /proc/meminfo cannot be read."""
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) << 10
    except (OSError, ValueError, IndexError):
        pass
    return None


BUFFERS_PER_THREAD = 2   # reads in flight per object: one completes while the next streams


def floor_buffer_bytes(nf, conc, part_bytes, biggest):
    """Bytes of each of the buffers a download thread reuses: room for its share of the GETs in
    flight (conc / nf parts, at least one), never more than the largest object. With
    BUFFERS_PER_THREAD of them per thread the floor holds about that many x conc x part size at
    most, whatever the object sizes."""
    share = max(1, -(-conc // max(1, nf)))
    return max(1, min(biggest, share * part_bytes))


def floor_one(files, url, client, nf, conc, part_mib, passes, iface, mem_margin=0.15,
              min_waves=None):
    """Benchmark the network ceiling with `nf` concurrent object downloads,
    two ranges in flight per object, and reusable thread-local buffers.
    Downloaded bytes are discarded.

    Returns one row per pass with NIC-checked steady-state throughput
    (GBps, k = nf), whole-pass throughput (GBps_pass), per-object timings
    (file_spans), slowest object duration (max_file_s), pool teardown time
    (tail_idle_s), and download counters (fetch_*)."""

    nf = max(1, min(nf, len(files)))
    buf_len = floor_buffer_bytes(nf, conc, part_mib << 20, max(r.size for r in files))
    nbuf = nf * BUFFERS_PER_THREAD
    avail = mem_available_bytes()
    if avail is not None and nbuf * buf_len > (1 - mem_margin) * avail:
        raise MemoryError(f"floor buffers {nbuf} x {buf_len / 2**20:.0f} MiB > "
                          f"{1 - mem_margin:.0%} of MemAvailable ({avail / 2**30:.1f} GiB)")
    bufs = [np.ones(buf_len, dtype=np.uint8) for _ in range(nbuf)]  # pre-faulted
    free, lock = list(range(nf)), threading.Lock()

    def fetch(ref, ranges, done=None):
        with lock:
            slot = free.pop()
        began = time.perf_counter()
        try:
            u = url[ref.path]
            # one HEAD per object, and every range pinned to that version, as one whole-object
            # read would be
            etag = client.head(u)[1]

            def one(off, n, b):
                got = client.read_ranges_into(u, bufs[b], [(off, n, 0)], if_match=etag)
                if got != n:
                    raise IOError(f"{ref.path}: got {got} of {n} bytes at {off}")

            pending = []
            for k, off in enumerate(range(0, ref.size, buf_len)):
                if len(pending) == BUFFERS_PER_THREAD:   # the oldest buffer must be free again
                    pending.pop(0).result()
                b = slot * BUFFERS_PER_THREAD + k % BUFFERS_PER_THREAD
                pending.append(ranges.submit(one, off, min(buf_len, ref.size - off), b))
            for f in pending:
                f.result()
            if done is not None:   # the object is in: its completion, as the pipeline's receipt
                end = time.perf_counter() - done[0]
                done[1].append((end, ref.path))
                done[2].append([ref.path, round(began - done[0], 4), round(end, 4)])
        finally:
            with lock:
                free.append(slot)

    def run(batch, done=None):
        with ThreadPoolExecutor(nbuf) as ranges, ThreadPoolExecutor(nf) as ex:
            list(ex.map(lambda r: fetch(r, ranges, done), batch))

    rows = []
    try:
        run(files[:nf])  # untimed warm-up: connections, TLS
        total = sum(r.size for r in files)
        size = {r.path: r.size for r in files}
        for p in range(passes):
            got, spans = [], []
            stats = getattr(client, "fetch_stats", None)
            fs0 = stats() if stats is not None else None
            with NicTrace(iface) as nic:
                rx0, t0, m0 = nic_rx(iface), time.perf_counter(), time.monotonic()
                run(files, (t0, got, spans))
                wall = time.perf_counter() - t0
                rx = nic_rx(iface) - rx0
            rows.append(with_steady(
                {"files_in_flight": nf, "conc": conc, "part_mib": part_mib, "pass": p,
                 "wall_s": wall, "bytes": total, "buffer_MiB": buf_len / 2**20, "buffers": nbuf,
                 "nic_rx_GBps": rx / wall / 1e9,
                 "max_file_s": max((e - b for _, b, e in spans), default=None),
                 "tail_idle_s": wall - max((e for _, _, e in spans), default=wall),
                 **fetch_deltas(fs0, stats() if stats is not None else None),
                 "stall_timeout_s": getattr(client, "stall_timeout_s", None),
                 "slow_factor": getattr(client, "slow_factor", None),
                 "file_spans": spans},
                got, nf, size, total, wall, min_waves, nic, m0))
            r = rows[-1]
            print(f"  floor  files {nf:>3}  pass {p}: " + _rate(r["GBps"]) + " GB/s steady, "
                  f"{r['GBps_pass']:6.3f} whole pass (nic {r['nic_rx_GBps']:.3f}); slowest "
                  f"object {r['max_file_s'] or 0:.1f} s, tail {r['tail_idle_s']:.1f} s, "
                  f"stalls {r['fetch_stalls']} retries {r['fetch_retries']}"
                  + nic_note(r),
                  flush=True)
    finally:
        del bufs
    return rows


def floor(files, fs, in_flight, conc, part_mib, passes, iface, region, mem_margin=0.15,
          min_waves=None):
    """Measure the network ceiling at each files-in-flight setting using
    one rust_fetch client. Record failures as error rows without
    interrupting the sweep."""

    rows, setup = [], None
    for nf in in_flight:
        try:
            if setup is None:
                url = {r.path: native_url(fs, r.path)[0] for r in files}
                # same per-process client the reader pipeline uses
                setup = url, sources.native_client(
                    region or native_url(fs, files[0].path)[1], conc, part_mib << 20)
            rows += floor_one(files, setup[0], setup[1], nf, conc, part_mib, passes, iface,
                              mem_margin, min_waves)
        except Exception as e:  # one bad setting (e.g. out of memory) must not end the tune
            print(f"  floor  files {nf}: FAILED {type(e).__name__}: {e}", flush=True)
            rows.append({"files_in_flight": nf, "conc": conc, "part_mib": part_mib,
                         "error": f"{type(e).__name__}: {e}"})
    return rows


# ---------------------------------------------------------------- 2. sweep
def drain(source, files, n_files=None, first=None, deliveries=None):
    """One pass through the reader pipeline; the consumer holds nothing. `first` (a list), when
    given, gets the seconds to the first block appended; `deliveries` (a list) one
    (seconds since the pass started, path) per block, as the consumer receives it."""
    rows = 0
    t0 = time.perf_counter()
    it = source.stream(n_files) if n_files else iter(source)
    try:
        for b in it:
            t = time.perf_counter() - t0
            if first is not None and not first:
                first.append(t)
            if deliveries is not None:
                deliveries.append((t, b.path))
            rows += source._rows(b.vectors)   # a packed sparse / multivector block counts its rows
            del b  # releases the ring slot
    finally:
        close = getattr(it, "close", None)
        if close:
            close()
    return rows


# Minimum steady-state waves, excluding pipeline fill and drain:
# N >= (2 + waves) * k, where k is the files-in-flight count.
# Override: --steady-min-waves.
STEADY_MIN_WAVES = 3
STEADY_MIN_WAVES_SCREEN = 3

# Single-pass screens lack measured variability, so settings within this
# fraction of the throughput target are flagged for refinement.
# Override: --close-band.
SCREEN_CLOSE_BAND = 0.10

# Minimum corpus files selected automatically for each tuning stage.
# Explicit --max-files values below this minimum trigger a warning.
# Override: --steady-min-files.
STEADY_MIN_FILES = 100
STEADY_MIN_FILES_SCREEN = 0

# Warn when estimated steady throughput exceeds either the NIC's
# window throughput or peak throughput by NIC_TOLERANCE.
# Exclude settings exceeding NIC_MARGIN from rankings.
NIC_TOLERANCE = 0.02
NIC_MARGIN = 0.15

# Minimum fraction of window bytes carried by the NIC to apply the
# throughput check, avoiding false positives for local reads.
NIC_MIN_SHARE = 0.05

# NIC sampling interval and peak throughput measurement window.
NIC_SAMPLE_S = 0.2
NIC_PEAK_SPAN_S = 1.0

# Per-pass audit data written to receipts files rather than CSVs.
AUDIT_KEYS = ("receipts", "nic_samples", "file_spans")


def steady_min_waves(passes, given=None):
    """The waves a tune's steady windows need: `given` (--steady-min-waves) when set, else
    STEADY_MIN_WAVES_SCREEN for a single-pass screen and STEADY_MIN_WAVES otherwise."""
    if given is not None:
        return int(given)
    return STEADY_MIN_WAVES_SCREEN if passes == 1 else STEADY_MIN_WAVES


def close_band(passes, given=None):
    """The band around the bar that makes a setting a close call (close_calls): `given`
    (--close-band) when set, else SCREEN_CLOSE_BAND for a single-pass screen and 0 otherwise
    (the passes' own spread decides)."""
    if given is not None:
        return float(given)
    return SCREEN_CLOSE_BAND if passes == 1 else 0.0


def steady_min_files(passes, given=None):
    """The fewest files a tune picks: `given` (--steady-min-files) when set, else
    STEADY_MIN_FILES_SCREEN for a single-pass screen and STEADY_MIN_FILES otherwise."""
    if given is not None:
        return int(given)
    return STEADY_MIN_FILES_SCREEN if passes == 1 else STEADY_MIN_FILES


def steady_k(downloads, window, read_ahead, readers=None):
    """The files a pipeline holds in flight, the steady window's k: the files its reader
    processes hold, one each, at most the window (files beyond the readers wait in the task
    queue, not started). `readers`: the source's reader processes (with read-ahead two per
    download; with the filtered reader split the downloads plus the files waiting for or in
    filter evaluation, read-ahead or not). When not given (nova-bf's reader): two per
    download with read-ahead, else the downloads."""
    if readers is None:
        readers = 2 * downloads if read_ahead else downloads
    held = max(downloads, readers)
    return int(min(held, window) if window else held)


def setting_k(cfg, split=False, read_ahead=False):
    """steady_k of a setting before it runs: its layout (effective_layout) with files to
    spare, read-ahead as resolved for its reads (`read_ahead`)."""
    d, r, w = effective_layout(cfg, 1 << 30, split, read_ahead)
    return steady_k(d, w, read_ahead and r > d, r)


def setting_min_files(cfg, waves, split=False, read_ahead=False):
    """The files one pass of a setting must read for a steady window of `waves` waves: the
    fill, the waves and the drain, (2 + waves) x setting_k."""
    return (2 + waves) * setting_k(cfg, split, read_ahead)


def steady_window(deliveries, k, nbytes, min_waves=None):
    """Estimate steady-state throughput from file receipts with `k` files
    in flight, excluding the first and last k receipts (pipeline fill
    and drain).

    Divide the remaining bytes and file count by the gap between the
    mean receipt time of the first k receipts and that of the window's
    last k receipts. Averaging across waves reduces sensitivity to
    individual file completion times. Also report throughput measured
    between the window's individual endpoints (steady_GBps_span).

    Return window timings, byte and file counts, and throughput metrics.
    Return steady=False with steady_why if N < (2 + min_waves) * k.
    """
    waves = STEADY_MIN_WAVES if min_waves is None else max(1, int(min_waves))
    ts = sorted(deliveries)
    n, k = len(ts), max(1, int(k))
    inner = n - 2 * k
    if inner < waves * k:
        return {"steady": False, "steady_waves": waves,
                "steady_why": f"{n} files: fewer than {(2 + waves) * k} "
                              f"({2 + waves} x {k} files in flight), no steady window"}
    win = ts[k:n - k]                       # receipts k+1 .. N-k
    cum = sum(nbytes[p] for _, p in win)
    t_lo = sum(t for t, _ in ts[:k]) / k    # the fill wave's mean receipt
    t_hi = sum(t for t, _ in win[-k:]) / k  # the window's last wave's mean receipt
    gap = t_hi - t_lo
    span = win[-1][0] - ts[k - 1][0]        # the k-th receipt to the (N-k)-th
    if gap <= 0 or span <= 0:
        return {"steady": False, "steady_waves": waves,
                "steady_why": "the window's receipts share one timestamp"}
    return {"steady": True, "steady_waves": waves, "steady_s": gap, "steady_t_lo": t_lo,
            "steady_t_hi": t_hi, "steady_files": inner, "steady_bytes": cum,
            "steady_GBps": cum / gap / 1e9, "steady_files_per_s": inner / gap,
            "steady_GBps_span": cum / span / 1e9}


class NicTrace:
    """The NIC's receive counter (nic_rx) sampled on the monotonic clock every `dt` seconds
    while the block runs (and once at each end), so a steady window can be checked against
    the bytes the NIC took over the same seconds (nic_check). Unusable without an iface."""

    def __init__(self, iface, dt=NIC_SAMPLE_S):
        self.iface, self.dt = iface, dt
        self.samples = []   # (time.monotonic(), bytes received)
        self._stop = threading.Event()
        self._t = None

    def _sample(self):
        self.samples.append((time.monotonic(), nic_rx(self.iface)))

    def _run(self):
        while not self._stop.wait(self.dt):
            self._sample()

    def __enter__(self):
        if self.iface:
            self._sample()
            self._t = threading.Thread(target=self._run, daemon=True)
            self._t.start()
        return self

    def __exit__(self, *exc):
        if self._t is not None:
            self._stop.set()
            self._t.join()
            self._sample()

    def usable(self):
        return bool(self.iface) and len(self.samples) >= 2

    def at(self, t):
        """Bytes received by monotonic time `t`, interpolated between samples (clamped to
        the first / last)."""
        s = self.samples
        if t <= s[0][0]:
            return s[0][1]
        for (t0, b0), (t1, b1) in zip(s, s[1:]):
            if t <= t1:
                return b0 + (b1 - b0) * (t - t0) / (t1 - t0) if t1 > t0 else b1
        return s[-1][1]

    def rate(self, a, b):
        """Bytes per second received between monotonic times `a` and `b`, None if b <= a."""
        return (self.at(b) - self.at(a)) / (b - a) if b > a else None

    def peak(self, a, b, span=NIC_PEAK_SPAN_S):
        """The busiest `span` seconds between `a` and `b` (bytes per second): over every
        pair of samples at least `span` apart (the nearest such), inside [a, b]; None when
        none fits."""
        s = [x for x in self.samples if a <= x[0] <= b]
        best, j = None, 0
        for i in range(len(s)):
            j = max(j, i + 1)
            while j < len(s) and s[j][0] - s[i][0] < span:
                j += 1
            if j >= len(s):
                break
            r = (s[j][1] - s[i][1]) / (s[j][0] - s[i][0])
            best = r if best is None else max(best, r)
        return best

    def since(self, t0, t1):
        """The samples between monotonic `t0` and `t1` as (seconds since t0, bytes since
        the first of them), for the receipts file."""
        s = [x for x in self.samples if t0 <= x[0] <= t1]
        return [[round(t - t0, 4), b - s[0][1]] for t, b in s] if s else []


def nic_check(st, nic, t0, wall):
    """Compare estimated steady-state throughput against the NIC's measured
    window throughput and busiest second of the pass.

    Flag estimates above the NIC peak or exceeding its window rate by
    NIC_TOLERANCE. Exclude estimates exceeding either rate by NIC_MARGIN.
    Skip validation without usable samples or when NIC traffic falls
    below NIC_MIN_SHARE of the window's bytes (e.g., local reads)."""

    if nic is None or t0 is None or not nic.usable():
        return {}
    out = {"nic_peak_1s_GBps": None, "nic_steady_GBps": None, "steady_nic_flag": None,
           "steady_nic_excluded": False}
    peak = nic.peak(t0, t0 + wall)
    out["nic_peak_1s_GBps"] = peak / 1e9 if peak is not None else None
    if st.get("steady"):
        r = nic.rate(t0 + st["steady_t_lo"], t0 + st["steady_t_hi"])
        out["nic_steady_GBps"] = r / 1e9 if r is not None else None
        g, flags = st["steady_GBps"], []
        if (out["nic_steady_GBps"] or 0) < NIC_MIN_SHARE * g:
            return out
        peak, same = out["nic_peak_1s_GBps"], out["nic_steady_GBps"]
        if peak is not None and g > peak:
            flags.append(f"steady {g:.3f} GB/s > the NIC's busiest second {peak:.3f}")
        if same is not None and g > same * (1 + NIC_TOLERANCE):
            flags.append(f"steady {g:.3f} GB/s > the NIC's {same:.3f} over "
                         f"the same window (+{NIC_TOLERANCE:.0%})")
        out["steady_nic_excluded"] = any(x is not None and g > x * (1 + NIC_MARGIN)
                                         for x in (peak, same))
        out["steady_nic_flag"] = "; ".join(flags) or None
    return out


def with_steady(row, deliveries, k, nbytes, whole_bytes, wall, min_waves=None, nic=None,
                t0=None):
    """Add whole-pass and steady-state throughput metrics to `row`.
    GBps and files_per_s report only steady-state rates, remaining None
    when no valid steady window exists.

    Include NIC validation when available. Store file receipts and NIC
    samples in AUDIT_KEYS for separate audit files."""
    st = steady_window(deliveries, k, nbytes, min_waves)
    row.update(GBps_pass=whole_bytes / wall / 1e9, files_per_s_pass=len(deliveries) / wall,
               steady_k=int(k), **st)
    row.update({"nic_peak_1s_GBps": None, "nic_steady_GBps": None, "steady_nic_flag": None,
                "steady_nic_excluded": False, **nic_check(st, nic, t0, wall)})
    row["GBps"] = st["steady_GBps"] if st["steady"] else None
    row["files_per_s"] = st["steady_files_per_s"] if st["steady"] else None
    row["receipts"] = [[round(t, 4), p, nbytes.get(p)] for t, p in sorted(deliveries)]
    if nic is not None and t0 is not None and nic.usable():
        row["nic_samples"] = nic.since(t0, t0 + wall)
    return row


def nic_note(r):
    """A pass's progress-line note on its NIC check: EXCLUDED beyond NIC_MARGIN, a flag
    (warning only) within it, empty when the NIC agrees."""
    if not r.get("steady_nic_flag"):
        return ""
    return (f"  NIC {'EXCLUDED' if r.get('steady_nic_excluded') else 'FLAG (kept)'}: "
            f"{r['steady_nic_flag']}")


def nic_warnings(rows, what="pass(es)"):
    """Warnings naming the passes whose steady rate the NIC contradicts (steady_nic_excluded),
    whose settings are listed but never ranked, recommended, compared or used as the ceiling
    (summarise), and, separately, the passes only flagged (steady_nic_flag within NIC_MARGIN:
    kept and ranked)."""
    ok = [r for r in rows if "error" not in r and r.get("steady_nic_flag")]
    out = []
    for bad, tail in (
            ([r for r in ok if r.get("steady_nic_excluded")],
             f" by more than {NIC_MARGIN:.0%}), at {{}}: beyond the steady window's own spread, "
             "so their window is biased and those settings are not ranked, recommended, "
             "compared or used as the ceiling; their GBps stays in the CSV (steady_nic_flag) "
             "and the receipts file"),
            ([r for r in ok if not r.get("steady_nic_excluded")],
             f", by at most {NIC_MARGIN:.0%}), at {{}}: within the steady window's own "
             "pass-to-pass spread, so they still count; see steady_nic_flag and the receipts "
             "file")):
        if not bad:
            continue
        names = []
        for r in bad:
            n = "/".join(str(r[k]) for k in ("prefetch", "workers", "files_in_flight", "conc",
                                             "part_mib") if r.get(k) is not None)
            if n not in names:
                names.append(n)
        out.append(f"{len(bad)} {what} read a steady rate above the NIC's "
                   f"({bad[0]['steady_nic_flag']}" + tail.format(", ".join(names)))
    return out


def write_rows(path, rows):
    """`rows` to the CSV `path` without AUDIT_KEYS, and those (each pass's receipts and NIC
    samples, with the row's identifying fields) as JSON lines to `<path stem>_receipts.jsonl`
    beside it (both rewritten)."""
    fields = sorted({k for r in rows for k in r if k not in AUDIT_KEYS})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    audit = os.path.splitext(path)[0] + "_receipts.jsonl"
    with open(audit, "w") as f:
        for r in rows:
            if not any(k in r for k in AUDIT_KEYS):
                continue
            ident = {k: v for k, v in r.items() if k not in AUDIT_KEYS
                     and (k in AUDIT_IDENT or k.startswith("steady") or k.startswith("nic"))}
            f.write(json.dumps({**ident, **{k: r.get(k) for k in AUDIT_KEYS}},
                               default=json_default) + "\n")


# the fields a receipts-file line carries besides the steady and NIC ones: what identifies
# the pass
AUDIT_IDENT = ("system", "search", "variant", "filter_search", "prefetch", "workers", "conc",
               "part_mib", "files_in_flight", "filter_threads", "pass", "started", "wall_s",
               "downloads", "window", "read_ahead", "rust_fetch_overlap", "GBps",
               "GBps_pass")


# rust_fetch's download counters (Client.fetch_stats) a pass row records, as fetch_<name>:
# GETs, retried attempts, attempts cut for making no progress (stalls), for running far
# slower than recent parts (slow_retries) or by the part timeout, other failed attempts,
# parts and HEADs that failed for good
FETCH_STATS = ("gets", "retries", "stalls", "slow_retries", "part_timeouts", "errors",
               "failed_parts", "head_failures")
FETCH_STAT_KEYS = tuple(f"fetch_{k}" for k in FETCH_STATS)


def fetch_deltas(before, after):
    """`fetch_<name>` for each FETCH_STATS counter: after - before (Client.fetch_stats
    snapshots; None, every one blank, with a build that has no such counters)."""
    if before is None or after is None:
        return {k: None for k in FETCH_STAT_KEYS}
    return {f"fetch_{k}": after.get(k, 0) - before.get(k, 0) for k in FETCH_STATS}


def _rate(gbps, width=6):
    """A GB/s figure for a printed line, `-` when there is none (no steady window)."""
    return f"{gbps:{width}.3f}" if gbps is not None else f"{'-':>{width}}"


def reader_knobs(src):
    """The read knobs a source's readers run with (both systems read them from the same
    environment): read-ahead as resolved (and its setting and reason) and the filter
    columns' overlap, effective (auto follows read-ahead; off in arrow read mode, and
    with no filter columns), and its setting; the readers' rust_fetch decode threads in
    all (nova-bf's Client's count per process) and per process; and whether multivector
    columns go through rust_fetch's native decoder (None unless the source reads a
    multivector column in native mode: the only read the switch changes)."""
    total, per = src.decode_threads() if hasattr(src, "decode_threads") else (None, None)
    mv = (getattr(getattr(src, "codec", None), "name", None) == "multivector"
          and getattr(src, "read_mode_effective", None) == "native")
    return {"read_ahead": bool(src.read_ahead), "read_ahead_setting": src.read_ahead_setting,
            "read_ahead_why": src.read_ahead_why,
            "rust_fetch_decode_threads": total,
            "reader_rust_fetch_decode_threads": sources.pool_split_str(per) if per else None,
            "rust_fetch_overlap": bool(src.rust_fetch_overlap),
            "rust_fetch_overlap_setting": sources.native_overlap_setting(),
            "rust_fetch_multivector": sources.native_multivector_enabled() if mv else None}


def effective_layout(cfg, n_files, split=False, read_ahead=False):
    """(downloads, reader processes, window) a setting runs with (sources.reader_layout)."""
    return sources.reader_layout(cfg["prefetch"], cfg["workers"], n_files, split=split,
                                 read_ahead=read_ahead)


def collapse_settings(settings, n_files, split=False, read_ahead=False, extra_keys=()):
    """The settings that run differently: one per (downloads, window, GETs, part size, and
    `extra_keys`). Each group keeps the same representative whatever the settings' order:
    one an experiment's io can express (experiment_knobs: a whole window_per_reader) when the
    group has one, so the pick prints as `io:` rather than NOT EXPRESSIBLE; then the smallest
    nominal prefetch, then the fewest workers (then GETs, part size and `extra_keys`, all
    equal inside a group). The kept settings stay in the order their groups
    first appear. Returns (kept, collapsed), collapsed a list of (setting, the kept setting
    it runs as)."""
    groups = {}
    for t in settings:
        d, _, w = effective_layout(t, n_files, split, read_ahead)
        groups.setdefault((d, w, t["conc"], t["part_mib"], *(t[k] for k in extra_keys)),
                          []).append(t)
    kept, gone = [], []
    for g in groups.values():
        rep = min(g, key=lambda t: (experiment_knobs(t)["window_per_reader"] is None,
                                    t["prefetch"], t["workers"], t["conc"], t["part_mib"],
                                    *(t[k] for k in extra_keys)))
        kept.append(rep)
        gone += [(t, rep) for t in g if t is not rep]
    return kept, gone


def ring_bytes(src, n_files):
    """Bytes of the source's shared-memory ring: one slot per file in flight (at most the file
    count), one for the block the consumer holds, plus the overlap slots."""
    return (min(src.window, n_files) + 1 + src.extra_slots) * src.max_block_bytes()


def reader_transient_bytes(src, footers):
    """Estimate reader memory usage outside the shared-memory ring (advisory under a cgroup
    cap, a refusal only without one: see sweep_one).

    Dense: staging buffers for downloads, pending and active decodes, and
    decoder scratch space, based on the largest file and per-reader decode limits. A filtered
    source's readers also fetch and decode the filter columns
    (``sources.native_columns_read_bytes``): beside each dense read when the overlap is on
    (``src.rust_fetch_overlap``, held with it), else after it.

    Sparse and multivector: compressed column data plus one decoded block per reader
    process (each holds its file's read; with read-ahead there are two per download).
    For native sparse reads, the block allowance covers retained staging buffers.
    """
    if src.codec is None:
        if src.reader == "process":
            # each process's decode threads and backlog (as the readers get them)
            procs, decode = src.readers, src.client_decode()
        else:
            procs, decode = 1, None
        columns = src.filter_job.fields if getattr(src, "filter_job", None) else ()
        return procs * max(sources.native_dense_read_transient(f, decode, columns,
                                                               bool(src.rust_fetch_overlap))
                           for f in footers.values())
    biggest = max(f.column_bytes for f in footers.values())
    return src.readers * (biggest + src.max_block_bytes())


def release(src):
    """Close `src` and return what it still holds afterwards: live reader processes and
    shared-memory ring segments (empty when everything is released)."""
    procs = [e[0] for e in (src._procs.procs if src._procs is not None else ()) if e is not None]
    prefix = src.shm_prefix
    src.close()
    left = [f"reader pid {p.pid}" for p in procs if p.is_alive()]
    if prefix:
        left += sorted(glob.glob(sources._shm_path(glob.escape(prefix) + "*")))
    return left


def sweep_one(cfg, args, fs, files, footers, iface, system="harness", mem_cap_bytes=None):
    """Time one I/O setting: warm up, then `args.passes` passes. A failure becomes an error row.
    The rows are tagged `system`. The source is released on return; a reader or ring segment
    that outlives it becomes an error row marked `unreleased`.

    `mem_cap_bytes`: the cgroup cap this setting runs under (run_setting), or None when it is
    uncapped. Capped, the ring + reader estimate is advisory: a setting it says exceeds the cap
    still runs and its rows carry `mem_estimate_note` (the cgroup enforces memory and records
    an overrun as an out-of-memory row). Uncapped, the estimate is the only guard against the
    kernel's out-of-memory killer, so a setting over it is refused (an error row)."""
    # as a GPU leg builds it: the stored dtype (the GPU legs widen on the device), the
    # experiment's GET scope, and the ring slots its overlapped copies hold
    src = ParquetSource(args.corpus, args.column, cfg["prefetch"], cfg["workers"], None,
                        fs=fs, files=files, read_mode="native",
                        range_concurrency=cfg["conc"], range_scope=args.range_scope,
                        range_bytes=cfg["part_mib"] << 20,
                        pa_cpu_threads=args.cpu_thread_count, pa_io_threads=args.io_thread_count,
                        reader_pool=args.reader_pool, extra_slots=args.extra_slots,
                        codec=CODECS[args.modality])
    src.footers.update(footers)
    out, noted = [], {}
    base_gb, _ = mem_used_gb()
    mp = MemPeak().__enter__()
    try:
        ring = ring_bytes(src, len(files))
        ring_gb = ring / 1e9
        # the ring lives in /dev/shm and is pre-faulted, so it takes RAM, not only tmpfs room
        # (the tmpfs room itself is checked when the source makes the ring). Only the harness is
        # counted: a paired nova-bf pass (compare_one) starts after this source's memory is
        # released
        need = ring + reader_transient_bytes(src, footers)
        est = (f"ring {ring / 2**30:.1f} GiB + readers {(need - ring) / 2**30:.1f} GiB")
        if mem_cap_bytes is not None:
            if need > mem_cap_bytes:
                noted = {"mem_estimate_note": f"estimate {est} is over the setting's memory cap "
                                              f"({mem_cap_bytes / 2**30:.1f} GiB); advisory, "
                                              "the cap enforces"}
                print(f"  NOTE: memory {noted['mem_estimate_note']}", flush=True)
        else:
            avail = mem_available_bytes()
            if avail is not None and need > (1 - args.mem_margin) * avail:
                raise MemoryError(f"{est} > {1 - args.mem_margin:.0%} of MemAvailable "
                                  f"({avail / 2**30:.1f} GiB)")
        t0 = time.perf_counter()
        src.start()  # spawn readers, ring (untimed)
        start_s = time.perf_counter() - t0
        if args.warmup_files:
            drain(src, files, min(args.warmup_files, len(files)))  # untimed
        knobs = reader_knobs(src)
        waves = getattr(args, "steady_min_waves", None)
        # what these readers fetch per file: the vector column only (no filter here)
        nbytes = {r.path: footers[r.path].column_bytes for r in files}
        # the files the pipeline holds in flight: the steady window's k
        k = steady_k(src.downloads, src.window, src.read_ahead, src.readers)
        for p in range(args.passes):
            started = time.time()
            with NicTrace(iface) as nic:
                rx0, c0, t0, m0 = nic_rx(iface), os.times(), time.perf_counter(), time.monotonic()
                first, got = [], []
                rows = drain(src, files, None, first, got)
                wall = time.perf_counter() - t0
                c1, rx = os.times(), nic_rx(iface) - rx0
            st = src.stats
            col_bytes = st.get("bytes") or sum(footers[r.path].column_bytes for r in files)
            wcpu = st.get("worker_cpu_user") + st.get("worker_cpu_sys")
            # `readers` = concurrent downloads (nova-bf's io_workers); the processes that take
            # turns at them are `reader_procs`, the ring's slots `window`
            out.append(with_steady(
                {**cfg, "system": system, "started": started, "readers": src.downloads,
                 "downloads": src.downloads, "reader_procs": src.readers, "window": src.window,
                 **knobs, "per_reader_conc": src.range_concurrency,
                 "pass": p, "wall_s": wall, "rows": rows, "column_bytes": col_bytes,
                 "GBps": col_bytes / wall / 1e9, "nic_rx_GBps": rx / wall / 1e9,
                 "files_per_s": len(files) / wall,
                 "reader_cores": wcpu / wall if wcpu else None,
                 "parent_cores": ((c1.user - c0.user) + (c1.system - c0.system)) / wall,
                 "fallbacks": int(st.get("native_fallbacks")),
                 "ring_GB": ring_gb, "start_s": start_s,
                 "first_block_s": first[0] if first else None,
                 "mem_base_GB": base_gb, "mem_peak_GB": mp.peak, **noted,
                 # the readers' rust_fetch download counters over the pass
                 # (blank with a rust_fetch build that has no such counters)
                 **{k_: (int(v) if (v := st.as_dict().get(k_)) is not None else None)
                    for k_ in FETCH_STAT_KEYS}},
                got, k, nbytes, col_bytes, wall, waves, nic, m0))
            r = out[-1]
            r["vector_GBps"] = r["GBps"]   # the vectors are all these readers fetch
            print(f"  prefetch {cfg['prefetch']:>3} downloads {src.downloads:>3} procs "
                  f"{src.readers:>3} window {src.window:>3} conc {cfg['conc']:>5} "
                  f"part {cfg['part_mib']:>3} MiB  pass {p}: {_rate(r['GBps'])} GB/s"
                  + ("" if r["steady"] else
                     f" (NO STEADY WINDOW; whole pass {r['GBps_pass']:.3f})")
                  + f"  {_rate(r['files_per_s'], 6)} files/s  reader cores "
                  f"{r['reader_cores'] or 0:4.1f}  mem peak {mp.peak or 0:5.1f} GB"
                  + nic_note(r)
                  + (f"  STALLS {r['fetch_stalls']}" if r.get("fetch_stalls") else ""),
                  flush=True)
    except Exception as e:  # one bad setting (e.g. out of memory) must not end the sweep
        print(f"  prefetch {cfg['prefetch']} workers {cfg['workers']} conc {cfg['conc']} "
              f"part {cfg['part_mib']}: FAILED {type(e).__name__}: {e}", flush=True)
        out.append({**cfg, "system": system, "error": f"{type(e).__name__}: {e}", **noted})
    finally:
        mp.__exit__(None, None, None)
        left = release(src)
    if left:
        out.append({**cfg, "system": system, "unreleased": True,
                    "error": f"RuntimeError: still held after close: {', '.join(left)}"})
    return out


# ---------------------------------------------------------------- 2b. nova-bf's own reader
NOVABF_TAG = "NOVABF_READ "       # bench/data/novabf_read.py's record lines
# the nova-bf config variables a leg fills from its io: (bench/leg.py NOVABF_CONFIG_ENV), and
# the setting key each takes
NOVABF_IO_VARS = {"NOVABF_IO_WORKERS": "readers", "NOVABF_RUST_FETCH_CONC": "conc",
                  "NOVABF_RUST_FETCH_PART_MIB": "part_mib"}
BENCH_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def novabf_point(t):
    """nova-bf's knobs for a setting, as a leg at that experiment io point gets them:
    io_workers = files_in_flight (the setting's readers), its GETs and part size."""
    return {"readers": experiment_knobs(t)["files_in_flight"], "conc": t["conc"],
            "part_mib": t["part_mib"]}


def novabf_env(cfg_text, pt, corpus, column, base=None):
    """The environment nova-bf reads with at setting `pt`, as a leg sets it: each io variable
    the config references is set from the setting (one it does not reference is left alone, so
    the config's own value stays). NOVABF_CORPUS / NOVABF_VCOL default to the tuned corpus and
    column when referenced and not already set (`bench tune` sets them from the experiment)."""
    env = dict(os.environ if base is None else base)
    for var, k in NOVABF_IO_VARS.items():
        if "${" + var in cfg_text:
            env[var] = str(pt[k])
    for var, v in (("NOVABF_CORPUS", corpus), ("NOVABF_VCOL", column)):
        if "${" + var in cfg_text:
            env.setdefault(var, v)
    return env


# deadlines for the nova-bf child, so a hung read never stops the tune: its start (config load,
# warm-up), each timed pass (a multiple of the harness pass it follows, with a floor) and close
NB_START_TIMEOUT_S = 900
NB_PASS_TIMEOUT_MIN_S = 600
NB_PASS_TIMEOUT_X = 10
NB_CLOSE_TIMEOUT_S = 60
NOVABF_READ_CMD = [sys.executable, "-m", "bench.data.novabf_read"]


class NovabfChild:
    """nova-bf's own read path at setting `pt` in a child process (bench/data/novabf_read.py
    --stepped: nova_bf.compute.read_corpus over the same files in the same order), warmed up on
    start, then one timed pass per `one_pass` call. A failure (nova-bf resolving other knobs than
    the setting's, or missing a deadline, which kills it) becomes an error row from `close`; the
    harness passes it is paired with go on."""

    def __init__(self, cfg, a, files, footers, iface, popen=None, expect=None):
        self.pt = novabf_point(cfg)
        self.base = {**cfg, "system": "novabf", "io_workers": self.pt["readers"],
                     "novabf_window": 2 * self.pt["readers"]}
        self.iface, self.n_files = iface, len(files)
        self.footers, self.files = footers, files
        self.expect, self.min_waves = expect, getattr(a, "steady_min_waves", None)
        self.cfg_path = a.novabf_config
        # per file: the vector column; what nova-bf's readers fetch besides it (its id
        # column and filter fields, as it reports them) is added once it has started
        self.vec_bytes = {r.path: footers[r.path].column_bytes for r in files}
        self.nbytes, self.side_cols = dict(self.vec_bytes), []
        self.col_bytes = self.vector_bytes = sum(self.vec_bytes.values())
        self.knobs = {}
        self.rows, self.error, self.end, self.proc = [], None, {}, None
        self.tag = (f"nova-bf io_workers {self.pt['readers']:>3} conc {self.pt['conc']:>5} "
                    f"part {self.pt['part_mib']:>3} MiB")
        # the file list names the corpus in full: removed in close()
        self.lst = os.path.join(a.out, f"novabf_files.{os.getpid()}.json")
        with open(self.lst, "w") as f:
            json.dump([r.path for r in files], f)
        self.log = open(os.path.join(a.out, "novabf_{}_{}_{}_{}.log".format(
            cfg["prefetch"], cfg["workers"], cfg["conc"], cfg["part_mib"])), "w")
        self.records = queue.Queue()
        try:
            env = novabf_env(open(a.novabf_config).read(), self.pt, a.corpus, a.column)
            # `popen`: how the child starts (bench/data/contain.py starts it memory-capped)
            self.proc = (popen or subprocess.Popen)(
                [*NOVABF_READ_CMD, os.path.abspath(a.novabf_config),
                 "--files-from", self.lst, "--stepped",
                 "--warmup-files", str(min(a.warmup_files, len(files)))],
                cwd=BENCH_ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1)
            self.pump = threading.Thread(target=self._pump, daemon=True)
            self.pump.start()
            self.got = self._read("settings", NB_START_TIMEOUT_S)
            # what nova-bf RESOLVED (environment over config), not the config's values
            rf = self.got.get("rust_fetch") or {}
            have = {"readers": self.got.get("io_workers_resolved"), "conc": rf.get("concurrency"),
                    "part_mib": rf.get("part_mib")}
            key = NOVABF_NATIVE_KEY[a.modality]
            if self.got.get("column") != a.column:
                raise ValueError(f"nova-bf reads column {self.got.get('column')!r} "
                                 f"(vector types {self.got.get('vector_types')}), not the tuned "
                                 f"{a.modality} column {a.column!r}: its config ({a.novabf_config}) "
                                 "searches another column or modality")
            if have != self.pt or rf.get(key) is not True:
                raise ValueError(
                    f"nova-bf resolved {have} (rust_fetch {key} {rf.get(key)}), not the "
                    f"setting {self.pt} with the native {key} read: its config "
                    f"({a.novabf_config}) does not take "
                    + "/".join("${%s}" % v for v in NOVABF_IO_VARS)
                    + ", or a NOVA_BF_RUST_FETCH_* variable overrides it")
            # the bytes nova-bf's readers fetch per file: the vectors, its id column and
            # its filter fields (compressed, from the footers), for its steady window
            side = set(self.got.get("filter_fields") or [])
            if self.got.get("id_column"):
                side.add(self.got["id_column"])
            side.discard(a.column)
            self.side_cols = sorted(side)
            self.nbytes = {r.path: footers[r.path].column_bytes
                           + sum((footers[r.path].other_columns or {}).get(c, (0, 0))[0]
                                 for c in self.side_cols) for r in files}
            self.col_bytes = sum(self.nbytes.values())
            self.base.update(side_columns=",".join(self.side_cols) or None)
            # the read knobs as nova-bf resolved them (environment over its config, auto
            # from its first file): a comparison at other knobs than the harness's is no
            # comparison. Read-ahead, and the columns' overlap that follows it under auto,
            # are resolved by a scan, so they are known here only after a warm-up; each
            # pass record carries its own (one_pass checks them there). Both are compared
            # as effective values; the overlap's setting is recorded beside
            self.knobs = {"read_ahead": self.got.get("io_read_ahead"),
                          "read_ahead_setting": self.got.get("io_read_ahead_setting"),
                          "read_ahead_why": self.got.get("io_read_ahead_why"),
                          "rust_fetch_overlap": self.got.get("rust_fetch_overlap"),
                          "rust_fetch_overlap_setting": rf.get("overlap"),
                          # the native multivector decoder: compared only where it changes
                          # the read (the harness expects None elsewhere)
                          "rust_fetch_multivector": (rf.get("multivector")
                                                     if a.modality == "multivector" else None)}
            self.base.update(self.knobs)
            self._check_knobs(self.knobs, skip=tuple(k for k in KNOB_KEYS
                                                     if self.knobs.get(k) is None))
        except Exception as e:
            self._fail(e)

    def _check_knobs(self, knobs, skip=()):
        """Raise when nova-bf resolved any KNOB_KEYS knob (but `skip`, and those the harness
        expects None: nothing to compare) other than the harness's (`expect`)."""
        if self.expect is None:
            return
        diff = {k: (self.expect.get(k), knobs.get(k)) for k in KNOB_KEYS
                if k not in skip and self.expect.get(k) is not None
                and self.expect.get(k) != knobs.get(k)}
        if diff:
            raise ValueError(
                "nova-bf resolved other read knobs than the harness ("
                + "; ".join(f"{k}: harness {h}, nova-bf {n}" for k, (h, n) in diff.items())
                + "): set NOVA_BF_IO_READ_AHEAD / NOVA_BF_RUST_FETCH_OVERLAP / "
                "NOVA_BF_RUST_FETCH_MULTIVECTOR for both, or align params.io_read_ahead / "
                f"rust_fetch_overlap / rust_fetch_multivector in {self.cfg_path}")

    def _pump(self):
        """The child's output: records to the queue, the rest to the log; None at its end."""
        for line in self.proc.stdout:
            if line.startswith(NOVABF_TAG):
                self.records.put(json.loads(line[len(NOVABF_TAG):]))
            else:
                self.log.write(line)
        self.records.put(None)

    def _fail(self, e):
        """Record the failure and stop the child: nothing after a failure is compared."""
        self.error = f"{type(e).__name__}: {e}"
        print(f"  {self.tag}: FAILED {self.error}", flush=True)
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()

    def _read(self, kind, timeout):
        """The child's next record of `kind` within `timeout` seconds."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                rec = self.records.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                raise TimeoutError(f"no {kind} record from nova-bf within {timeout:.0f} s; "
                                   "killed") from None
            if rec is None:
                raise RuntimeError(f"novabf_read exit {self.proc.wait()} (see {self.log.name})")
            if rec["kind"] == kind:
                return rec

    def one_pass(self, p, harness_row=None):
        if self.error:
            return
        timeout = max(NB_PASS_TIMEOUT_MIN_S,
                      NB_PASS_TIMEOUT_X * ((harness_row or {}).get("wall_s") or 0))
        try:
            base_gb, _ = mem_used_gb()
            with MemPeak() as mp, NicTrace(self.iface) as nic:
                started, rx0 = time.time(), nic_rx(self.iface)
                self.proc.stdin.write("pass\n")
                self.proc.stdin.flush()
                rec = self._read("pass", timeout)
                rx = nic_rx(self.iface)
            wall, rf = rec["wall_s"], self.got.get("rust_fetch") or {}
            got = [tuple(x) for x in rec.get("deliveries") or []]
            if len(got) != rec["files"]:
                raise RuntimeError(f"nova-bf recorded {len(got)} receipts for {rec['files']} "
                                   "files (an older novabf_read.py?)")
            # the knobs as THIS pass resolved them (read-ahead is resolved per scan)
            names = {"read_ahead": "io_read_ahead", "read_ahead_setting": "io_read_ahead_setting",
                     "read_ahead_why": "io_read_ahead_why",
                     "rust_fetch_overlap": "rust_fetch_overlap"}
            knobs = {**self.knobs, **{k: rec[v] for k, v in names.items() if v in rec}}
            self._check_knobs(knobs)
            # the files nova-bf holds in flight: two per io_worker with read-ahead (its
            # window), else its io_workers downloads
            k = steady_k(self.pt["readers"], self.got.get("window") or 2 * self.pt["readers"],
                         knobs.get("read_ahead"))
            vec = steady_window(got, k, self.vec_bytes, self.min_waves)
            fstats = rec.get("fetch_stats")
            self.rows.append(with_steady({
                **self.base, **knobs, "pass": p, "started": started, "wall_s": wall,
                "rows": rec["rows"],
                # bytes: what nova-bf's readers fetch (vectors + side columns); vector_*: the
                # vectors alone, the like-for-like basis against the harness
                "column_bytes": self.col_bytes, "vector_bytes": self.vector_bytes,
                "vector_GBps": vec["steady_GBps"] if vec["steady"] else None,
                "nic_rx_GBps": (rx - rx0) / wall / 1e9,
                "process_cores": rec["cpu_s"] / wall, "first_block_s": rec["first_block_s"],
                "fallbacks": rec["fallbacks"], "mem_base_GB": base_gb, "mem_peak_GB": mp.peak,
                "rust_fetch_dense": rf.get("dense"), "rust_fetch_sparse": rf.get("sparse"),
                "rust_fetch_columns": rf.get("columns"),
                "rust_fetch_multivector": rf.get("multivector"),
                "rust_fetch_threads": rf.get("threads"),
                "rust_fetch_chunks": rf.get("chunks"), "rust_fetch_staging_mib": rf.get("staging_mib"),
                "rust_fetch_decode_threads": rf.get("decode_threads"),
                "rust_fetch_backlog_mib": rf.get("backlog_mib"),
                # rust_fetch's decode counters over the pass (peaks: since its client was made)
                **{f"rust_fetch_{k_}": v for k_, v in (rec.get("decode_stats") or {}).items()},
                # its download counters over the pass (blank with a build without them)
                **fetch_deltas({} if fstats is not None else None, fstats),
                "rust_fetch_stall_timeout_s": rf.get("stall_timeout_s"),
                "rust_fetch_slow_factor": rf.get("slow_factor"),
                "pa_io_threads": self.got.get("io_thread_count"),
                "pa_cpu_threads": self.got.get("cpu_thread_count")},
                got, k, self.nbytes, self.col_bytes, wall, self.min_waves, nic,
                rec.get("t0_mono")))
            r = self.rows[-1]
            print(f"  {self.tag}  pass {p}: {_rate(r['GBps'])} GB/s (vectors "
                  f"{_rate(r['vector_GBps'], 0)})"
                  + ("" if r["steady"] else f" (NO STEADY WINDOW; whole pass "
                                            f"{r['GBps_pass']:.3f})")
                  + f"  {_rate(r['files_per_s'])} "
                  f"files/s  process cores {r['process_cores']:4.1f}  mem peak "
                  f"{mp.peak or 0:5.1f} GB"
                  + nic_note(r)
                  + (f"  STALLS {r['fetch_stalls']}" if r.get("fetch_stalls") else ""),
                  flush=True)
        except Exception as e:
            self._fail(e)

    def close(self, passes):
        """The rows (or one error row); stops the child."""
        try:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    self.proc.stdin.write("end\n")
                    self.proc.stdin.close()
                    if not self.error:
                        self.end = self._read("end", NB_CLOSE_TIMEOUT_S)
                    self.proc.wait(timeout=NB_CLOSE_TIMEOUT_S)
                except Exception as e:
                    if not self.error:
                        self._fail(e)
                    self.proc.kill()
            if self.proc is not None:
                self.proc.wait()
                self.pump.join(timeout=NB_CLOSE_TIMEOUT_S)
            if not self.error and len(self.rows) != passes:
                self._fail(RuntimeError(f"{len(self.rows)} of {passes} passes"))
        finally:
            self.log.close()
            os.remove(self.lst)
        if self.error:
            return [{**self.base, "error": self.error}]
        for r in self.rows:
            r.update({"maxrss_GB": self.end.get("maxrss_GB"),
                      "torch_imported": self.end.get("torch_imported")})
        return self.rows


def compare_one(cfg, a, fs, files, footers, iface, cont=None):
    """Measure the harness and nova-bf sequentially at the same setting.

        Each runs its own warm-up and timed passes without sharing memory
        or I/O resources, each in its own process (memory-capped when
        `cont` is given). If the harness fails to release its memory,
        record an error instead of running nova-bf.

        Returns (harness rows, nova-bf rows), tagging harness rows as
        `harness_paired`.
    """
    h = run_setting(cfg, a, fs, files, footers, iface, cont, system="harness_paired")
    if any(r.get("unreleased") for r in h):
        return h, [{**cfg, "system": "novabf",
                    "error": "RuntimeError: not started: the harness's memory was not released"}]
    by_pass = {r["pass"]: r for r in h if "error" not in r}
    # the harness's read knobs (every pass of a setting has the same): nova-bf must match them
    # The columns' overlap is not compared: the harness here reads no filter columns, so it
    # has nothing to overlap and records it off, while nova-bf truthfully records its own
    # (its id column can be fetched beside the vectors)
    expect = next(({k: r.get(k) for k in KNOB_KEYS} for r in h if "error" not in r), None)
    if expect is not None:
        expect["rust_fetch_overlap"] = None
    cap = setting_cap(a) if cont is not None else None
    cg = (cont.cgroup(f"novabf-{cfg['prefetch']}-{cfg['conc']}-{cfg['part_mib']}", cap)
          if cont is not None else None)
    nb = NovabfChild(cfg, a, files, footers, iface, popen=cg.popen if cg is not None else None,
                     expect=expect)
    res = None
    try:
        for p in range(a.passes):
            nb.one_pass(p, by_pass.get(p))
    finally:
        n = nb.close(a.passes)
        if cg is not None and cg.proc is not None:
            res = cg.close()
    if res and res.get("remove_error"):
        print(f"  WARNING: {res['remove_error']}", flush=True)
    if res and res["oom_killed"]:
        msg = oom_error(res)
        print(f"  {nb.tag}: {msg}", flush=True)
        n = [{**nb.base, **contained_extra(cont, res, cap), "oom": True, "error": msg}]
    return h, n


# ---------------------------------------------------------------- 2c. one setting, one process
# A setting runs in its own process (`python -m <tune module> CHILD_FLAG spec rows`), inside a
# memory-capped cgroup (bench/data/contain.py) when one is available: a setting that runs out
# of memory is killed alone and recorded, and the tune goes on. The process start, imports and
# the ring are set up in the child before its warm-up, outside the timed passes.
# io_tune_filtered runs its settings the same way, through these helpers.
CHILD_FLAG = "--setting-child"
# where the ring-segment cleanup looks (a killed setting's, dead processes'): the readers'
# shared-memory directory; tests point it at a temporary directory (the variable, or
# $BENCH_TUNE_SHM_DIR for a tune started as a separate process)
SHM_DIR = os.environ.get("BENCH_TUNE_SHM_DIR") or sources.SHM_DIR


def _gb(b):
    return b / 2**30 if b is not None else None


def json_default(o):
    return o.item() if hasattr(o, "item") else str(o)


def contained_extra(cont, res, cap=None) -> dict:
    """The containment fields of a setting's rows: its own cap (set from MemAvailable just
    before it started) and its cgroup's peak."""
    if cont is None:
        return {"contained": False}
    cap = (res or {}).get("cap_bytes") or cap
    return {"contained": True, "mem_cap_GiB": _gb(cap),
            "cg_peak_GiB": _gb((res or {}).get("peak_bytes")),
            **({"cg_remove_error": res["remove_error"]} if (res or {}).get("remove_error")
               else {})}


def setting_cap(a) -> int | None:
    """The memory cap for the next setting: MemAvailable now less the margin (the same formula
    as at detection), so what earlier settings or other work hold is not counted twice."""
    return contain.default_cap(a.mem_margin)


def oom_error(res) -> str:
    peak = _gb(res.get("peak_bytes"))
    return (f"OutOfMemory: killed at the memory cap ({_gb(res['cap_bytes']):.1f} GiB"
            + (f"; peak {peak:.1f} GiB" if peak is not None else "") + ")")


def sweep_dead_rings(shm_dir=None) -> tuple[list[str], list[str]]:
    """Remove the ring segments (`shm_dir`, default SHM_DIR; SHM_PREFIX<pid>-...) whose
    creating process is gone, e.g. a setting killed with its driver: (removed, could not
    remove). Segments of live processes are left alone."""
    removed, left = [], []
    pat = re.compile(rf"{re.escape(sources.SHM_PREFIX)}(\d+)-")
    for p in glob.glob(os.path.join(shm_dir or SHM_DIR, glob.escape(sources.SHM_PREFIX) + "*")):
        m = pat.match(os.path.basename(p))
        if not m or contain.pid_alive(int(m.group(1))):
            continue
        try:
            os.unlink(p)
            removed.append(p)
        except OSError:
            left.append(p)
    return removed, left


def sweep_leftover_shm(pid, shm_dir=None) -> list[str]:
    """Remove the ring segments a killed setting process (pid) left in `shm_dir` (default
    SHM_DIR); returns those that could not be removed."""
    left = []
    pre = glob.escape(f"{sources.SHM_PREFIX}{pid}-")
    for p in glob.glob(os.path.join(shm_dir or SHM_DIR, pre + "*")):
        try:
            os.unlink(p)
        except OSError:
            left.append(p)
    return left


def exit_on_sigterm(signum, frame):
    """SIGTERM as an exit, so the driver's cleanup (finally blocks) runs."""
    raise SystemExit(128 + signum)


def child_main(spec_path, rows_path, fn) -> int:
    """A setting's own process: `fn` over the pickled setting, its rows to `rows_path`
    (written whole, then renamed into place)."""
    with open(spec_path, "rb") as f:
        d = pickle.load(f)
    native_import()
    rows = fn(**d)
    tmp = rows_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rows, f, default=json_default)
    os.replace(tmp, rows_path)
    return 0


def run_child(module, spec, base, cg_label, label, out_dir, cont, cap, shm_dir=None,
              tag_rows=True):
    """One setting in its own process (`python -m module CHILD_FLAG ...`, which must call
    child_main), inside a cgroup capped at `cap` when `cont` is given. Returns its rows (each
    with contained_extra when `tag_rows`); a setting killed at the cap is one out-of-memory row
    (`oom`) with its measured peak, a process that died otherwise one error row. A dead
    setting's ring segments are removed (an `unreleased` error row for any that could not be).
    `base` is the start of those rows, `label` names the setting in the printed line."""
    d = tempfile.mkdtemp(prefix=".setting.", dir=out_dir)
    spec_path, rows_path = os.path.join(d, "spec.pkl"), os.path.join(d, "rows.json")
    with os.fdopen(os.open(spec_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        pickle.dump(spec, f)
    argv = [sys.executable, "-m", module, CHILD_FLAG, spec_path, rows_path]
    cg, res, proc = None, None, None
    try:
        if cont is not None:
            cg = cont.cgroup(cg_label, cap)
            proc = cg.popen(argv, cwd=BENCH_ROOT)
        else:
            proc = subprocess.Popen(argv, cwd=BENCH_ROOT)
        rc = proc.wait()
    except Exception as e:  # noqa: BLE001  the setting could not start: its row says why
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        shutil.rmtree(d, ignore_errors=True)
        return [{**base, **contained_extra(cont, None, cap),
                 "error": f"{type(e).__name__}: {e} (the setting's process did not start)"}]
    finally:
        # also on an interrupt while waiting: close kills a contained setting still running
        if cg is not None and cg.proc is not None:
            res = cg.close()
        elif proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
    rows = None
    if os.path.exists(rows_path):
        with open(rows_path) as f:
            rows = json.load(f)
    shutil.rmtree(d, ignore_errors=True)
    extra = contained_extra(cont, res, cap)
    if res and res.get("remove_error"):
        print(f"  WARNING: {res['remove_error']}", flush=True)
    if rows is not None and not (res and res["oom_killed"]):
        return [{**r, **extra} for r in rows] if tag_rows else rows
    # the process died: its readers are gone with it (the cgroup's group kill, or their own
    # parent check), but its ring segments stay in the shared-memory directory until removed
    left = sweep_leftover_shm(proc.pid, shm_dir)
    if res and res["oom_killed"]:
        msg = oom_error(res)
        print(f"  {label}: {msg}", flush=True)
        out = [{**base, **extra, "oom": True, "error": msg}]
    else:
        why = (" (SIGKILL with no memory cap: possibly the kernel's out-of-memory killer)"
               if rc == -9 and cont is None else "")
        out = [{**base, **extra, "error": f"ChildExit: the setting's process exited {rc} "
                                          f"without results{why}"}]
    if left:
        out.append({**base, **extra, "unreleased": True,
                    "error": f"RuntimeError: still held after the kill: {', '.join(left)}"})
    return out


def run_setting(cfg, a, fs, files, footers, iface, cont, system="harness"):
    """sweep_one at `cfg` in its own process (run_child), capped when `cont` is given. A normal
    run's rows are exactly sweep_one's; only a setting that did not finish (killed at its cap,
    or its process dead) gets the containment fields."""
    cap = setting_cap(a) if cont is not None else None
    return run_child(
        "bench.data.io_tune",
        {"cfg": cfg, "args": a, "fs": fs, "files": files, "footers": footers, "iface": iface,
         "system": system, "mem_cap_bytes": cap},
        {**cfg, "system": system}, f"{system}-{cfg['prefetch']}-{cfg['conc']}-{cfg['part_mib']}",
        f"{system} prefetch {cfg['prefetch']} workers {cfg['workers']} conc {cfg['conc']} "
        f"part {cfg['part_mib']}", a.out, cont, cap, tag_rows=False)


SETTING_KEYS = ["prefetch", "workers", "conc", "part_mib"]
# the read knobs both systems must share for a comparison (recorded on every row), as
# effective values: read-ahead as resolved, the columns' overlap as it follows it (or is set),
# the native multivector decoder (multivector only: None elsewhere, so not compared)
KNOB_KEYS = ["read_ahead", "rust_fetch_overlap", "rust_fetch_multivector"]


def novabf_settings(mode, settings, rec):
    """The settings nova-bf is compared at: the recommended one (mode "recommended"), every
    setting of the sweep in its order ("all"), or none."""
    if mode == "all":
        return list(settings)
    return [{k: rec[k] for k in SETTING_KEYS}] if mode == "recommended" and rec else []


def novabf_table(nb_rows, paired_rows, ceiling, within):
    """One row per compared setting (failed ones left out): nova-bf's median beside the median
    of the harness passes run just before it, at exactly that setting. The two are compared
    on their vectors' steady rate (`vector_GBps`, the harness's GBps when its rows have none):
    nova-bf may also fetch an id column the harness does not, so its GBps counts more bytes.
    `below`: nova-bf is more than `within` under that harness median. A setting without a
    steady window on either side is listed but not compared (pct_of_harness None)."""
    harness = {tuple(t[k] for k in SETTING_KEYS): t for t in summarise(paired_rows, SETTING_KEYS)}
    out = []
    for t in summarise(nb_rows, SETTING_KEYS):
        key = tuple(t[k] for k in SETTING_KEYS)
        rs = [r for r in nb_rows if "error" not in r and tuple(r[k] for k in SETTING_KEYS) == key]
        h = harness.get(key)
        mine = t.get("vector_GBps", t["GBps"]) if t.get("steady", True) else None
        theirs = (h.get("vector_GBps", h["GBps"]) if h and h.get("steady", True) else None)
        pct = mine / theirs if mine is not None and theirs else None
        out.append({**t, "io_workers": rs[0]["io_workers"], "novabf_window": rs[0]["novabf_window"],
                    "files_per_s": _median_all(r.get("files_per_s") for r in rs),
                    "process_cores": statistics.median(r["process_cores"] for r in rs),
                    "first_block_s": _median_or_none(r.get("first_block_s") for r in rs),
                    "mem_peak_GB": max((r.get("mem_peak_GB") or 0) for r in rs),
                    "maxrss_GB": max((r.get("maxrss_GB") or 0) for r in rs),
                    "fallbacks": sum(r.get("fallbacks") or 0 for r in rs),
                    "torch_imported": any(r.get("torch_imported") for r in rs),
                    "harness": h, "pct_of_harness": pct,
                    "pct_of_ceiling": (t["GBps"] / ceiling
                                       if ceiling and t["GBps"] is not None else None),
                    "below": pct is not None and pct < 1 - within})
    return out


def novabf_lines(nbt, within):
    """The nova-bf report lines, one per compared setting."""
    out = []
    for t in nbt:
        h = t["harness"]
        hs = ((f"{_mbs(h)}, {h['reader_cores']:.1f} reader cores, first file "
               f"{h['first_block_s'] or 0:.3f} s") if h else "no harness passes")
        out.append(f"  {t['prefetch']} ring slots / {t['workers']} readers, {t['conc']} GETs, "
                   f"{t['part_mib']} MiB: harness {hs}")
        vec = t.get("vector_GBps")
        out.append(f"    nova-bf io_workers {t['io_workers']} (window {t['novabf_window']} files): "
                   + _mbs(t)
                   + (f" (vectors {1000 * vec:.0f} MB/s)" if vec is not None else "")
                   + (f" = {t['pct_of_harness']:.0%} of the harness (vectors)"
                      if t["pct_of_harness"] is not None else
                      (" (not compared: NIC flag)" if t.get("nic_flag") or h.get("nic_flag")
                       else " (not compared: no steady window)") if h else "")
                   + (f", {t['pct_of_ceiling']:.0%} of the ceiling" if t["pct_of_ceiling"] else "")
                   + (f"; {t['files_per_s']:.1f} files/s" if t["files_per_s"] is not None else "")
                   + f"; {t['process_cores']:.1f} cores"
                   + (f"; first file {t['first_block_s']:.3f} s" if t["first_block_s"] is not None
                      else "")
                   + f"; max RSS {t['maxrss_GB']:.1f} GB; fallbacks {t['fallbacks']}"
                   + ("  BELOW THE HARNESS" if t["below"] else ""))
    return out


def _mbs(t):
    """A summarised setting's `median [min, max]` MB/s, or its whole-pass median marked as
    such when it has no steady window (or a NIC-flagged one)."""
    if t.get("nic_flag"):
        g = t.get("GBps_nic_flagged")
        return ("NIC FLAG" + (f" ({1000 * g:.0f} MB/s, not ranked)" if g is not None
                              else " (not ranked)"))
    if t.get("GBps") is None:
        wp = t.get("GBps_pass")
        return ("no steady window" + (f" (whole pass {1000 * wp:.0f} MB/s, not ranked)"
                                      if wp is not None else ""))
    return (f"{1000 * t['GBps']:.0f} MB/s [{1000 * t['GBps_min']:.0f}, "
            f"{1000 * t['GBps_max']:.0f}]")


def steady_warnings(rows, what="pass(es)"):
    """One warning naming the passes that had no steady window (GBps blank; their settings
    are listed but never ranked, recommended or compared)."""
    bad = [r for r in rows if "error" not in r and r.get("steady") is False]
    if not bad:
        return []
    return [f"{len(bad)} {what} had no steady window ({bad[0].get('steady_why')}): their "
            "GBps is left blank and their settings are not ranked, recommended or compared "
            "(the whole pass is in GBps_pass); use more files (--max-files / --min-pass-s) "
            "or fewer --steady-min-waves"]


def novabf_warnings(nbt, within):
    return [f"nova-bf's reader is {1 - t['pct_of_harness']:.0%} below the harness at "
            f"{t['prefetch']} ring slots / {t['workers']} readers / {t['conc']} GETs / "
            f"{t['part_mib']} MiB (vectors' steady rate "
            f"{1000 * t.get('vector_GBps', t['GBps']):.0f} vs "
            f"{1000 * t['harness'].get('vector_GBps', t['harness']['GBps']):.0f} "
            f"MB/s, harness then nova-bf, never together; more than --within {within:.0%}; read alone, an upper "
            "bound of its in-search read speed)"
            for t in nbt if t["below"]]


# ---------------------------------------------------------------- 3. report
def summarise(rows, keys):
    """One row per setting (grouped by `keys`): median, min and max GB/s over its passes,
    a setting with any error row left out. A setting with any pass without a steady window,
    or with a pass whose steady rate the NIC contradicts (steady_nic_excluded; a pass only
    flagged, steady_nic_flag within NIC_MARGIN, still counts), is `steady` False
    with GBps / GBps_min / GBps_max / files_per_s None (never ranked, see ranked); the flagged
    passes' median stays in GBps_nic_flagged and their flag in `nic_flag`, for the report.
    GBps_pass (the whole-pass median) is kept for every setting."""
    failed = {tuple(r[k] for k in keys) for r in rows if "error" in r}
    groups = {}
    for r in rows:
        k = tuple(r[k] for k in keys)
        if k not in failed:   # a setting that failed part-way counts as failed, passes and all
            groups.setdefault(k, []).append(r)
    res = []
    for k, rs in groups.items():
        nic_flag = next((r["steady_nic_flag"] for r in rs if r.get("steady_nic_excluded")),
                        None)
        steady = (all(r.get("steady", True) and r.get("GBps") is not None for r in rs)
                  and nic_flag is None)
        g = [r["GBps"] for r in rs] if steady else None
        res.append({**dict(zip(keys, k)), "n": len(rs),
                    "GBps": statistics.median(g) if steady else None,
                    "GBps_min": min(g) if steady else None,
                    "GBps_max": max(g) if steady else None,
                    "GBps_pass": _median_or_none(r.get("GBps_pass") for r in rs),
                    "wall_s": statistics.median(r["wall_s"] for r in rs),
                    "steady": steady,
                    **({"steady_why": next(r.get("steady_why") for r in rs
                                           if r.get("steady") is False)} if not steady
                       and any(r.get("steady") is False for r in rs) else {}),
                    **({"nic_flag": nic_flag,
                        "GBps_nic_flagged": _median_or_none(r.get("GBps") for r in rs)}
                       if nic_flag else {}),
                    **({"vector_GBps": _median_all(r.get("vector_GBps") for r in rs)}
                       if "vector_GBps" in rs[0] else {}),
                    **{k: rs[0][k] for k in ("downloads", "window", "reader_procs",
                                             *KNOB_KEYS) if k in rs[0]},
                    **({"readers": rs[0]["readers"], "ring_GB": rs[0]["ring_GB"],
                        "reader_cores": statistics.median(r["reader_cores"] or 0 for r in rs),
                        "files_per_s": _median_all(r.get("files_per_s") for r in rs),
                        "mem_peak_GB": max((r.get("mem_peak_GB") or 0) for r in rs),
                        "mem_base_GB": min((r.get("mem_base_GB") or 0) for r in rs),
                        "first_block_s": _median_or_none(r.get("first_block_s") for r in rs)}
                       if "ring_GB" in rs[0] else {})})
    return res


def _median_or_none(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def _median_all(xs):
    """The median, or None when any value is missing (a pass without a steady window)."""
    xs = list(xs)
    return statistics.median(xs) if xs and all(x is not None for x in xs) else None


def ranked(table):
    """The settings a recommendation, a ceiling or a comparison may use: those with a steady
    window in every pass (summarise)."""
    return [t for t in table if t.get("steady", True) and t.get("GBps") is not None]


def ceiling_of(ftable):
    """The network ceiling: the best steady floor setting's median GB/s (its steady window,
    as the pipeline's GBps); None without one."""
    return max((t["GBps"] for t in ranked(ftable)), default=None)


def ceiling_pass_of(ftable):
    """The whole-pass ceiling: the best floor setting's whole-pass median (start-up and drain
    included), recorded beside the steady ceiling; None without a floor."""
    return max((t["GBps_pass"] for t in ftable if t.get("GBps_pass") is not None),
               default=None)


def experiment_knobs(t):
    """The experiment knobs that express a setting: its readers (min(prefetch, workers)) are
    io.files_in_flight and nova-bf's io_workers; its ring slots (prefetch) are
    io.window_per_reader x readers, so window_per_reader is None when the slots are not a whole
    multiple of the readers (no `io:` expresses that setting)."""
    slots = t["prefetch"]
    readers = min(slots, t.get("workers") or slots)
    return {"files_in_flight": readers, "slots": slots,
            "window_per_reader": slots // readers if slots % readers == 0 else None}


def knob_lines(t, range_scope, modality="dense"):
    """The recommendation in each system's own knobs (see the module docstring)."""
    k = experiment_knobs(t)
    r, s, w, c, m = k["files_in_flight"], k["slots"], k["window_per_reader"], t["conc"], t["part_mib"]
    exp = (f"  experiment io: files_in_flight: {r}, window_per_reader: {w}, gets: {c}, "
           f"part_mib: {m}" if w else
           f"  experiment io: NOT EXPRESSIBLE: {s} ring slots over {r} readers is not a whole "
           "number of slots per reader (io.window_per_reader)")
    return ([exp,
            f"  harness: --read-mode native --prefetch {s} --workers {r} "
            f"--range-concurrency {c} --range-scope {range_scope} --range-mib {m}",
            f"  nova-bf params: io_workers: {r}, rust_fetch_{NOVABF_NATIVE_KEY[modality]}: true, "
            f"rust_fetch_concurrency: {c}, rust_fetch_part_mib: {m} (nova-bf's own window is "
            f"2 x io_workers = {2 * r} files, not the {t.get('window') or s} ring slots "
            "measured here)"]
           + ([f"  read-ahead on (NOVA_BF_IO_READ_AHEAD): {r} downloads, "
               f"{t.get('reader_procs')} reader processes, a {t.get('window')}-slot ring"]
              if t.get("read_ahead") else []))


def cost(t):
    """How costly a setting is, from what it runs with: files in flight (its ring's slots,
    `window`), then GETs, concurrent downloads, part size; the nominal prefetch and workers
    only break ties, so the order never depends on the table's."""
    return (t.get("window") or t["prefetch"], t["conc"], t.get("downloads") or t["readers"],
            t["part_mib"], t["prefetch"], t.get("workers") or 0)


def recommend(table, need, within, ceiling=None, mem_cap=None, passes=None):
    """The cheapest setting whose median reaches the bar; returns (setting, bar GB/s, basis).

    Only settings with all `passes` timed passes (when given) and whose measured peak memory
    stays under `mem_cap` GB count. With `need` (a
    GPU rate) the bar is `need` (basis "gpu"; nothing reaches it: the fastest, so the verdict
    can say NOT SUSTAINED). Otherwise bar = (1 - within) x min(ceiling, best median): within
    `within` of the best achieved, capped by the network ceiling when that reads lower (basis
    "ceiling", else "best"). A higher ceiling never lowers the bar, so it never makes the pick
    cheaper, and the pick never costs more than with no ceiling at all. Settings without a
    steady window in every pass are skipped (ranked): their rate is not comparable."""
    table = ranked(table)
    if passes:
        table = [t for t in table if t["n"] == passes]
    if mem_cap:
        table = [t for t in table if (t.get("mem_peak_GB") or 0) <= mem_cap]
    if not table:
        return None, None, None
    if need:
        ok = [t for t in table if t["GBps"] >= need]
        return (min(ok, key=cost) if ok else max(table, key=lambda t: t["GBps"])), need, "gpu"
    best = max(t["GBps"] for t in table)
    capped = ceiling is not None and ceiling < best
    bar = (1 - within) * (ceiling if capped else best)
    ok = [t for t in table if t["GBps"] >= bar]
    return min(ok, key=cost), bar, "ceiling" if capped else "best"


FLOOR_BELOW = ("floor read below the pipeline: ceiling likely under-measured; the pick is based "
               "on it")
FLOOR_NONE = "every floor setting failed: no network ceiling; the bar is the best median's"
FLOOR_UNSTEADY = ("no floor setting had a steady window in every pass: no network ceiling; the "
                  "bar is the best median's")


def floor_warnings(no_floor, floor_rows, ceiling, table):
    """What to shout about the floor: every floor setting failed, none had a steady window,
    or the (steady) ceiling it measured reads below the best steady pipeline median
    (impossible for a true ceiling)."""
    out = []
    ok = [r for r in floor_rows if "error" not in r]
    if not no_floor and floor_rows and not ok:
        out.append(FLOOR_NONE)
    elif not no_floor and ok and ceiling is None:
        out.append(FLOOR_UNSTEADY)
    best = max((t["GBps"] for t in ranked(table or [])), default=None)
    if ceiling is not None and best is not None and ceiling < best:
        out.append(f"{FLOOR_BELOW} ({1000 * ceiling:.0f} < {1000 * best:.0f} MB/s)")
    return out


def close_calls(table, bar, band=0.0, mem_cap=None, passes=None):
    """The settings whose median is within their own pass-to-pass spread (max - min) of the
    bar, or within `band` x bar of it (close_band: a single-pass screen has no spread):
    another run could put them on the other side of it. Only the settings recommend could
    pick count: ranked, with all `passes` timed passes (when given) and a peak memory under
    `mem_cap` GB (when given)."""
    table = ranked(table)
    if passes:
        table = [t for t in table if t["n"] == passes]
    if mem_cap:
        table = [t for t in table if (t.get("mem_peak_GB") or 0) <= mem_cap]
    return [t for t in table
            if abs(t["GBps"] - bar) <= max(t.get("GBps_max", t["GBps"])
                                           - t.get("GBps_min", t["GBps"]), band * bar)]


def close_call_head(band):
    """The report's close-call line's lead: what made them close calls."""
    return ("close call (median within its own pass spread of the bar"
            + (f", or within {band:.0%} of it: a single pass has no spread" if band else "")
            + "; refine these): ")


def format_table(table, ceiling, n_files, mem_cap=None, bar=None, band=0.0, passes=None):
    """The sweep table, fastest first: one line per setting (its ring slots, --prefetch, and
    reader processes) with its median, min and max MB/s
    over the passes (steady windows), % of the network ceiling (steady too), files read per
    pass and median wall seconds. Settings without a steady window come last, MB/s blank,
    marked as not ranked."""
    close = ({id(t) for t in close_calls(table, bar, band, mem_cap, passes)}
             if bar is not None else set())
    out = [f"{'ring slots':>15} {'gets':>5} {'part_mib':>8} {'readers':>7} {'MB/s':>7} "
           f"{'min':>7} {'max':>7} {'% ceiling':>9} {'files':>5} {'wall s':>7} {'mem peak GB':>11}"]

    def mb(x):
        return f"{1000 * x:7.0f}" if x is not None else f"{'-':>7}"
    for t in sorted(table, key=lambda t: (t.get("GBps") is None, -(t.get("GBps") or 0))):
        steady = t.get("GBps") is not None
        pct = f"{100 * t['GBps'] / ceiling:.0f} %" if ceiling and steady else "-"
        over = mem_cap and (t.get("mem_peak_GB") or 0) > mem_cap
        # the ring's actual slots (read-ahead widens it past --prefetch); readers = downloads
        slots = t.get("window") or t["prefetch"]
        out.append(f"{slots:>15} {t['conc']:>5} {t['part_mib']:>8} {t['readers']:>7} "
                   f"{mb(t['GBps'])} {mb(t.get('GBps_min', t['GBps']))} "
                   f"{mb(t.get('GBps_max', t['GBps']))} {pct:>9} {n_files:>5} "
                   f"{t['wall_s']:7.2f} {t['mem_peak_GB'] or 0:11.1f}"
                   + ("  OVER MEMORY CAP" if over else "") + ("  close call" if id(t) in close else "")
                   + ("" if steady else
                      f"  NIC FLAG, not ranked ({t['nic_flag']})" if t.get("nic_flag") else
                      "  NO STEADY WINDOW, not ranked"
                      + (f" (whole pass {1000 * t['GBps_pass']:.0f} MB/s)"
                         if t.get("GBps_pass") is not None else "")))
    return out


def novabf_min_files(io_workers, waves):
    """The files one pass of nova-bf's own reader at `io_workers` must read for a steady
    window of `waves` waves: (2 + waves) x its files in flight (steady_k as its reader runs:
    2 x io_workers with read-ahead, else io_workers). Read-ahead is counted unless
    $NOVA_BF_IO_READ_AHEAD sets it off."""
    ahead = sources.read_ahead_setting() is not False
    return (2 + waves) * steady_k(io_workers, 2 * io_workers, ahead)


def min_pick(most, waves, min_files, split=False, novabf=None):
    """The fewest files a tune picks: the fill, the steady window's `waves` and the drain
    at the largest files in flight (setting_min_files at `most` downloads; read-ahead counted
    unless it is set off, so its window of 2 x downloads; `split`: the filtered reader
    split's extra reader processes), and at least `min_files`. `novabf`: the largest
    io_workers nova-bf's own reader is swept at (None: not swept), whose steady window
    (novabf_min_files) the files must cover too."""
    most_cfg = {"prefetch": most, "workers": most}
    ahead = sources.read_ahead_setting() is not False
    nb = novabf_min_files(novabf, waves) if novabf else 0
    return max(setting_min_files(most_cfg, waves, split, ahead), nb, min_files)


def short_pass_warnings(n_files, min_files, n_available, needs=None, waves=None):
    """Warnings about too few files per pass, before anything runs.

    `needs`: {setting label: the files one pass of it must read for a steady window of
    `waves` waves (setting_min_files)}. A setting needing more than `n_files` has no steady
    window in any pass and is never ranked: one loud warning names those settings and the
    --max-files that gives them one (or says the corpus, `n_available` files, is too short).
    And a warning when --max-files cut the files below `min_files` while the corpus had
    more: each pass then holds few waves and its steady rate rests on few receipts."""
    out = []
    short = {k: v for k, v in (needs or {}).items() if v > n_files}
    if short:
        top = max(short.values())
        fix = (f"use --max-files {top} (or more)" if top <= n_available else
               f"the corpus has only {n_available} files: use fewer --steady-min-waves or drop "
               "these settings")
        out.append(f"{n_files} files per pass is TOO FEW for {len(short)} setting(s), which get "
                   f"no steady window of {waves} wave(s) and will NOT BE RANKED: "
                   + ", ".join(f"{k} (needs {v})" for k, v in short.items()) + f"; {fix}")
    if n_files < min(min_files, n_available):
        out.append(f"{n_files} files per pass, fewer than the {min_files} a tune of this many "
                   "passes picks (--steady-min-files): each steady rate rests on few waves; use "
                   "more files for a confirm run")
    return out


def pick_files(files, max_files, min_pass_s, line_gbps, min_count, min_files=0):
    """The files to tune on and why: the first `max_files` when given; else with `min_files`
    (--min-files) the first max(min_files, min_count) files; else the shortest prefix
    whose bytes take `min_pass_s` seconds at the line rate, and at least `min_count` files (the
    fill, the steady window's waves and the drain of the largest files in flight); else all."""
    if max_files:
        return files[:max_files], f"max_files {max_files}"
    if min_files:
        n = min(len(files), max(min_files, min_count))
        return files[:n], (f"{n} files: --min-files {min_files}"
                           + (f", raised to the {min_count} the largest setting's steady window "
                              "needs" if min_count > min_files else ""))
    if min_pass_s:
        need, got, n = line_gbps * 1e9 * min_pass_s, 0, 0
        for r in files:
            if got >= need:
                break
            got += r.size
            n += 1
        n = min(len(files), max(n, min_count))
        return files[:n], (f"{n} files: a pass of at least {min_pass_s:g} s at {line_gbps:g} GB/s "
                           f"(object bytes), and at least {min_count} files")
    return files, "all files"


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", nargs="?", default=None,
                    help="parquet file or directory; local path or s3://bucket/prefix "
                         "(default: the --config's corpus.path)")
    ap.add_argument("--config", default=None,
                    help="a nova-bf YAML: corpus path, include/exclude, dense_column, side "
                         "columns and its I/O params (flags override it)")
    ap.add_argument("--column", default=None, help="the vector column (default: embedding)")
    ap.add_argument("--modality", choices=sorted(CODECS), default=None,
                    help="the read path timed: the harness legs' for this modality (default: "
                         "the --config's searches' if they are all one vector type, else dense)")
    ap.add_argument("--recursive", action="store_true",
                    help="list *.parquet recursively (always on with --config, as nova-bf)")
    ap.add_argument("--include", default=None, help="regex the full path must match")
    ap.add_argument("--exclude", default=None, help="regex that drops a path")
    ap.add_argument("--max-files", type=int, default=0,
                    help="tune on the first N files (path order); 0 = --min-pass-s decides, "
                         "else all")
    ap.add_argument("--min-files", type=int, default=0, metavar="N",
                    help="with no --max-files: the first N files, or more when the largest "
                         "setting's steady window (or --steady-min-files) needs more; "
                         "--min-pass-s is then not used")
    ap.add_argument("--min-pass-s", type=float, default=0,
                    help="with no --max-files: the fewest files whose bytes take this many "
                         "seconds at the line rate (and three waves of the largest files in "
                         "flight); 0 = all files")
    ap.add_argument("--line-gbps", type=float, default=None,
                    help="the NIC line rate for --min-pass-s (default: this instance type's, "
                         "else the paper node's)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", type=int, default=3,
                    help="timed passes per setting, floor included (the median counts)")
    ap.add_argument("--steady-min-waves", type=int, default=None, metavar="W",
                    help="waves of k files (k = concurrent downloads) a pass's steady window "
                         "must hold, else the pass has no steady rate (N >= (2 + W) k files); "
                         f"default {STEADY_MIN_WAVES} with two or more --passes (refine / "
                         f"confirm), {STEADY_MIN_WAVES_SCREEN} for a single-pass screen (it has "
                         "no other pass to average its window's noise with)")
    ap.add_argument("--steady-min-files", type=int, default=None, metavar="N",
                    help="with no --max-files, pick at least N files, so a pass holds many "
                         f"waves; default {STEADY_MIN_FILES} with two or more --passes, "
                         f"{STEADY_MIN_FILES_SCREEN} for a single-pass screen. A --max-files "
                         "below it runs, with a warning")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed of the random order the settings run in (default: a fresh one, "
                         "recorded)")
    ap.add_argument("--point", type=int, nargs="+", action="append", default=[],
                    metavar="N",
                    help="one more setting swept besides the grid (repeatable): FILES_IN_FLIGHT "
                         "GETS PART_MIB [WINDOW_PER_READER], an experiment io point (readers = "
                         "FILES_IN_FLIGHT, ring slots = WINDOW_PER_READER x that, default 1)")
    ap.add_argument("--warmup-files", type=int, default=4,
                    help="untimed files read by each setting first")
    ap.add_argument("--prefetch", type=int, nargs="+", default=[4, 8, 16, 32],
                    help="files in flight (== nova-bf io_workers)")
    ap.add_argument("--workers", type=int, nargs="+", default=[0],
                    help="reader processes cap; 0 = one per file in flight (readers = "
                         "min(prefetch, workers))")
    ap.add_argument("--conc", type=int, nargs="+", default=[512, 1024],
                    help="ranged GETs in flight in TOTAL (split across readers)")
    ap.add_argument("--part-mib", type=int, nargs="+", default=[16], help="GET size, MiB")
    ap.add_argument("--cpu-thread-count", type=int, default=0,
                    help="Arrow decode pool total (0 = default; native decode uses rust_fetch's own)")
    ap.add_argument("--io-thread-count", type=int, default=0)
    ap.add_argument("--reader-pool", choices=sources.READER_POOLS, default="split")
    ap.add_argument("--range-scope", choices=sources.RANGE_SCOPES, default="total",
                    help="total = --conc is shared by the reader processes (the legs' default); "
                         "per-file = each reader gets it")
    ap.add_argument("--extra-slots", type=int, default=0,
                    help="ring slots beyond files in flight + 1: one per overlapped GPU copy "
                         "direction the legs use (their ring is that much larger)")
    ap.add_argument("--no-floor", action="store_true", help="skip the network-ceiling step")
    ap.add_argument("--floor-files", type=int, nargs="+", default=None,
                    help="files in flight for the floor (default: the --prefetch values)")
    ap.add_argument("--region", default=None,
                    help="S3 region for the floor's client (default: pyarrow's resolved one)")
    gpu = ap.add_mutually_exclusive_group()
    gpu.add_argument("--gpu-rate", type=float, default=None,
                     help="GB/s of column bytes the GPU consumes (engine time only)")
    gpu.add_argument("--gpu-rate-from", default=None,
                     help="harness CSV or nova-bf log of a finished run to read that rate from "
                          "(for nova-bf: its compute-stage rate, see gpu_rate_from)")
    ap.add_argument("--headroom", type=float, default=0.15,
                    help="with a GPU rate: require I/O >= rate x (1 + headroom)")
    ap.add_argument("--within", type=float, default=0.03,
                    help="without one: cheapest setting within this fraction of the network "
                         "ceiling (else of the best setting seen)")
    ap.add_argument("--close-band", type=float, default=None, metavar="F",
                    help="a setting within its own pass spread of the bar, or within F x the "
                         "bar, is a close call (refine those). Default: "
                         f"{SCREEN_CLOSE_BAND:g} for a single-pass screen, 0 with two or more "
                         "--passes (their spread decides). A screen has no spread, and one "
                         "pass's steady rate is itself noisy (each end of its window is one "
                         "wave's mean receipt time) by about this much, so a setting a screen "
                         "reads within it of the bar may truly be on either side; a narrower "
                         "band (e.g. --within's) would leave such settings unrefined")
    ap.add_argument("--novabf-config", default=None,
                    help="the nova-bf config to time nova-bf's own reader with (default: "
                         "--config); its ${NOVABF_*} come from the environment, the io ones "
                         "from each setting")
    ap.add_argument("--novabf-points", choices=["recommended", "all", "none"],
                    default="recommended",
                    help="where nova-bf's own reader is timed: the recommended setting, every "
                         "setting of the sweep, or nowhere")
    ap.add_argument("--iface", default=None, help="NIC to count bytes on (default route's)")
    ap.add_argument("--mem-margin", type=float, default=0.15,
                    help="never recommend a setting whose measured peak memory leaves less "
                         "than this fraction of RAM free (the engine and queries need room too)")
    return ap


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == CHILD_FLAG:
        return child_main(argv[1], argv[2], sweep_one)
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.steady_min_waves is not None and a.steady_min_waves < 1:
        ap.error("--steady-min-waves must be at least 1")
    a.steady_min_waves = steady_min_waves(a.passes, a.steady_min_waves)
    a.steady_min_files = steady_min_files(a.passes, a.steady_min_files)
    if a.close_band is not None and not 0 <= a.close_band < 1:
        ap.error(f"--close-band {a.close_band}: a fraction in [0, 1)")
    a.close_band = close_band(a.passes, a.close_band)
    for pt in a.point:
        if len(pt) not in (3, 4) or min(pt) < 1:
            ap.error(f"--point {' '.join(map(str, pt))}: FILES_IN_FLIGHT GETS PART_MIB "
                     "[WINDOW_PER_READER], positive integers")
    os.makedirs(a.out, exist_ok=True)
    iface = a.iface or default_iface()
    nb = from_nova_bf_config(a.config) if a.config else None
    a.novabf_config = a.novabf_config or a.config
    if nb:
        a.corpus = a.corpus or nb["corpus"]
        a.column = a.column or nb["column"]
        a.modality = a.modality or nb["modality"]
        a.include = a.include if a.include is not None else nb["include"]
        a.exclude = a.exclude if a.exclude is not None else nb["exclude"]
        a.recursive = True
        # the config's own setting is always one of the swept points
        a.prefetch = sorted(set(a.prefetch) | {nb["io_workers"]})
        a.conc = sorted(set(a.conc) | {nb["conc"]})
        a.part_mib = sorted(set(a.part_mib) | {nb["part_mib"]})
    if not a.corpus:
        ap.error("give a corpus or --config")
    a.column = a.column or "embedding"
    a.modality = a.modality or "dense"

    # the settings: the grid, plus the extra points; run in a seeded random order (floor too),
    # so a drift in the network over the tune does not always land on the same settings
    settings = []
    for p, wk, c, m in itertools.product(a.prefetch, a.workers, a.conc, a.part_mib):
        settings.append({"prefetch": p, "workers": wk or p, "conc": c, "part_mib": m})
    for p, c, m, *w in a.point:
        cfg = {"prefetch": p * (w[0] if w else 1), "workers": p, "conc": c, "part_mib": m}
        if cfg not in settings:
            settings.append(cfg)
    floor_files = sorted(set(a.floor_files or [t["prefetch"] for t in settings]))
    if a.seed is None:
        a.seed = random.SystemRandom().randrange(2**31)
    rng = random.Random(a.seed)
    rng.shuffle(settings)
    rng.shuffle(floor_files)

    native_import()
    fs, files = list_parquet(a.corpus, recursive=a.recursive)
    n_listed = len(files)
    files = filter_files(files, a.include, a.exclude)
    if not files:
        raise SystemExit(f"no files left after include={a.include!r} exclude={a.exclude!r}")
    itype = instance_type()
    line = LINE_RATE_GBPS.get(itype or "")
    line_rate = a.line_gbps or line or LINE_RATE_GBPS[DEFAULT_NODE]
    most = max([t["prefetch"] for t in settings] + floor_files)
    # nova-bf's io_workers at each setting it may be compared at
    nb_workers = (sorted({novabf_point(t)["readers"] for t in settings})
                  if a.novabf_config and a.novabf_points != "none" else [])
    n_avail = len(files)   # after include / exclude
    files, files_rule = pick_files(files, a.max_files, a.min_pass_s, line_rate,
                                   min_pick(most, a.steady_min_waves, a.steady_min_files,
                                            novabf=max(nb_workers, default=None)),
                                   a.min_files)
    native_url(fs, files[0].path)  # local or plain s3:// only (refused otherwise)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(32) as ex:  # one small read per file, in parallel
        footers = dict(zip((r.path for r in files),
                           ex.map(lambda r: read_footer(fs, r.path, a.column), files)))
    f0 = footers[files[0].path]
    total = sum(r.size for r in files)
    # settings that run alike under read-ahead (the window becomes max(prefetch, 2 x
    # downloads)) run once
    ahead = sources.resolve_read_ahead(f0, ())["on"]
    settings, collapsed = collapse_settings(settings, len(files), read_ahead=ahead)
    a.read_ahead_resolved, a.collapsed = ahead, collapsed
    if a.modality != "dense" and CODECS[a.modality].block_bytes(f0, None) is None:
        raise SystemExit(f"--modality {a.modality}: {files[0].path}: column {a.column!r} is not "
                         f"a {a.modality} column ({f0.value_type})")
    shape = {"dense": f"d={f0.dim}", "sparse": f"<= {f0.sparse_nnz} nonzeros",
             "multivector": f"<= {f0.mv_values} token values"}[a.modality]
    head = (f"{a.modality} corpus {a.corpus}: {len(files)} files, {total / 1e9:.2f} GB, column "
            f"{a.column!r} {shape}, {f0.num_rows} rows / {f0.num_row_groups} row group(s) in "
            f"the first file; footers {time.perf_counter() - t0:.1f} s; host {itype or '?'} "
            f"({os.cpu_count()} CPUs{f', NIC {line} GB/s' if line else ''}; "
            f"OMP_NUM_THREADS {os.environ.get('OMP_NUM_THREADS', 'unset')})")
    head += (f"\n  selected {len(files)} of {n_listed} listed files (include={a.include!r} "
             f"exclude={a.exclude!r}; {files_rule})"
             f"\n  order: seed {a.seed}; floor files in flight {floor_files}; settings "
             + ", ".join(f"{t['prefetch']}/{t['conc']}/{t['part_mib']}" for t in settings)
             + f"\n  read knobs: read-ahead {'on' if ahead else 'off'} "
               f"({sources.READ_AHEAD_ENV}={os.environ.get(sources.READ_AHEAD_ENV, '') or 'auto'})"
               f", filter-column overlap {sources.native_overlap_setting()} (auto follows "
               "read-ahead; each row's rust_fetch_overlap)"
             + f"\n  steady window: at least {a.steady_min_waves} wave(s) of k files (k = files "
               "in flight) between the fill and the drain (--steady-min-waves), rate = its "
               "bytes over the gap between its end waves' mean receipt times; NIC-checked"
             + ("".join(f"\n  collapsed (runs as {k['prefetch']}/{k['workers']}/{k['conc']}/"
                        f"{k['part_mib']} under read-ahead): {t['prefetch']}/{t['workers']}/"
                        f"{t['conc']}/{t['part_mib']}" for t, k in collapsed)))
    if nb:
        native = f"rust_fetch_{NOVABF_NATIVE_KEY[a.modality]}"  # the tuned modality's switch
        head += (f"\n  config {a.config}: searches {', '.join(nb['vector_types'])}; config I/O "
                 f"io_workers {nb['io_workers']}, rust_fetch {nb['conc']} GETs / "
                 f"{nb['part_mib']} MiB parts ({native} {nb[native]})")
        if len(nb["vector_types"]) > 1:
            head += (f"\n  NOTE: the config searches {'/'.join(nb['vector_types'])}; the sweep "
                     f"reads the {a.modality} column {a.column!r} only")
        if nb["side_columns"]:
            side = side_column_bytes(fs, files, nb["side_columns"])
            col = sum(footers[r.path].column_bytes for r in files)
            head += (f"\n  side columns nova-bf also fetches: "
                     + ", ".join(f"{k} {v / 1e9:.3f} GB" for k, v in side.items())
                     + f" = {sum(side.values()) / max(col, 1):.1%} of the vector column "
                     "(not read by the sweep)")

    # memory containment: one capped cgroup per setting, or a loud fallback
    cont, why_not = contain.detect(contain.default_cap(a.mem_margin))
    # each setting's (and floor setting's) files for a steady window, as it will run
    needs = {f"{t['prefetch']}/{t['workers']}/{t['conc']}/{t['part_mib']}":
             setting_min_files(t, a.steady_min_waves, read_ahead=ahead) for t in settings}
    needs.update({f"floor {nf} in flight": (2 + a.steady_min_waves) * nf
                  for nf in ([] if a.no_floor else sorted(floor_files))})
    needs.update({f"nova-bf {w} io_workers": novabf_min_files(w, a.steady_min_waves)
                  for w in nb_workers})
    pre_warnings = short_pass_warnings(len(files), a.steady_min_files, n_avail, needs,
                                       a.steady_min_waves)
    for w in pre_warnings:
        print("WARNING: " + w, file=sys.stderr, flush=True)
    if cont is None:
        pre_warnings.append(
            f"MEMORY CONTAINMENT UNAVAILABLE ({why_not}): settings run UNCAPPED (one process "
            "each), guarded only by the ring + reader memory estimate; a setting that runs out "
            "of memory can take this tune or the node's agents with it")
        print("WARNING: " + pre_warnings[-1], file=sys.stderr, flush=True)
    # what an earlier tune whose driver died (e.g. SIGKILLed) left: its capped cgroups (with
    # any setting still running in them) and its ring segments
    if cont is not None:
        gone, errs = cont.sweep_stale()
        for p in gone:
            print(f"killed and removed a stale tune cgroup {p}", flush=True)
        pre_warnings += [f"stale tune cgroup: {e}" for e in errs]
    gone, left = sweep_dead_rings()
    for p in gone:
        print(f"removed a dead process's ring segment {p}", flush=True)
    pre_warnings += [f"a dead process's ring segment could not be removed: {p}" for p in left]
    head += ("\n  memory: " + (cont.describe() if cont is not None else
                               f"NOT CONTAINED ({why_not})"))
    print(head, flush=True)

    # a driver leaving early (an exception, Ctrl-C, SIGTERM) kills and removes the setting
    # cgroups it made; a SIGKILLed one is cleaned by the next tune's sweep above
    old_term = signal.signal(signal.SIGTERM, exit_on_sigterm)
    try:
        return _run(a, nb, settings, floor_files, fs, files, footers, iface, itype, line,
                    line_rate, total, files_rule, head, cont, why_not, pre_warnings)
    finally:
        signal.signal(signal.SIGTERM, old_term)
        if cont is not None:
            for e in cont.kill_all():
                print(f"WARNING: {e}", file=sys.stderr, flush=True)


def _run(a, nb, settings, floor_files, fs, files, footers, iface, itype, line, line_rate,
         total, files_rule, head, cont, why_not, pre_warnings):
    """main's measurements and report, once the files, settings and containment are known."""
    floor_rows = []
    if not a.no_floor:
        print("network ceiling (whole-object downloads, no decode):", flush=True)
        floor_rows = floor(files, fs, floor_files, max(t["conc"] for t in settings),
                           max(t["part_mib"] for t in settings), a.passes, iface, a.region,
                           a.mem_margin, a.steady_min_waves)
        write_rows(os.path.join(a.out, "floor.csv"), floor_rows)

    print("reader pipeline (fetch + decode into the ring, consumer does nothing; one process "
          "per setting):", flush=True)
    sweep_rows = []
    for cfg in settings:
        sweep_rows += run_setting(cfg, a, fs, files, footers, iface, cont)
        write_rows(os.path.join(a.out, "sweep.csv"), sweep_rows)   # rewritten each step

    need_src = None
    gpu_rate = a.gpu_rate
    if a.gpu_rate_from:
        gpu_rate, need_src = gpu_rate_from(a.gpu_rate_from), a.gpu_rate_from
    need = gpu_rate * (1 + a.headroom) if gpu_rate else None
    table = summarise(sweep_rows, ["prefetch", "workers", "conc", "part_mib"])
    ftable = summarise(floor_rows, ["files_in_flight", "conc", "part_mib"])
    _, mem_total = mem_used_gb()
    mem_cap = mem_total * (1 - a.mem_margin) if mem_total else None
    ceiling, ceiling_pass = ceiling_of(ftable), ceiling_pass_of(ftable)
    rec, target, basis = recommend(table, need, a.within, ceiling, mem_cap, a.passes)
    close = (close_calls(table, target, a.close_band, mem_cap, a.passes)
             if rec and basis != "gpu" else [])
    warnings = pre_warnings + floor_warnings(a.no_floor, floor_rows, ceiling, table)
    warnings += steady_warnings(floor_rows, "floor pass(es)") + steady_warnings(sweep_rows)
    warnings += nic_warnings(floor_rows, "floor pass(es)") + nic_warnings(sweep_rows)

    nb_rows, paired_rows, nbt = [], [], []
    if a.novabf_config and a.novabf_points != "none":
        cmp = novabf_settings(a.novabf_points, settings, rec)
        if cmp:
            print("harness vs nova-bf's own reader (read_corpus, consumer does nothing), the "
                  "harness first, then nova-bf once the harness's memory is released:",
                  flush=True)
        for cfg in cmp:
            h, n = compare_one(cfg, a, fs, files, footers, iface, cont)
            paired_rows += h
            nb_rows += n
        if nb_rows:
            write_rows(os.path.join(a.out, "sweep.csv"), sweep_rows + paired_rows + nb_rows)
        nbt = novabf_table(nb_rows, paired_rows, ceiling, a.within)
        warnings += novabf_warnings(nbt, a.within) + steady_warnings(paired_rows + nb_rows)
        warnings += nic_warnings(paired_rows + nb_rows)
    n_oom = sum(1 for r in sweep_rows + paired_rows + nb_rows if r.get("oom"))
    if n_oom:
        warnings.append(f"{n_oom} setting(s) ran out of memory at the cap (recorded, not "
                        "recommended; see sweep.csv)")

    lines = [head, ""] + [f"WARNING: {w}" for w in warnings] + ([""] if warnings else [])
    if ftable:
        lines.append("network ceiling (whole objects, no decode; MB/s by files in flight, "
                     "steady-window median [min, max] over the passes; whole pass beside):")
        lines += [f"  {t['files_in_flight']:>4} files: {_mbs(t)}"
                  + (f"; whole pass {1000 * t['GBps_pass']:.0f}"
                     if t.get("GBps") is not None and t.get("GBps_pass") is not None else "")
                  for t in sorted(ftable, key=lambda t: t["files_in_flight"])]
        lines.append(f"  ceiling = the best steady median: "
                     + (f"{1000 * ceiling:.0f} MB/s" if ceiling is not None else "none")
                     + (f" (whole-pass ceiling {1000 * ceiling_pass:.0f} MB/s)"
                        if ceiling_pass is not None else ""))
        lines.append("")
    lines += format_table(table, ceiling, len(files), mem_cap,
                          target if rec and basis != "gpu" else None, a.close_band, a.passes)
    if mem_total:
        lines.append(f"memory: {mem_total:.0f} GB total; cap for a recommendation "
                     f"{mem_cap:.0f} GB ({a.mem_margin:.0%} kept free); 'mem peak' = system-wide "
                     "MemTotal-MemAvailable during the setting (readers, ring, this process)")
    failed = [r for r in sweep_rows if "error" in r]
    if failed:
        lines.append(f"{len(failed)} setting(s) failed, see sweep.csv")
    ffailed = [r for r in floor_rows if "error" in r]
    if ffailed:
        lines.append(f"{len(ffailed)} floor setting(s) failed, see floor.csv")
    lines.append("")
    if rec:
        if basis == "gpu":
            lines.append(f"GPU consumes {gpu_rate:.3f} GB/s"
                         f"{f' (from {need_src})' if need_src else ''}; target with "
                         f"{a.headroom:.0%} headroom {need:.3f} GB/s")
            verdict = ("SUSTAINED" if rec["GBps"] >= need else
                       f"NOT SUSTAINED: best I/O {rec['GBps']:.3f} GB/s < {need:.3f}; the GPU will "
                       f"wait ~{max(0.0, 1 - rec['GBps'] / gpu_rate):.0%} of the time")
            lines.append(f"verdict: {verdict}")
        else:
            of = ("the network ceiling (it reads below the best setting)" if basis == "ceiling"
                  else "the best median" + ("" if ceiling else " (no network ceiling measured)"))
            lines.append(f"rule: the cheapest setting whose median is within {a.within:.0%} of "
                         f"{of}: bar {1000 * target:.0f} MB/s")
            if close:
                lines.append(close_call_head(a.close_band)
                             + "; ".join(f"{t['prefetch']}/{t['conc']}/{t['part_mib']} "
                                         f"{1000 * t['GBps']:.0f} [{1000 * t['GBps_min']:.0f}, "
                                         f"{1000 * t['GBps_max']:.0f}]"
                                         for t in sorted(close, key=cost)))
        if ceiling:
            lines.append(f"recommended setting reaches {rec['GBps'] / ceiling:.0%} of the measured "
                         f"network ceiling ({1000 * ceiling:.0f} MB/s)"
                         + (f", {rec['GBps'] / line:.0%} of the NIC's {line} GB/s" if line else ""))
        lines += [
            f"RECOMMENDED: {rec['readers']} readers, {rec['prefetch']} ring slots, "
            f"{rec['conc']} GETs, {rec['part_mib']} MiB parts -> {1000 * rec['GBps']:.0f} MB/s "
            f"({rec['ring_GB']:.1f} GB ring, peak {rec['mem_peak_GB']:.1f} GB used)",
            *knob_lines(rec, a.range_scope, a.modality)]
    if nb and rec:
        # the config's setting as it runs: it may have been collapsed into another setting
        # that runs the same (collapse_settings), whose row then stands for it
        mine = {"prefetch": nb["io_workers"], "workers": nb["io_workers"], "conc": nb["conc"],
                "part_mib": nb["part_mib"]}
        d, _, w = effective_layout(mine, len(files), read_ahead=a.read_ahead_resolved)
        base = next((t for t in table if (t["prefetch"], t["workers"], t["conc"],
                                          t["part_mib"]) == tuple(mine.values())), None)
        base = base or next((t for t in table if (t.get("downloads", t["readers"]),
                                                  t.get("window") or t["prefetch"], t["conc"],
                                                  t["part_mib"]) ==
                             (d, w, nb["conc"], nb["part_mib"])), None)
        if base:
            same = (base["prefetch"], base["workers"]) == (mine["prefetch"], mine["workers"])
            lines.append(f"  your config (io_workers {nb['io_workers']}, {nb['conc']} GETs, "
                         f"{nb['part_mib']} MiB"
                         + ("" if same else
                            f"; collapsed, runs as {base['prefetch']}/{base['workers']}/"
                            f"{base['conc']}/{base['part_mib']}")
                         + "): "
                         + (f"{base['GBps']:.3f} GB/s = {base['GBps'] / rec['GBps']:.0%} of the "
                            "recommendation" if base.get("GBps") is not None else
                            "NIC flag, not compared" if base.get("nic_flag") else
                            "no steady window, not compared"))
    if a.novabf_config and a.novabf_points != "none":
        lines += ["", "nova-bf's own reader (nova_bf.compute.read_corpus in its own process: "
                  "io_workers threads sharing one rust_fetch client, a window of 2 x io_workers "
                  "files, each file taken in order and dropped; no GPU) beside the harness at the "
                  "same setting, run after the harness's passes once its readers and ring are released "
                  "(never both at once); MB/s "
                  "median [min, max]. Read alone, with no GPU dispatch or exchange threads "
                  "competing, this is an upper bound of nova-bf's read speed inside a search, so "
                  "a BELOW THE HARNESS here is conservative:"]
        lines += novabf_lines(nbt, a.within) or ["  no setting measured"]
        nb_failed = [r for r in nb_rows if "error" in r]
        if nb_failed:
            lines.append(f"  {len(nb_failed)} nova-bf setting(s) failed: "
                         + "; ".join(r["error"] for r in nb_failed))
    elif not a.novabf_config:
        lines += ["", "nova-bf's own reader: not measured (no --novabf-config or --config)"]
    txt = "\n".join(lines)
    print("\n" + txt, flush=True)
    open(os.path.join(a.out, "summary.txt"), "w").write(txt + "\n")
    json.dump({"corpus": a.corpus, "modality": a.modality, "column": a.column,
               "nova_bf_config": nb, "files": len(files), "bytes": total, "instance": itype,
               "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
               "nic_GBps": line, "floor": ftable, "sweep": table, "gpu_rate_GBps": gpu_rate,
               "ceiling_GBps": ceiling, "ceiling_pass_GBps": ceiling_pass,
               "steady_min_waves": a.steady_min_waves,
               "steady_min_files": a.steady_min_files,
               "target_GBps": target, "basis": basis,
               "within": a.within, "close_band": a.close_band, "recommended": rec,
               "close_calls": close,
               "warnings": warnings,
               "novabf": {"config": a.novabf_config, "points": a.novabf_points, "table": nbt,
                          "failed": [r for r in nb_rows if "error" in r]},
               "seed": a.seed, "floor_order": floor_files,
               "sweep_order": [[t["prefetch"], t["conc"], t["part_mib"]] for t in settings],
               "read_ahead": a.read_ahead_resolved, "collapsed": [[t, k] for t, k in a.collapsed],
               "files_rule": files_rule, "line_rate_GBps": line_rate, "passes": a.passes,
               "containment": ({"kind": cont.kind, "cap_bytes_at_start": cont.cap}
                               if cont is not None else {"kind": None, "why_not": why_not}),
               "args": vars(a)},
              open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
