#!/usr/bin/env python3
"""Benchmark nova-bf's corpus read pipeline without queries, GPU, or torch.

    python -m bench.data.novabf_read CONFIG.yaml --files-from FILES.json --passes 3 \\
        --warmup-files 4
    python -m bench.data.novabf_read CONFIG.yaml --files-from FILES.json --stepped

Uses nova-bf's config loader, environment overrides, and actual reader
pipeline (`nova_bf.compute.read_corpus`). Reads the supplied files in order
and discards decoded data.

Dense and sparse columns use rust_fetch's native readers; multivector
columns use rust_fetch downloads followed by PyArrow and nova-bf decoding,
or rust_fetch's native multivector reader with `rust_fetch_multivector`.
Sparse projection and filter evaluation are skipped, but required filter
columns are still read.

Runs an untimed warm-up followed by timed passes. In stepped mode,
stdin commands (`pass`, `end`) control execution, allowing io_tune to
alternate harness and nova-bf measurements.

Emits `NOVABF_READ` JSON records containing resolved reader settings,
per-pass timings, file receipts, monotonic start times for NIC alignment,
and completion status. Effective read-ahead and column overlap settings
are recorded for each pass.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

TAG = "NOVABF_READ "


def emit(rec):
    print(TAG + json.dumps(rec, default=str), flush=True)


def count_fallbacks():
    """Count native reads that fell back from rust_fetch to pyarrow: the dense and sparse reads
    and the column download (multivector and side columns) all return None then. Returns the
    live counter."""
    from nova_bf import io as nio
    n = {"fallbacks": 0}

    def wrap(name):
        real = getattr(nio.Store, name)

        def wrapped(self, *a, **kw):
            r = real(self, *a, **kw)
            if r is None:
                n["fallbacks"] += 1
            return r
        setattr(nio.Store, name, wrapped)
    wrap("read_dense_versioned")
    wrap("read_sparse_versioned")
    wrap("read_columns_fetched")
    return n


def vector_column(cfg):
    """(vector types, the corpus column the searches read): one vector type per tune."""
    vts = sorted({s.vector_type for s in cfg.searches})
    c = cfg.corpus
    col = {"dense": c.dense_column, "sparse": c.sparse_column,
           "multivector": c.multivector_column}.get(vts[0]) if len(vts) == 1 else None
    return vts, col


def one_pass(cfg, files):
    """Read `files` once; returns (rows, files read, seconds to the first file, wall seconds,
    CPU seconds of this process, receipts, the pass's start on the monotonic clock). Setup (config, Store) is not timed, as the harness
    readers' start is not. `receipts`: (seconds since the pass started, listed path) per file,
    as this consumer receives it (the harness's drain records the same)."""
    from nova_bf.compute import read_corpus
    it = read_corpus(cfg, files=files)
    rows = n = 0
    first = None
    got = []
    c0, t0, t0_mono = os.times(), time.perf_counter(), time.monotonic()
    for _gidx, _f, n_rows in it:
        t = time.perf_counter() - t0
        if first is None:
            first = t
        # read_corpus yields the files in the given order: the receipt names the listed path
        got.append((t, files[n]))
        rows += n_rows
        n += 1
    wall = time.perf_counter() - t0
    c1 = os.times()
    return rows, n, first, wall, (c1.user - c0.user) + (c1.system - c0.system), got, t0_mono


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--files-from", required=True, help="JSON list of read paths, in order")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--warmup-files", type=int, default=4)
    ap.add_argument("--stepped", action="store_true",
                    help="one timed pass per `pass` line on stdin, until `end` (or EOF)")
    a = ap.parse_args(argv)
    from nova_bf import io as nio
    from nova_bf.config import load_config
    cfg = load_config(a.config)
    files = json.load(open(a.files_from))
    print(f"novabf_read: {a.config}: {len(files)} files, the first {files[0] if files else None}",
          file=sys.stderr, flush=True)
    fb = count_fallbacks()
    vts, col = vector_column(cfg)

    def settings():
        # after a read: read_corpus applies the config's rust_fetch and pyarrow settings
        import pyarrow as pa
        from nova_bf import compute
        p = cfg.params
        # the warm-up's resolution; with no warm-up files there is none (a scan of no
        # files resolves nothing): each pass record carries its own (knobs())
        ra = (compute._READ_AHEAD_CFG["resolved"] or {}) if a.warmup_files else {}
        emit({"kind": "settings", "io_workers": p.io_workers,
              "window": 2 * nio._NATIVE_READERS["io_workers"],
              "conc": p.rust_fetch_concurrency, "part_mib": p.rust_fetch_part_mib,
              "rust_fetch": nio.rust_fetch_settings(), "rust_fetch_dense": p.rust_fetch_dense,
              "rust_fetch_sparse": p.rust_fetch_sparse,
              "rust_fetch_multivector": nio.rust_fetch_multivector_enabled(),
              "io_thread_count": pa.io_thread_count(), "cpu_thread_count": pa.cpu_count(),
              "corpus": cfg.corpus.path, "vector_types": vts, "column": col,
              "id_column": cfg.corpus.id_column,
              "filter_fields": sorted({c for s in cfg.searches if s.filter
                                       for c in s.filter.fields()}),
              "io_workers_resolved": nio._NATIVE_READERS["io_workers"],
              # read-ahead as the scan resolved it (NOVA_BF_IO_READ_AHEAD over the config)
              "io_read_ahead": ra.get("on"), "io_read_ahead_setting": ra.get("setting"),
              "io_read_ahead_why": ra.get("why"),
              # the columns' overlap as the scan resolved it (auto follows read-ahead);
              # rust_fetch.overlap above is its setting
              "rust_fetch_overlap": ra.get("overlap"),
              "rust_fetch_overlap_setting": ra.get("overlap_setting")})

    def knobs():
        # the read knobs as the pass just read resolved them
        from nova_bf import compute
        ra = compute._READ_AHEAD_CFG["resolved"] or {}
        return {"io_read_ahead": ra.get("on"), "io_read_ahead_setting": ra.get("setting"),
                "io_read_ahead_why": ra.get("why"), "rust_fetch_overlap": ra.get("overlap"),
                "rust_fetch_overlap_setting": ra.get("overlap_setting")}
    # untimed: connections, client, pools (with no warm-up files it still applies the settings)
    one_pass(cfg, files[:a.warmup_files])
    settings()

    def decode_stats():
        get = getattr(nio, "rust_fetch_decode_stats", None)
        return get() if get is not None else {}

    def fetch_stats():
        # rust_fetch's download counters (None with a build or nova-bf without them)
        get = getattr(nio, "rust_fetch_fetch_stats", None)
        return get() if get is not None else None

    def timed(i):
        fb["fallbacks"] = 0
        before, fbefore = decode_stats(), fetch_stats()
        rows, n, first, wall, cpu, got, t0_mono = one_pass(cfg, files)
        # rust_fetch's decode counters over this pass; its peaks are since the client was
        # made (the warm-up and earlier passes included)
        after = decode_stats()
        stats = {k: v if k.startswith("peak_") else v - before.get(k, 0) for k, v in after.items()}
        fafter = fetch_stats()
        fstats = ({k: v - fbefore.get(k, 0) for k, v in fafter.items()}
                  if fafter and fbefore is not None else None)
        emit({"kind": "pass", "pass": i, "rows": rows, "files": n, "first_block_s": first,
              "wall_s": wall, "cpu_s": cpu, "fallbacks": fb["fallbacks"],
              "decode_stats": stats, "fetch_stats": fstats, "deliveries": got,
              "t0_mono": t0_mono, **knobs()})
    if a.stepped:
        i = 0
        for line in sys.stdin:
            if line.strip() == "end":
                break
            if line.strip() == "pass":
                timed(i)
                i += 1
    else:
        for i in range(a.passes):
            timed(i)
    emit({"kind": "end", "maxrss_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
          "torch_imported": "torch" in sys.modules})
    return 0


if __name__ == "__main__":
    sys.exit(main())
