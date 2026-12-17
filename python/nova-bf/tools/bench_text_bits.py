"""GPU micro-benchmark: per-query text filter bits, kernels vs torch chain.

Builds one production-shaped lazy text mask (`filters.TextPart`) for a file
and times `compute._combo_bits_device` over its slices with the text bits
kernels on and with `NOVA_BF_NO_TEXT_BITS_KERNEL=1` (the torch chain),
asserting byte-identical bits for every slice.

The mask mirrors the FineWeb text_per_query filter: each query has its own
phrase part (the must condition) and an OR group of domain parts (the should
conditions) drawn from a shared, skewed vocabulary. Phrase parts are sparse
and clustered, so most parts have no set bit in a given slice. Two slice
shapes are timed:

* `rows`: row-index lists of `--slice-rows` rows each, taken in order from
  the file's row union (what union compaction hands the scorer);
* `slice`: contiguous slices of `--slice-rows` rows, started at an
  unaligned row.

Two times per slice, after a warm-up pass: `stream`, CUDA events recorded
around the build (the stream's elapsed time, which includes any wait for the
host to enqueue work), and `host`, the wall time the calling thread spends in
the build before returning (no synchronize; launches are asynchronous), which
is what the scan's consumer thread pays. Run on a GPU node:

    python tools/bench_text_bits.py                      # defaults below
    python tools/bench_text_bits.py --queries 5000 --parts 6000 --should 9

Prints per-mode ms/slice (mean, median, p90), the speedup, and the share of
(query, slice) pairs the kernels found dead or zero-filled.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

import numpy as np


def build_mask(n_rows: int, n_q: int, n_parts: int, n_must: int, n_should: int,
               seed: int):
    from nova_bf.filters import TextPart

    rng = np.random.default_rng(seed)
    nb = (n_rows + 7) // 8
    n_dom = max(n_should, n_parts - 2 - n_q * n_must)
    n_phr = n_parts - 2 - n_dom
    if n_phr < n_must:
        raise SystemExit("--parts too small for the queries' phrase parts")
    parts = np.zeros((2 + n_phr + n_dom, nb), dtype=np.uint8)
    ones = np.zeros(8 * nb, dtype=bool)
    ones[:n_rows] = True
    parts[0] = np.packbits(ones)
    # Phrase parts: a few clusters of hits each.
    for p in range(n_phr):
        bits = np.zeros(8 * nb, dtype=bool)
        for _ in range(rng.integers(1, 4)):
            lo = int(rng.integers(0, n_rows))
            hi = min(n_rows, lo + int(rng.integers(200, 20_000)))
            idx = np.arange(lo, hi)
            bits[idx[rng.random(len(idx)) < 0.05]] = True
        parts[2 + p] = np.packbits(bits)
    # Domain parts: skewed density (a few common domains, a long sparse tail).
    dens = np.clip(0.3 / (1 + np.arange(n_dom)) ** 1.1, 1e-5, 0.3)
    for d in range(n_dom):
        bits = np.zeros(8 * nb, dtype=bool)
        bits[:n_rows] = rng.random(n_rows) < dens[d]
        parts[2 + n_phr + d] = np.packbits(bits)
    and_idx = np.zeros((n_q, n_must), dtype=np.int64)
    or_idx = np.ones((n_q, n_should), dtype=np.int64)
    zipf = 1.0 / (1 + np.arange(n_dom))
    zipf /= zipf.sum()
    for q in range(n_q):
        and_idx[q] = 2 + rng.choice(n_phr, n_must, replace=False)
        k = int(rng.integers(1, n_should + 1))
        or_idx[q, :k] = 2 + n_phr + rng.choice(n_dom, k, replace=False, p=zipf)
    return TextPart(parts, n_rows, and_idx, or_idx, np.arange(n_q), np.arange(n_q))


def slices_of(cm, kind: str, slice_rows: int, max_slices: int):
    if kind == "rows":
        union = np.flatnonzero(cm.union_rows()).astype(np.int64)
        out = [union[i:i + slice_rows] for i in range(0, len(union), slice_rows)]
    else:
        out = [slice(r0, min(cm.n_rows, r0 + slice_rows))
               for r0 in range(3, cm.n_rows, slice_rows)]
    return out[:max_slices]


def run_mode(cm, trs, kernel: bool, device: str, reps: int):
    import torch

    from nova_bf import compute as C
    from nova_bf import text_bits_triton as tb

    if kernel:
        os.environ.pop(tb.ENV, None)
    else:
        os.environ[tb.ENV] = "1"
    C._resident_release(cm)
    cuda = device.startswith("cuda")
    for tr in trs[:3]:                       # warm-up: upload, compile
        C._combo_bits_device(cm, tr, device)
    if cuda:
        torch.cuda.synchronize()
    tb.reset_usage()
    times, host, results = [], [], []
    for rep in range(reps):
        for tr in trs:
            if cuda:
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                t0 = time.perf_counter()
                got = C._combo_bits_device(cm, tr, device)
                host.append(1e3 * (time.perf_counter() - t0))
                e1.record()
                torch.cuda.synchronize()
                times.append(e0.elapsed_time(e1))
            else:
                t0 = time.perf_counter()
                got = C._combo_bits_device(cm, tr, device)
                times.append(1e3 * (time.perf_counter() - t0))
                host.append(times[-1])
            if rep == 0:
                results.append(None if got is None else got.bits.cpu())
    usage = tb.usage()
    C._resident_release(cm)
    os.environ.pop(tb.ENV, None)
    return times, host, results, usage


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", type=int, default=1_000_000, help="rows in the file")
    ap.add_argument("--queries", type=int, default=5000)
    ap.add_argument("--parts", type=int, default=6000, help="total parts (phrase + domain)")
    ap.add_argument("--must", type=int, default=1, help="AND slots per query")
    ap.add_argument("--should", type=int, default=9, help="OR slots per query")
    ap.add_argument("--slice-rows", type=int, default=8192)
    ap.add_argument("--max-slices", type=int, default=40)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--kinds", default="rows,slice")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda",
                    help="cuda; cpu only under TRITON_INTERPRET=1, to smoke-test this script")
    args = ap.parse_args(argv)

    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("needs a CUDA device", file=sys.stderr)
        return 2
    from nova_bf import filters as F
    from nova_bf import text_bits_triton as tb

    F._COMBO_PARTS_GUARD = False
    t0 = time.perf_counter()
    n_q = args.queries
    cm = build_mask(args.rows, n_q, args.parts, args.must, args.should, args.seed)
    from nova_bf import compute as C

    cm.union_packed()
    C._text_bits_host(cm)
    print(f"mask: {cm.parts.shape[0]} parts x {cm.parts.shape[1]} bytes, {n_q} queries, "
          f"built in {time.perf_counter() - t0:.1f} s")
    if not tb.kernel_ok(args.device):
        print(f"text bits kernels unavailable: {tb._UNAVAILABLE}", file=sys.stderr)
        return 2
    rc = 0
    for kind in args.kinds.split(","):
        trs = slices_of(cm, kind, args.slice_rows, args.max_slices)
        if not trs:
            print(f"{kind}: no slices")
            continue
        t_k, h_k, r_k, u_k = run_mode(cm, trs, True, args.device, args.reps)
        t_t, h_t, r_t, _ = run_mode(cm, trs, False, args.device, args.reps)
        bad = sum(1 for a, b in zip(r_k, r_t)
                  if (a is None) != (b is None) or (a is not None and not torch.equal(a, b)))
        if bad:
            rc = 1

        def stats(t):
            q = sorted(t)
            return (f"mean {statistics.mean(t):8.3f}  median {statistics.median(t):8.3f}  "
                    f"p90 {q[int(0.9 * (len(q) - 1))]:8.3f} ms/slice")
        print(f"\n{kind}: {len(trs)} slices x {args.reps} reps"
              f"{'' if not bad else f'   MISMATCH in {bad} slices'}")
        print(f"  kernels  stream {stats(t_k)}")
        print(f"           host   {stats(h_k)}")
        print(f"  torch    stream {stats(t_t)}")
        print(f"           host   {stats(h_t)}")
        print(f"  speedup (mean) {statistics.mean(t_t) / statistics.mean(t_k):.2f}x")
        qs = max(1, u_k["query_slices"])
        print(f"  kernels: {u_k['launches'] / max(1, u_k['slices']):.2f} launches/slice, "
              f"dead {u_k['dead_query_slices'] / qs:.1%}, "
              f"zero-filled {u_k['zero_filled_query_slices'] / qs:.1%} of query-slices, "
              f"declines {u_k['declines']}")
    print("\nbyte-identical: " + ("yes" if rc == 0 else "NO"))
    return rc


if __name__ == "__main__":
    sys.exit(main())
