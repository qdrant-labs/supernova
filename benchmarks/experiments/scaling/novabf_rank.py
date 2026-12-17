#!/usr/bin/env python3
"""Distributed wrapper around bench's nova-bf runner for one rank.

Uses the standard benchmark protocol: an untimed one-file warmup
followed by a timed scan using LegClock.

Environment variables set by rank_run.py:

  SCALING_NUM_JOBS / SCALING_JOB_RANK
      Assign the rank's corpus partition. Single-worker runs write
      final results directly; distributed runs write partial results.
      Warmup always runs in single-worker mode.

  SCALING_BARRIER / SCALING_BARRIER_TIMEOUT_S / SCALING_BARRIER_RECORD
      Synchronize ranks before the timed scan and record start times.
      Barrier waiting is excluded from timing.

  SCALING_WARMUP_DIR
      Local warmup output directory, deleted before the timed scan.

  SCALING_RESULT_RECORD
      Record when the rank finishes writing its results and manifest.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# run by path: drop this directory so nothing here can shadow a module of the nova-bf process
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != HERE]

sc = None    # scaling_common, imported by install() without leaving its dirs on sys.path


def _import_scaling_common():
    """scaling_common (and through it ablation_common), with sys.path put back exactly as it
    was afterwards, so neither directory can shadow a module the nova-bf process imports later."""
    saved = list(sys.path)
    sys.path.insert(0, HERE)
    try:
        import scaling_common
    finally:
        sys.path[:] = saved
    return scaling_common


def _barrier(num_jobs: int, rank: int) -> None:
    uri = os.environ.get("SCALING_BARRIER")
    if not uri:
        return
    t0 = time.time()
    sc.put_text(f"{uri}/start_rank{rank:05d}", json.dumps({"rank": rank, "unix": t0}))
    print(f"novabf_rank: rank {rank}/{num_jobs} at the start barrier ({uri})",
          file=sys.stderr, flush=True)
    poll_s = 1.0
    names = [f"start_rank{r:05d}" for r in range(num_jobs)]
    res = sc.wait_for(uri, set(names), poll_s=poll_s,
                      timeout_s=float(os.environ.get("SCALING_BARRIER_TIMEOUT_S", "2700")))
    res.update(rank=rank, num_jobs=num_jobs, arrived_unix=t0)
    if res["ok"]:
        # Every rank sees the last arrival at a different poll, up to poll_s apart. All of them
        # start at one shared instant instead: the last arrival time plus two polls (the
        # nodes' clocks are NTP-synced, far closer than that).
        last = max(json.loads(sc.get_text(f"{uri}/{n}"))["unix"] for n in names)
        start = last + 2 * poll_s + 1.0
        time.sleep(max(0.0, start - time.time()))
        res.update(start_at_unix=start, started_unix=time.time(), last_arrival_unix=last)
    rec = os.environ.get("SCALING_BARRIER_RECORD")
    if rec:
        with open(rec, "w") as f:
            json.dump(res, f, indent=1)
    if not res["ok"]:
        sc.put_text(f"{uri}/failed_rank{rank:05d}", json.dumps(res))
        raise RuntimeError(f"start barrier: {res['reason']}")
    print(f"novabf_rank: barrier released after {res['waited_s']:.1f} s; timed scan next",
          file=sys.stderr, flush=True)


def install(num_jobs: int, rank: int) -> None:
    """Run the runner's timed run_compute call as this rank, with the barrier at its scan start."""
    global sc
    sc = _import_scaling_common()
    import nova_bf.compute as compute
    from bench.systems import novabf
    from bench.timing import ClockHooks

    # the runner builds its hooks from this class (a default argument, so the class itself is
    # patched); nova-bf calls corpus_start once, right before the scan and its clock start
    orig_start = ClockHooks.corpus_start

    def corpus_start(self) -> None:
        _barrier(num_jobs, rank)
        orig_start(self)

    ClockHooks.corpus_start = corpus_start

    orig_run = compute.run_compute
    warm_dir = os.environ.get("SCALING_WARMUP_DIR")
    result_rec = os.environ.get("SCALING_RESULT_RECORD")

    def run_compute(cfg, *a, **kw):
        # bench's runner passes num_jobs only on the timed call (`num_jobs=None`); the
        # warmup call (`run_compute(cfg, max_files=N)`) is left as it is
        if "num_jobs" not in kw:
            try:
                return orig_run(cfg, *a, **kw)
            finally:
                if warm_dir:
                    # the warmup's output is thrown away; free the disk before the timed run
                    shutil.rmtree(warm_dir, ignore_errors=True)
        if num_jobs > 1:
            kw["num_jobs"], kw["job_rank"] = num_jobs, rank
        out = orig_run(cfg, *a, **kw)
        if result_rec:
            # run_compute returns after every output write and the manifest have finished
            with open(result_rec, "w") as f:
                json.dump({"compute_returned_unix": time.time(), "rank": rank,
                           "num_jobs": num_jobs, "sharded": num_jobs > 1}, f, indent=1)
        return out

    def warmup_output(path: str) -> str:
        if warm_dir:
            return warm_dir
        p, sep, q = orig_wo(path).partition("?")
        return f"{p}_rank{rank:05d}" + (sep + q if sep else "")

    orig_wo = novabf.warmup_output
    compute.run_compute = run_compute
    novabf.warmup_output = warmup_output


def main(argv=None) -> int:
    num_jobs = int(os.environ["SCALING_NUM_JOBS"])
    rank = int(os.environ["SCALING_JOB_RANK"])
    if not 0 <= rank < num_jobs:
        raise SystemExit(f"novabf_rank: rank {rank} not in [0, {num_jobs})")
    if os.environ.get("NOVABF_MAX_FILES"):
        # bench's --max-files limit applies to each rank's slice, not to the corpus
        raise SystemExit("novabf_rank: NOVABF_MAX_FILES is set; the scaling study fixes the "
                         "corpus with corpus.include instead")
    install(num_jobs, rank)
    from bench.systems import novabf
    return novabf.main(argv)


if __name__ == "__main__":
    sys.exit(main())
