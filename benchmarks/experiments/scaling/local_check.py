#!/usr/bin/env python3
"""Local check of the scaling path on CPU: a tiny FineWeb-like corpus, the real config, one
1-rank run (a plain single-worker run: final outputs written directly, no partials, no merge)
and one 2-rank run (two processes at once, through rank_run.py: start barrier, threshold
exchange, partials, merge on rank 0), then summarize.py, which must find the 2-rank merged
outputs identical to the 1-rank plain outputs for all four searches, and report no problem.

    python experiments/scaling/local_check.py [--work DIR] [--files 8] [--rows 400]

--stagger-s S runs the 2-rank case the way a pool run's one-node-per-rank jobs start (explicit
--rank, here under SkyPilot's rank 0 of a 1-node cluster, which --rank must override; rank 1
starting S seconds late).

Queries are a small sample of the real shared queries file (every column kept), so the
filters see real filter values. Nothing leaves the machine.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scaling_common as sc  # noqa: E402

REPO = os.path.dirname(sc.CB)
QUERIES = os.path.join(REPO, "fineweb_redo_files", sc.QUERIES_NAME)
PER_SET = {"dense_sparse": 24, "dense_only": 24, "filtered_text": 16, "structured": 16}


def make_data(work: str, n_files: int, rows: int, seed: int = 0) -> tuple[str, str]:
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    rng = np.random.default_rng(seed)
    q = pq.read_table(QUERIES)
    parts = []
    for name, k in PER_SET.items():
        t = q.filter(pc.equal(q["query_set"], name))
        idx = np.sort(rng.choice(t.num_rows, k, replace=False))
        parts.append(t.take(idx))
    qt = pa.concat_tables(parts)
    qpath = os.path.join(work, "queries.parquet")
    pq.write_table(qt, qpath)

    dim = len(qt["dense_embedding"][0].as_py())
    vocab = np.unique(np.concatenate([np.asarray(x["indices"]) for x in
                                      qt["sparse_embedding"].to_pylist()]))
    words = [w for w in qt["keyword_phrase"].to_pylist() if w] + ["alpha", "beta", "gamma"]
    tlds = ["com", "org", "edu", "gov", "net", "io"]
    dumps = ["CC-MAIN-2013-20", "CC-MAIN-2015-22", "CC-MAIN-2017-30", "CC-MAIN-2018-22"]
    cdir = os.path.join(work, "corpus")
    os.makedirs(cdir, exist_ok=True)
    for f in range(n_files):
        dense = rng.standard_normal((rows, dim)).astype(np.float32)
        sp = []
        for _ in range(rows):
            nz = rng.integers(5, 40)
            ix = np.sort(rng.choice(vocab, nz, replace=False)).astype(np.uint32)
            sp.append({"indices": ix.tolist(), "values": rng.random(nz).astype(np.float32).tolist()})
        text = [" ".join(rng.choice(words, rng.integers(3, 12))) for _ in range(rows)]
        url = [f"https://site{rng.integers(1000)}.{rng.choice(tlds)}/p" for _ in range(rows)]
        secs = rng.integers(1368835200, 1527465600, rows)           # 2013-05 .. 2018-05
        date = [np.datetime_as_string(np.datetime64(int(s), "s")) + "Z" for s in secs]
        t = pa.table({
            "dense_embedding": pa.array(dense.tolist(), pa.list_(pa.float32())),
            "sparse_embedding": pa.array(sp, pa.struct([pa.field("indices", pa.list_(pa.uint32())),
                                                        pa.field("values", pa.list_(pa.float32()))])),
            "text": text, "url": url,
            "language_score": rng.uniform(0.65, 1.0, rows),
            "date": date, "dump": [str(x) for x in rng.choice(dumps, rows)]})
        pq.write_table(t, os.path.join(cdir, f"part-{f:04d}.parquet"))
    return cdir, qpath


def rank_cmd(py, n, rank, launch_id, write, cdir, qpath, files, res, warm):
    return [py, os.path.join(HERE, "rank_run.py"), "run", "--n", str(n), "--rank", str(rank),
            "--launch-id", launch_id, "--write", write, "--corpus", cdir, "--queries", qpath,
            "--files", files, "--device", "cpu", "--threads", "4", "--io-workers", "2",
            "--res-root", res, "--any-query-counts", "--allow-no-textscan", "--merge-jobs", "2",
            "--barrier-timeout-s", "600", "--round-timeout-s", "900", "--merge-timeout-s", "600",
            "--merge-wait-timeout-s", "1500", "--warmup-dir", warm, "--local-peers"]


def plain_n1_problems(write: str, res: str, warm: str) -> list[str]:
    """N=1 must be a plain run: no partials or per-rank manifest, final outputs present, the
    warmup's local output gone; N=2 must have run the exchange and a merge."""
    out = []
    o1 = os.path.join(write, "local_n1", "r1", "out")
    names = os.listdir(o1) if os.path.isdir(o1) else []
    if any(x.startswith("_bf_partial_") for x in names):
        out.append(f"N=1 wrote partials: {names}")
    if len([x for x in names if x.startswith("bf_") and x.endswith(".parquet")]) != 4:
        out.append(f"N=1 did not write the four final outputs itself: {names}")
    if not any(x.endswith("_compute.json") for x in names):
        out.append(f"N=1 has no plain compute manifest: {names}")
    run1 = json.loads(open(os.path.join(res, "novabf_scaling_local_n1", "rank00000",
                                        "runs.jsonl")).readline())
    if run1.get("sharded") or (run1.get("manifest") or {}).get("sharding", {}).get("num_jobs"):
        out.append("N=1 ran sharded (num_jobs set)")
    for lid in ("local_n1", "local_n2"):
        left = [x for x in os.listdir(os.path.join(warm, lid))] if os.path.isdir(
            os.path.join(warm, lid)) else []
        if left:
            out.append(f"{lid}: warmup output left on disk: {left}")
    o2 = os.path.join(write, "local_n2", "r1", "out")
    if not any(x.startswith("_bf_partial_") for x in os.listdir(o2)):
        out.append("N=2 wrote no partials")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default="/tmp/novabf_scaling_local_check")
    ap.add_argument("--files", type=int, default=8)
    ap.add_argument("--rows", type=int, default=400)
    ap.add_argument("--stagger-s", type=float, default=0.0,
                    help="run the N=2 ranks as one-node-per-rank jobs: each sees SkyPilot "
                         "rank 0 of a 1-node cluster and gets --rank, and rank 1 "
                         "starts this many seconds after rank 0 (it must still start the timed "
                         "scan together with rank 0, at the start barrier)")
    a = ap.parse_args(argv)
    py = sys.executable
    if os.path.exists(a.work):
        shutil.rmtree(a.work)
    os.makedirs(a.work)
    cdir, qpath = make_data(a.work, a.files, a.rows)
    files = os.path.join(a.work, "corpus_files.json")
    # the corpus list, by the driver's own list-corpus (nova-bf's listing, footer row counts)
    subprocess.run([py, os.path.join(HERE, "launch_scaling.py"), "list-corpus", "--corpus", cdir,
                    "--files", str(a.files), "--out", files], check=True)
    write = os.path.join(a.work, "write")
    res = os.path.join(a.work, "res")
    warm = os.path.join(a.work, "warmup")
    env = {**os.environ, "OMP_NUM_THREADS": "4"}
    rcs = {}
    for n in (1, 2):
        lid = f"local_n{n}"
        procs = []
        for r in range(n):
            renv = env
            if n > 1 and a.stagger_s:
                renv = {**env, "SKYPILOT_NODE_RANK": "0", "SKYPILOT_NUM_NODES": "1"}
                if r:
                    time.sleep(a.stagger_s)
            procs.append(subprocess.Popen(
                rank_cmd(py, n, r, lid, write, cdir, qpath, files, res, warm), env=renv,
                stdout=open(os.path.join(a.work, f"n{n}_rank{r}.out"), "w"),
                stderr=subprocess.STDOUT))
        rcs[n] = [p.wait() for p in procs]
        print(f"N={n}: rank exit codes {rcs[n]}")
    # summarize reads fetched launch dirs: records/rank*/ (here the local write tree)
    summ = os.path.join(a.work, "summary")
    for n in (1, 2):
        d = os.path.join(summ, f"local_n{n}")
        os.makedirs(d)
        shutil.copytree(os.path.join(write, f"local_n{n}", "records"), os.path.join(d, "records"))
    p = subprocess.run([py, os.path.join(HERE, "summarize.py"), summ,
                        "--out", os.path.join(a.work, "summary.json")])
    s = json.load(open(os.path.join(a.work, "summary.json")))
    corr = s["correctness"].get("2", {})
    ident = {name: c.get("ids_identical") for rnd in corr.values() for name, c in rnd.items()}
    print(f"ids identical, N=2 merged vs N=1 plain: {ident}")
    plain = plain_n1_problems(write, res, warm)
    for x in plain:
        print(f"  PROBLEM: {x}")
    if a.stagger_s:
        bars = [json.load(open(os.path.join(res, "novabf_scaling_local_n2", f"rank{r:05d}",
                                            "barrier_r1.json"))) for r in range(2)]
        waits = [round(b["waited_s"], 1) for b in bars]
        spread = max(b["started_unix"] for b in bars) - min(b["started_unix"] for b in bars)
        print(f"staggered N=2: barrier waits {waits} s, timed-scan start spread {spread:.3f} s")
        if spread > 0.5 or waits[0] < a.stagger_s / 2:
            plain.append(f"staggered start not synchronised (waits {waits}, spread {spread:.3f} s)")
    ttr = {n: v.get("ttr_s") for n, v in s["scaling"].items()}
    print(f"time to result: {ttr}")
    ok = (all(rc == 0 for v in rcs.values() for rc in v) and p.returncode == 0
          and len(ident) == 4 and all(ident.values()) and not s["checks"] and not plain
          and all(v is not None for v in ttr.values()))
    print("LOCAL CHECK " + ("PASS" if ok else "FAIL") + f" ({a.work})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
