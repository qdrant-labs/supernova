"""Helpers shared by the strong-scaling scripts (launch_scaling.py, rank_run.py,
novabf_rank.py, summarize.py, local_check.py).

Must stay importable without pyarrow, numpy or nova_bf: launch_scaling.py imports it on the
controller for a dry run. Those packages are imported inside the functions that need them.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CB = os.path.dirname(os.path.dirname(HERE))                    # benchmarks (or a stage)
ABLATION_DIR = os.path.join(CB, "experiments", "ablation")
sys.path.insert(0, ABLATION_DIR)
import ablation_common as ac  # noqa: E402  (paths, spawning, log parsing, output comparison)

SECTION = "novabf_scaling"
CONFIG = os.path.join(HERE, "shared_all_scaling.yaml")
ABLATION_CONFIG = os.path.join(ABLATION_DIR, "shared_search", "configs", "shared_all.yaml")
FILES_JSON = os.path.join(HERE, "corpus_files.json")
SEARCHES = ["dense_cosine", "sparse_dot", "filtered_text", "structured"]

DEFAULT_N = [1, 2, 4, 8, 16]
ALL_N = [1, 2, 4, 8, 16, 32]
VCPUS_PER_NODE = 32            # g5.8xlarge
PRICE_PER_HOUR = 2.448         # g5.8xlarge on-demand, us-east-1
DEFAULT_FILES = 1008               # ~1.003B rows; divisible by 1, 2, 4, 8 and 16

# where the S3 writes of this study may go: the agent role writes only under one path segment,
# named here by its sha256 (ablation_common's digest) so the name itself is never committed
SAFE_SEGMENT_SHA256 = ac.SAFE_SEGMENT_SHA256

# the queries file and the query sets it must hold (as in the shared-search ablation)
QUERIES_NAME = "ms_marco_shared_queries_fp32.parquet"
QUERY_SETS = {"dense_sparse": 10000, "dense_only": 90000, "filtered_text": 5000,
              "structured": 5000}
QUERY_COLUMNS = ("query_id", "query_set", "dense_embedding", "sparse_embedding",
                 "keyword_phrase", "domain_slot_1", "ls_gte", "date_gte", "date_lt", "dump_set")


# ---------------------------------------------------------------------------------------------
# the fixed corpus and how nova-bf splits it
# ---------------------------------------------------------------------------------------------
def load_files(path: str = FILES_JSON) -> dict:
    """corpus_files.json, written by `launch_scaling.py list-corpus`."""
    with open(path) as f:
        return json.load(f)


def include_regex(keys: list[str]) -> str:
    """A regex that matches exactly these corpus files. nova-bf `re.search`es it against each
    file's read path (`bucket/key` on S3, an absolute path locally), so each key is anchored
    at a path-separator boundary and at the end."""
    alts = "|".join(re.escape(k.lstrip("/")) for k in keys)
    return rf"(?:^|/)(?:{alts})$"


def files_include(doc: dict) -> str:
    """The include regex for a corpus_files.json document. A list that is the whole corpus
    listing gets a short regex (the keys' common directory, then any .parquet below it): the
    one-alternative-per-key form would not fit in one environment variable at that size.
    Either way rank_run checks that the node's filtered listing is exactly the list."""
    keys = [f["key"] for f in doc["files"]]
    if doc.get("corpus_files_listed") != len(keys):
        return include_regex(keys)
    common = os.path.commonprefix([k.lstrip("/") for k in keys])
    common = common[:common.rfind("/") + 1]
    return rf"(?:^|/){re.escape(common)}.*\.parquet$"


def stride(n_files: int, n_jobs: int, rank: int) -> list[int]:
    """Global file indices rank `rank` of `n_jobs` scans: nova-bf's own rule in run_compute,
    `i % num_jobs == job_rank` over the listing after include/exclude."""
    return [i for i in range(n_files) if i % n_jobs == rank]


def partition_problems(n_files: int, n_jobs: int) -> list[str]:
    """Problems with the split of n_files over n_jobs: every file exactly once, no rank empty."""
    seen: dict[int, int] = {}
    problems = []
    for r in range(n_jobs):
        mine = stride(n_files, n_jobs, r)
        if not mine:
            problems.append(f"N={n_jobs}: rank {r} gets no files")
        for i in mine:
            seen[i] = seen.get(i, 0) + 1
    missing = [i for i in range(n_files) if i not in seen]
    dup = [i for i, c in seen.items() if c != 1]
    if missing:
        problems.append(f"N={n_jobs}: files never scanned: {missing[:10]}")
    if dup:
        problems.append(f"N={n_jobs}: files scanned more than once: {dup[:10]}")
    return problems


# ---------------------------------------------------------------------------------------------
# locations
# ---------------------------------------------------------------------------------------------
def round_dir(write: str, launch_id: str, rnd: int) -> str:
    return f"{write.rstrip('/')}/{launch_id}/r{rnd}"


def out_uri(write: str, launch_id: str, rnd: int, region: str | None) -> str:
    """nova-bf's output.path for one round: every rank of the round writes here (the
    threshold exchange and the merge both need one shared path)."""
    return ac.with_region(f"{round_dir(write, launch_id, rnd)}/out", region)


def sync_uri(write: str, launch_id: str, rnd: int) -> str:
    """The round's start / done / merged markers (kept apart from nova-bf's output)."""
    return f"{round_dir(write, launch_id, rnd)}/_sync"


def records_uri(write: str, launch_id: str) -> str:
    return f"{write.rstrip('/')}/{launch_id}/records"


def write_is_safe(uri: str) -> bool:
    """Local paths are fine (local checks); an object-store URI only when one of its path
    segments after the scheme (bucket or key component, not the query string) has the sha256
    SAFE_SEGMENT_SHA256."""
    import hashlib

    if "://" not in uri:
        return True
    # the segments with a `/` on both sides of `<uri without query>/`
    segs = (uri.split("?", 1)[0] + "/").split("/")[1:-1]
    return any(hashlib.sha256(s.encode()).hexdigest() == SAFE_SEGMENT_SHA256 for s in segs)


# ---------------------------------------------------------------------------------------------
# small file markers on S3 or local disk
# ---------------------------------------------------------------------------------------------
def fs_path(uri: str):
    return ac._fs_path(uri)


def put_text(uri: str, text: str) -> None:
    fs, path = fs_path(uri)
    if "://" not in uri:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    with fs.open_output_stream(path) as f:
        f.write(text.encode())


def get_text(uri: str) -> str:
    fs, path = fs_path(uri)
    with fs.open_input_stream(path) as f:
        return f.read().decode()


def list_names(uri: str) -> list[str]:
    import pyarrow.fs as pafs
    fs, path = fs_path(uri)
    infos = fs.get_file_info(pafs.FileSelector(path.rstrip("/"), allow_not_found=True))
    return sorted(os.path.basename(i.path) for i in infos if i.type == pafs.FileType.File)


# records/rank<r>/job_done.json: a rank's job has ended (rank_run.py upload --done-marker)
DONE_MARKER = "job_done.json"


def wait_for(uri: str, want: set[str], fail_prefix: str = "failed_",
             timeout_s: float | None = 2700, poll_s: float = 5.0) -> dict:
    """Wait until every name in `want` exists under `uri`. Stops early when a `failed_*`
    marker appears (a peer gave up; `fail_prefix` narrows which), or after `timeout_s` (None or
    <= 0: no limit).
    Returns what happened; a time-out's reason starts with "timed out"."""
    t0 = time.time()
    while True:
        names = set(list_names(uri))
        failed = sorted(n for n in names if n.startswith(fail_prefix))
        if failed:
            return {"ok": False, "reason": f"peer failure markers {failed}",
                    "waited_s": time.time() - t0}
        if want <= names:
            return {"ok": True, "waited_s": time.time() - t0, "released_unix": time.time()}
        if timeout_s and timeout_s > 0 and time.time() - t0 > timeout_s:
            return {"ok": False, "reason": f"timed out after {timeout_s:.0f} s; missing "
                    f"{sorted(want - names)[:8]}", "waited_s": time.time() - t0}
        time.sleep(poll_s)


def upload_dir(local: str, uri: str) -> int:
    """Copy a local directory tree to `uri` (small record files only). Returns files copied."""
    n = 0
    for root, _, files in os.walk(local):
        for name in files:
            src = os.path.join(root, name)
            rel = os.path.relpath(src, local).replace(os.sep, "/")
            fs, path = fs_path(f"{uri.rstrip('/')}/{rel}")
            if "://" not in uri:
                os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(src, "rb") as f, fs.open_output_stream(path) as out:
                out.write(f.read())
            n += 1
    return n


def download_dir(uri: str, local: str) -> int:
    """Copy every file under `uri` into `local` (read only on the remote side)."""
    import pyarrow.fs as pafs
    fs, path = fs_path(uri)
    base = path.rstrip("/")
    n = 0
    for info in fs.get_file_info(pafs.FileSelector(base, recursive=True, allow_not_found=True)):
        if info.type != pafs.FileType.File:
            continue
        dst = os.path.join(local, os.path.relpath(info.path, base))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with fs.open_input_stream(info.path) as f, open(dst, "wb") as out:
            out.write(f.read())
        n += 1
    return n


# ---------------------------------------------------------------------------------------------
# the run environment (the shared-search ablation's, so the settings match)
# ---------------------------------------------------------------------------------------------
def config_env(corpus: str, queries: str, include: str, io_workers: int = 4, gets: int = 512,
               part_mib: int = 16) -> dict:
    """The ${NOVABF_*} values the config reads (NOVABF_OUT is per round)."""
    return {"NOVABF_CORPUS": corpus, "NOVABF_QUERIES": queries, "NOVABF_INCLUDE": include,
            "NOVABF_IO_WORKERS": str(io_workers), "NOVABF_RUST_FETCH_CONC": str(gets),
            "NOVABF_RUST_FETCH_PART_MIB": str(part_mib)}


def run_env(cenv: dict, out: str, device: str = "cuda", threads: int = 32,
            read_ahead: str = "on", warmup_files: int = 1) -> dict:
    """What every nova-bf process gets: the variables bench sets for a nova-bf leg, as the
    shared-search ablation's driver sets them (run_ablation.run_env)."""
    return {"PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": str(threads),         # SkyPilot jobs default to 1
            "NOVA_BF_DEVICE": device,
            "NOVA_BF_IO_READ_AHEAD": ac.READ_AHEAD[read_ahead],
            "NOVA_BF_RUST_FETCH_OVERLAP": "auto",
            "NOVA_BF_RUST_FETCH_MULTIVECTOR": "1",
            "NOVABF_WARMUP_FILES": str(warmup_files),
            **cenv, "NOVABF_OUT": out}


def config_problems(cenv: dict) -> list[str]:
    """Load the scaling config and the ablation's shared_all with nova-bf's own loader: the
    queries, params and searches must be identical, and the corpus may differ only in
    `include`. Returns the problems found."""
    cfgs = ac.load_configs({"scaling": CONFIG, "ablation": ABLATION_CONFIG}, cenv)
    s, a = cfgs["scaling"], cfgs["ablation"]
    problems = []
    for block in ("queries", "params", "searches"):
        if getattr(s, block) != getattr(a, block):
            problems.append(f"`{block}` differs from the ablation's shared_all")
    if s.corpus.model_copy(update={"include": None}) != a.corpus:
        problems.append("`corpus` differs from the ablation's shared_all in more than `include`")
    if s.corpus.include != cenv.get("NOVABF_INCLUDE"):
        problems.append("corpus.include is not the generated file regex")
    if [x.name for x in s.searches] != SEARCHES:
        problems.append(f"searches {[x.name for x in s.searches]}, expected {SEARCHES}")
    if not s.params.threshold_exchange:
        problems.append("params.threshold_exchange is off")
    if s.corpus.id_column is not None:
        problems.append("corpus.id_column is set: it keeps every file's id array in memory "
                        "for the whole scan, which grows with files per rank (N=1 holds all)")
    return problems
