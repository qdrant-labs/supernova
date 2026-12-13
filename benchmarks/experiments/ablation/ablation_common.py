"""Helpers shared by the nova-bf ablation drivers (shared_search/, pruning/).

Each ablation directory holds its own configs, driver and summary script. They all run nova-bf
the way `bench run` times a nova-bf leg: one fresh process per run, through bench's nova-bf
runner (bench/systems/novabf.py), with rounds rotated. This module holds the parts that do not
depend on which ablation is running: paths, process spawning, log parsing, the safety checks
on the node, the acceptance checks every run passes through (bench's own nova-bf leg checks,
the manifest read, time limits), and the output comparison.

The drivers import it by adding this directory to sys.path, so it must stay dependency-free
at import time (pyarrow, numpy and nova_bf are imported inside the functions that need them).
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import shlex
import signal
import statistics
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CB = os.path.dirname(os.path.dirname(HERE))                  # benchmarks (or a stage)
ADAPTER = os.path.join(CB, "bench", "systems", "novabf.py")
PATHS_FILE = os.path.join(CB, "experiments", "local_paths.env")

READ_AHEAD = {"auto": "auto", "on": "1", "off": "0"}
# bench's per-leg in-process warmup (bench/timing.py WARMUP_FILES); its checks require it
WARMUP_FILES = 1

# the timing lines nova-bf (and the runner, and /usr/bin/time) print that the record keeps
TIMING_LINE = re.compile(r"( timing: | bf-bench io_workers=| bf-bench-search | bf-bench-write |novabf_launch: "
                         r"(warmup done|TIMED_RUN_START|timed run limited)|Elapsed \(wall clock\)|"
                         r"Maximum resident set size)")
KV = re.compile(r"(\w+)=([-+0-9.eE]+)")

BLOCK = 2000      # queries compared at a time, to keep memory flat on 100k x 1000 outputs


# ---------------------------------------------------------------------------------------------
# paths and plans
# ---------------------------------------------------------------------------------------------
def utc_stamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def rotated(order: list, r: int) -> list:
    """Round r's order (1-based): round 1 is `order`, each later round rotated left by one more."""
    s = (r - 1) % len(order)
    return order[s:] + order[:s]


# sha256 of the S3 path segment agent runs must write under. Kept as a digest so the segment's
# name is never committed (tests/test_no_private_paths.py forbids it).
SAFE_SEGMENT_SHA256 = "def452fd0130b8ae735addf4ab457835580bdc3831eff06cedb81342165da215"


def write_is_safe(uri: str) -> bool:
    """Whether an output location may be written: any local path (no "://"), or an object-store
    URI whose first key component (the segment right after the bucket) has the sha256
    SAFE_SEGMENT_SHA256, i.e. `s3://<bucket>/<safe segment>/...`."""
    import hashlib

    if "://" not in uri:
        return True
    segs = uri.split("://", 1)[1].split("?", 1)[0].split("/")
    return (len(segs) > 1
            and hashlib.sha256(segs[1].encode()).hexdigest() == SAFE_SEGMENT_SHA256)


def read_paths(section: str, path: str = PATHS_FILE, keys=("READ", "WRITE")) -> dict:
    """Each of `keys` (READ / WRITE by default): BENCH_<key> from the environment, else the
    [section] of experiments/local_paths.env. The file's unsectioned lines are not used: on a
    node they hold some other launch's paths."""
    sec, found = "", {}
    if os.path.isfile(path):
        for line in open(path):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("[") and line.endswith("]"):
                sec = line[1:-1].strip()
                continue
            k, eq, v = line.partition("=")
            if eq and sec == section:
                found[k.strip()] = v.strip().strip('"').strip("'")
    out = {}
    for k in keys:
        v = os.environ.get(f"BENCH_{k}") or found.get(k)
        if v:
            out[k] = v.rstrip("/")
    return out


def with_region(url: str, region: str | None) -> str:
    """An s3:// URL with `?region=` added (nova-bf's native reader takes the region from it);
    local paths unchanged."""
    if not url.startswith("s3://") or not region or "region=" in url:
        return url
    return url + ("&" if "?" in url else "?") + f"region={region}"


def timev_prefix() -> list[str]:
    return ["/usr/bin/time", "-v"] if os.access("/usr/bin/time", os.X_OK) else []


def load_configs(paths: dict, cenv: dict) -> dict:
    """{name: BruteForceConfig}, each loaded by nova-bf's own loader with `cenv` (plus a dummy
    NOVABF_OUT) in the environment. The environment is restored afterwards."""
    saved = {k: os.environ.get(k) for k in [*cenv, "NOVABF_OUT"]}
    os.environ.update(cenv)
    os.environ["NOVABF_OUT"] = "/tmp/novabf_ablation_validate"
    try:
        from nova_bf.config import load_config
        return {name: load_config(p) for name, p in paths.items()}
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def check_parquet(path: str, columns, count_column: str | None = None,
                  want_counts: dict | None = None, hint: str = "") -> list[str]:
    """A local queries file must have `columns` and, if `want_counts` is given, exactly those
    row counts per value of `count_column` (`{None: n}` counts all rows). Remote files are left
    to nova-bf, which checks them when it loads them. Returns the problems found."""
    if "://" in path:
        return []
    if not os.path.isfile(path):
        return [f"queries file {path} not found"]
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    missing = [c for c in columns if c not in pf.schema_arrow.names]
    if missing:
        return [f"{path}: missing column(s) {missing}" + (f" ({hint})" if hint else "")]
    if want_counts is None:
        return []
    if count_column is None:
        counts = {None: pf.metadata.num_rows}
    else:
        t = pq.read_table(path, columns=[count_column])
        counts = dict(zip(*(x.to_pylist() for x in pc.value_counts(t[count_column]).flatten())))
    if counts != want_counts:
        return [f"{path}: row counts {counts}, expected {want_counts}"]
    return []


def print_dry_run(runs: list[dict], common_skip=("NOVABF_OUT", "NOVABF_MAX_FILES")) -> None:
    """Every run's command line and the env it adds (what is common to all runs printed once)."""
    common = None
    for r in runs:
        if common is None:
            common = {k: v for k, v in r["env_add"].items() if k not in common_skip}
            print("  env (first run): " + " ".join(f"{k}={shlex.quote(v)}"
                                                  for k, v in sorted(common.items())))
        extra = {k: v for k, v in r["env_add"].items() if common.get(k) != v}
        limit = f", limit {r['timeout_s'] or 'none'} s" if "timeout_s" in r else ""
        print(f"\n[{r['kind']} r{r['round']}] {r['tag']}  (log {r['log']}{limit})")
        print("  " + " ".join(f"{k}={shlex.quote(v)}" for k, v in extra.items()) + " \\")
        print("  " + " ".join(shlex.quote(x) for x in timev_prefix() + r["argv"]))


# ---------------------------------------------------------------------------------------------
# node checks
# ---------------------------------------------------------------------------------------------
def preflight(py: str, device: str) -> dict:
    """CUDA and nova-bf's native text scanner, as a fresh process of the run's python sees them."""
    code = ("import json, torch\n"
            "from nova_bf import nativetok\n"
            "print(json.dumps({'cuda': torch.cuda.is_available(),\n"
            "  'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,\n"
            "  'textscan_unavailable': nativetok.unavailable_reason()}))\n")
    p = subprocess.run([py, "-P", "-c", code], capture_output=True, text=True, cwd=os.sep,
                       env={**os.environ, "NOVA_BF_DEVICE": device})
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        return {"error": (p.stderr or p.stdout)[-1500:]}


def stray_runs() -> list[str]:
    """Other nova-bf benchmark processes on this machine (they would share the GPU and NIC)."""
    p = subprocess.run(["pgrep", "-af", "[s]ystems/novabf.py compute|[n]ova-bf compute|"
                        "[h]arness_cli.py"], capture_output=True, text=True)
    return [ln for ln in p.stdout.splitlines() if ln.strip()]


# the transparent-huge-page defrag mode the paper's final runs used (NODE_GOTCHAS.md)
PAPER_THP_DEFRAG = "defer+madvise"


def thp_settings() -> dict:
    """The kernel's transparent huge page settings, {"enabled": ..., "defrag": ...}: the
    bracketed (active) value of each sysfs file, None where it cannot be read. Recorded with a
    run because the defrag mode changes how large allocations behave under memory pressure."""
    out = {}
    for name in ("enabled", "defrag"):
        try:
            txt = open(f"/sys/kernel/mm/transparent_hugepage/{name}").read()
        except OSError:
            out[name] = None
            continue
        m = re.search(r"\[([^\]]+)\]", txt)
        out[name] = m.group(1) if m else txt.strip()
    return out


def foreign_env(runs: list[dict], allow=()) -> tuple[list[str], list[str]]:
    """(foreign, refused): the NOVA_BF_* variables in this environment that no run sets itself,
    and those of them not in `allow`. Every run inherits them, so they could change what nova-bf
    does behind the configs' back; a driver refuses to start while `refused` is not empty."""
    ours = set().union(*(r["env_add"] for r in runs)) if runs else set()
    foreign = sorted(k for k in os.environ if k.startswith("NOVA_BF_") and k not in ours)
    return foreign, [k for k in foreign if k not in allow]


# ---------------------------------------------------------------------------------------------
# running and parsing
# ---------------------------------------------------------------------------------------------
def parse_timing(log: str) -> dict:
    """The timing lines of a run's log, verbatim, plus the key=value numbers of nova-bf's
    `bf-bench` / `bf-bench-search` lines (the last of each: the timed run's, after the warmup's)."""
    lines, bench, search = [], None, None
    try:
        text = open(log, errors="replace").read().splitlines()
    except OSError:
        return {"lines": [], "bf_bench": None, "bf_bench_search": None}
    for ln in text:
        if TIMING_LINE.search(ln):
            lines.append(ln.strip())
            if " bf-bench io_workers=" in ln:
                bench = {k: float(v) for k, v in KV.findall(ln)}
            elif " bf-bench-search " in ln:
                search = {k: float(v) for k, v in KV.findall(ln)}
    return {"lines": lines, "bf_bench": bench, "bf_bench_search": search}


KILL_GRACE_S = 30    # after SIGTERM, how long a timed-out run gets before SIGKILL


def _descendants(pid: int) -> list[int]:
    """Every live descendant of `pid`, from /proc's parent links."""
    kids: dict[int, list[int]] = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            stat = open(f"/proc/{d}/stat").read()
        except OSError:
            continue
        # the field after the parenthesised command name: state, then the parent pid
        ppid = int(stat.rsplit(")", 1)[1].split()[1])
        kids.setdefault(ppid, []).append(int(d))
    out, todo = [], [pid]
    while todo:
        for c in kids.get(todo.pop(), []):
            out.append(c)
            todo.append(c)
    return out


def _signal_pids(pids, sig) -> None:
    for q in pids:
        try:
            os.kill(q, sig)
        except ProcessLookupError:
            pass


def _kill_tree(p: subprocess.Popen, grace: float | None = None) -> None:
    """Stop a run and everything it started, by PID: SIGTERM to the run's process and all its
    descendants, then SIGKILL to whatever of them is left after `grace` seconds (plus anything
    the run started meanwhile, if it is still alive). The descendants are listed while the run
    is alive, so ones it leaves orphaned are still reached; nothing outside the tree is touched
    (no name matching). The run stays in the driver's process group, so cancelling the
    driver's job also reaches it."""
    grace = KILL_GRACE_S if grace is None else grace
    tree = _descendants(p.pid)
    _signal_pids([p.pid, *tree], signal.SIGTERM)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        tree = [q for q in tree if os.path.exists(f"/proc/{q}")]
        if p.poll() is not None and not tree:
            break
        time.sleep(0.2)
    left = list(tree)
    if p.poll() is None:            # still running: it, and anything it started since
        left += [p.pid, *_descendants(p.pid)]
    _signal_pids(left, signal.SIGKILL)
    p.wait()


def _term_to_exit(signum, frame):
    raise SystemExit(128 + signum)


def spawn(run: dict, cwd: str = CB, timeout_s: float | None = None) -> dict:
    """Run one process under /usr/bin/time -v, its output to the run's log.

    With a timeout (`timeout_s`, else the run's own "timeout_s"; None or <= 0 waits for
    ever) a run still going at the deadline is killed with everything it started and recorded
    with `timed_out: true`. If the driver itself is interrupted or sent SIGTERM while it waits,
    the run is killed the same way before the driver exits."""
    if timeout_s is None:
        timeout_s = run.get("timeout_s")
    limit = timeout_s if timeout_s and timeout_s > 0 else None
    env = dict(os.environ)
    env.update(run["env_add"])
    cmd = timev_prefix() + run["argv"]
    t_unix = time.time()
    t0 = time.perf_counter()
    timed_out = False
    main = threading.current_thread() is threading.main_thread()
    prev = signal.signal(signal.SIGTERM, _term_to_exit) if main else None
    try:
        with open(run["log"], "wb") as lg:
            lg.write(("$ " + " ".join(shlex.quote(x) for x in cmd) + "\n").encode())
            lg.flush()
            # cwd = benchmarks, as a bench leg; the runner is run by path and drops its own dir
            p = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=lg, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL)
            try:
                p.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_tree(p)
            except BaseException:
                _kill_tree(p, grace=5)
                raise
        if timed_out:
            with open(run["log"], "a") as lg:
                lg.write(f"\nablation: TIMED OUT after {limit:.0f} s; killed process {p.pid} "
                         f"and its descendants\n")
    finally:
        if main:
            signal.signal(signal.SIGTERM, signal.SIG_DFL if prev is None else prev)
    wall = time.perf_counter() - t0
    return {"exit_code": p.returncode, "wall_s": wall, "started_unix": t_unix,
            "ended_unix": time.time(), "timed_out": timed_out, "timeout_s": limit}


# ---------------------------------------------------------------------------------------------
# checking a finished run
# ---------------------------------------------------------------------------------------------
RSS_LINE = re.compile(r"Maximum resident set size \(kbytes\): (\d+)")


def max_rss_gb(log: str) -> float | None:
    """The run process's peak RSS in GB, from /usr/bin/time -v's last line for it in the log."""
    try:
        m = RSS_LINE.findall(open(log, errors="replace").read())
    except OSError:
        return None
    return int(m[-1]) * 1024 / 1e9 if m else None


def _bench_leg():
    """bench's leg module, from this tree (the same `bench` the runner must import)."""
    if CB not in sys.path:
        sys.path.insert(0, CB)
    from bench import leg
    return leg


def check_run(log: str, clock_json: str, want_files: int | None = None,
              need_textscan: bool = False) -> dict:
    """bench's own acceptance checks for a nova-bf leg (bench/leg.py `check_novabf`), on one
    run's log and clock record. They reject a run when: the runner failed or recorded no clock;
    LegClock did not stop or its events are out of shape; the boundary observer saw a violation
    or no corpus read while the clock ran; LegClock disagrees with nova-bf's search_seconds; the
    log has no `TIMED_RUN_START warmup_files=1` marker; the timed run does not have exactly one
    `bf-bench` line (and one `bf-bench-search` line after it); or that line covers a file count
    other than `want_files` (None: the count nova-bf logged for the run). On top of bench's:
    /usr/bin/time reporting a nonzero exit status (as bench's leg does), and, with
    `need_textscan`, nova-bf's native text scanner not "IN USE" after the run.

    Returns {"problems": [...], "n_files", "fallbacks" (per-file pyarrow fallbacks in the
    timed run, counted as bench counts them), "native_textscan", "clock_agreement",
    "boundary_violations"}."""
    leg = _bench_leg()
    try:
        txt = open(log, errors="replace").read()
    except OSError:
        txt = ""
    problems: list[str] = []
    m = leg.EXIT.findall(txt)
    if m and int(m[-1]) != 0:
        problems.append(f"/usr/bin/time says exit status {m[-1]}")
    spec = {"outputs": {"clock": clock_json}, "e2e": False}
    exp = {"subset": {"files": want_files}} if want_files else {}
    try:
        out = leg.check_novabf(spec, exp, txt, problems)
    except Exception as exc:  # noqa: BLE001  a malformed record rejects the run
        problems.append(f"bench's check raised {type(exc).__name__}: {exc}")
        out = {}
    ts = out.get("native_textscan")
    if need_textscan and (ts or {}).get("status") != "IN USE":
        problems.append(f"nova-bf's native text scanner was not in use: "
                        f"{(ts or {}).get('status')!r}")
    return {"problems": problems, "n_files": out.get("n_files"),
            "fallbacks": (out.get("counters") or {}).get("fallbacks"),
            "native_textscan": ts, "clock_agreement": out.get("clock_agreement"),
            "boundary_violations": len(((out.get("boundary") or {}).get("violations")) or [])}


def read_manifest_retry(out_uri: str, tries: int = 4, delay_s: float = 2.0) -> tuple:
    """(manifest, problem): the one compute manifest in `out_uri`, read up to `tries` times
    with doubling waits (an S3 listing can lag a fresh write, and a read can fail once), or
    (None, why) when it still cannot be read or there is not exactly one."""
    why = None
    for i in range(tries):
        if i:
            time.sleep(delay_s * 2 ** (i - 1))
        try:
            mans = read_manifests(out_uri)
        except Exception as exc:  # noqa: BLE001  retried, then reported
            why = f"cannot read the manifest: {type(exc).__name__}: {exc}"
            continue
        if len(mans) == 1:
            return mans[0], None
        why = f"{len(mans)} compute manifests in {out_uri}, expected 1"
        if len(mans) > 1:
            break       # more will not become fewer
    return None, why


MANIFEST_TIMING = ("elapsed_seconds", "setup_seconds", "scan_seconds", "search_seconds",
                   "result_sort_seconds")
TWOPASS_FIELDS = ("policy", "permitted", "filtered", "unavailable", "row_max", "groups_seen",
                  "groups_refused", "slices_twopass", "slices_plain", "live_fraction",
                  "tile_live_fraction")
FILE_SKIP_FIELDS = ("enabled", "pairs_total", "pairs_live", "pairs_skipped", "groups_checked",
                    "groups_compacted", "groups_all_dead", "groups_two_pass_kept")


def manifest_facts(man: dict) -> dict:
    """What the ablations report from a run's compute manifest: nova-bf's own timing of the timed
    run (`elapsed_seconds` is the whole run_compute call: query load, setup, scan, result sort
    and writes; the in-process warmup is a separate call into another directory, so it is not
    in it), the two-pass state (run-wide: the manifest has no per-group breakdown), the file
    skip's counters, and the selection threshold's live fraction per search."""
    p = man.get("params") or {}
    k = p.get("kernels") or {}
    tp = k.get("twopass") or {}
    fs = p.get("file_skip") or {}
    by = ((k.get("prune") or {}).get("by_search")) or {}
    return {"timing": {f: (man.get("timing") or {}).get(f) for f in MANIFEST_TIMING},
            "twopass": {f: tp.get(f) for f in TWOPASS_FIELDS},
            "file_skip": {f: fs.get(f) for f in FILE_SKIP_FIELDS},
            "selection_live_by_search": {n: v.get("live_fraction") for n, v in by.items()}}


def _load_json(path: str):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def judge_run(run: dict, res: dict, clock_path: str, want_files: int | None,
              need_textscan: bool = False, manifest_tries: int = 4) -> tuple[dict, dict | None]:
    """Check one finished run. Returns (record fields, manifest or None).

    The record fields: `legclock_s` and `results` from the runner's clock record; `check` (see
    check_run); `manifest` (manifest_facts) with its `e2e_s` (elapsed_seconds) and `setup_s`
    lifted out; `max_rss_gb`; `problems`, every reason to reject the run (time-out, exit status,
    bench's checks, an unreadable manifest); and `ok`, true when there are none. A driver adds
    its own problems and recomputes `ok`. The manifest is read (with retries) only for a run
    that exited cleanly; `expect` records what the checks were given, so `summarize.py
    --reverify` can run them again."""
    clock = _load_json(clock_path) if os.path.isfile(clock_path) else None
    problems = []
    if res.get("timed_out"):
        problems.append(f"timed out after {res.get('timeout_s') or 0:g} s and was killed")
    elif res.get("exit_code") != 0:
        problems.append(f"exit status {res.get('exit_code')}")
    chk = check_run(run["log"], clock_path, want_files, need_textscan)
    problems += chk["problems"]
    man, why = (None, "not read: the run did not exit cleanly")
    if res.get("exit_code") == 0 and not res.get("timed_out"):
        man, why = read_manifest_retry(run["out"], tries=manifest_tries)
        if man is None:
            problems.append(why)
    facts = manifest_facts(man) if man else None
    rec = {"legclock_s": ((clock or {}).get("clock") or {}).get("seconds"),
           "results": (clock or {}).get("results"),
           "check": chk, "manifest": facts, "manifest_problem": None if man else why,
           "e2e_s": (facts or {}).get("timing", {}).get("elapsed_seconds"),
           "setup_s": (facts or {}).get("timing", {}).get("setup_seconds"),
           "max_rss_gb": max_rss_gb(run["log"]),
           "expect": {"files": want_files, "textscan": need_textscan},
           "problems": problems, "ok": not problems}
    return rec, man


# ---------------------------------------------------------------------------------------------
# reading outputs (local or s3://, a `?region=` suffix picks the region)
# ---------------------------------------------------------------------------------------------
def _fs_path(uri: str):
    """(pyarrow filesystem, path) for a local path or an s3:// URL."""
    import pyarrow.fs as pafs
    if "://" not in uri:
        return pafs.LocalFileSystem(), uri
    base, _, query = uri.partition("?")
    region = dict(kv.split("=", 1) for kv in query.split("&") if "=" in kv).get("region")
    fs, path = pafs.FileSystem.from_uri(base)
    if region and isinstance(fs, pafs.S3FileSystem):
        fs = pafs.S3FileSystem(region=region)
    return fs, path


def open_table(uri: str):
    """A nova-bf result parquet's ids and scores."""
    import pyarrow.parquet as pq
    fs, path = _fs_path(uri)
    return pq.read_table(path, filesystem=fs, columns=["query_id", "hit_ids", "hit_scores"])


def read_manifests(out_uri: str) -> list[dict]:
    """The `_bf_manifest_*_compute.json` run manifests nova-bf wrote into an output directory."""
    import pyarrow.fs as pafs
    fs, path = _fs_path(out_uri)
    out = []
    for info in fs.get_file_info(pafs.FileSelector(path.rstrip("/"), allow_not_found=True)):
        name = os.path.basename(info.path)
        if info.type == pafs.FileType.File and name.startswith("_bf_manifest_") \
                and name.endswith("_compute.json"):
            with fs.open_input_stream(info.path) as f:
                out.append(json.loads(f.read().decode()))
    return out


def compare(a_uri: str, b_uri: str) -> dict:
    """Compare two outputs of the same search, `a` the reference side and `b` the other: are the
    top-k ids identical, how many queries differ (by order only, by membership, by length), and
    the largest score difference by rank."""
    import numpy as np
    import pyarrow.compute as pc

    a, b = open_table(a_uri), open_table(b_uri)
    out = {"queries_a": a.num_rows, "queries_b": b.num_rows}
    if a.num_rows == 0 or b.num_rows == 0:
        # nothing compared proves nothing: never let it read as identical
        out["error"] = f"no queries to compare ({a.num_rows} vs {b.num_rows} rows)"
        return out
    if a.num_rows != b.num_rows:
        out["error"] = "different number of queries"
        return out
    qa, qb = a["query_id"].to_numpy(), b["query_id"].to_numpy()
    if not np.array_equal(qa, qb):
        # same queries in another order: line b up with a by query id (unique within a search)
        if len(np.unique(qa)) != len(qa) or not np.array_equal(np.sort(qa), np.sort(qb)):
            out["error"] = "the two outputs hold different query ids"
            return out
        pos = {q: i for i, q in enumerate(qb.tolist())}
        b = b.take([pos[q] for q in qa.tolist()])
        out["reordered_rows"] = True
    n_len, n_order, n_member, n_pos = 0, 0, 0, 0
    max_abs, max_rel, max_ulp, max_ulp_top = 0.0, 0.0, 0.0, 0.0
    examples = []
    for s in range(0, a.num_rows, BLOCK):
        ia, ib = a["hit_ids"].slice(s, BLOCK), b["hit_ids"].slice(s, BLOCK)
        sa, sb = a["hit_scores"].slice(s, BLOCK), b["hit_scores"].slice(s, BLOCK)
        la = pc.list_value_length(ia).to_numpy(zero_copy_only=False)
        lb = pc.list_value_length(ib).to_numpy(zero_copy_only=False)
        same_len = la == lb
        n_len += int((~same_len).sum())
        if not same_len.all():   # rare: compare only the rows whose lengths agree
            keep = np.flatnonzero(same_len)
            ia, ib, sa, sb = (x.take(keep) for x in (ia, ib, sa, sb))
            la = la[keep]
        else:
            keep = np.arange(len(la))
        eq = pc.equal(pc.list_flatten(ia), pc.list_flatten(ib)).to_numpy(zero_copy_only=False)
        row_of = np.repeat(np.arange(len(la)), la)
        bad_rows = np.unique(row_of[~eq])
        n_pos += int((~eq).sum())
        for r in bad_rows.tolist():
            if set(ia[r].as_py()) == set(ib[r].as_py()):
                n_order += 1
            else:
                n_member += 1
            if len(examples) < 5:
                # a string query_id column comes back as Python str, which has no .item()
                q = qa[s + int(keep[r])]
                examples.append(q.item() if hasattr(q, "item") else q)
        xa = pc.list_flatten(sa).to_numpy(zero_copy_only=False).astype(np.float32)
        xb = pc.list_flatten(sb).to_numpy(zero_copy_only=False).astype(np.float32)
        if len(xa):
            d = np.abs(xa.astype(np.float64) - xb.astype(np.float64))
            big = np.maximum(np.abs(xa), np.abs(xb))
            ulp = d / np.spacing(big).astype(np.float64)
            # also in ULPs of each query's top score, the unit bench's checks report
            # queries with no hits (a filter that matches nothing) have no top score
            starts = np.concatenate([[0], np.cumsum(la)[:-1]]).astype(np.int64)
            has = la > 0
            top_row = np.zeros(len(la), dtype=np.float32)
            top_row[has] = np.maximum(np.abs(xa[starts[has]]), np.abs(xb[starts[has]]))
            top = np.repeat(top_row, la)
            ulp_top = d / np.spacing(top).astype(np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                rel = np.where(big > 0, d / big, 0.0)
            max_abs = max(max_abs, float(np.nanmax(d)))
            max_rel = max(max_rel, float(np.nanmax(rel)))
            max_ulp = max(max_ulp, float(np.nanmax(ulp)))
            max_ulp_top = max(max_ulp_top, float(np.nanmax(ulp_top)))
    out.update(ids_identical=(n_len == 0 and n_pos == 0), queries_len_differ=n_len,
               queries_order_differ=n_order, queries_members_differ=n_member,
               positions_differ=n_pos, max_abs_score_diff=max_abs, max_rel_score_diff=max_rel,
               max_ulp_score_diff=max_ulp, max_ulp_of_top_score=max_ulp_top,
               example_query_ids=examples)
    return out


def verdict(c: dict) -> str:
    """One line for a `compare` result."""
    if "error" in c:
        return f"ERROR {c['error']}"
    ids = "top-k ids IDENTICAL" if c["ids_identical"] else (
        f"ids differ in {c['queries_order_differ']} queries by order only, "
        f"{c['queries_members_differ']} by membership, {c['queries_len_differ']} by length "
        f"({c['positions_differ']} positions; e.g. query ids {c['example_query_ids']})")
    return (f"{ids}; max score diff {c['max_abs_score_diff']:.3g} abs, "
            f"{c['max_rel_score_diff']:.3g} rel, {c['max_ulp_score_diff']:.2f} ULP of the score, "
            f"{c['max_ulp_of_top_score']:.2f} ULP of the query's top score")


# ---------------------------------------------------------------------------------------------
# summaries
# ---------------------------------------------------------------------------------------------
METRICS = (("legclock_s", "LegClock"), ("search_s", "search_s"), ("wall_s", "wall"))
# with nova-bf's own end-to-end time of the timed run (manifest `timing.elapsed_seconds`)
METRICS_E2E = (("legclock_s", "LegClock"), ("e2e_s", "e2e"), ("search_s", "search_s"),
               ("wall_s", "wall"))


def load_runs(run_dir: str) -> list[dict]:
    out = []
    with open(os.path.join(run_dir, "runs.jsonl")) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                r["search_s"] = ((r.get("timing") or {}).get("bf_bench_search") or {}).get("search_s")
                out.append(r)
    return out


def fmt(v) -> str:
    return "-" if v is None else f"{v:.2f}"


def timing_table(runs: list[dict], configs: list[str], width: int = 14,
                 metrics=METRICS) -> dict:
    """Print, per metric, every timed round and the median per config; return
    {config: {metric: {"rounds": {r: v}, "median": m}}}. Only runs with `ok` count."""
    rounds = sorted({r["round"] for r in runs if r["kind"] == "timed"})
    res = {}
    print("TIMING (seconds; failed or rejected runs are left out of the medians)\n")
    for key, label in metrics:
        print(f"{label:<10} {'config':<{width}}" + "".join(f"{'r' + str(n):>9}" for n in rounds)
              + f"{'median':>10}")
        for c in configs:
            vals = {r["round"]: r.get(key) for r in runs
                    if r["kind"] == "timed" and r["config"] == c and r.get("ok")}
            good = [v for v in vals.values() if v is not None]
            med = statistics.median(good) if good else None
            res.setdefault(c, {})[key] = {"rounds": vals, "median": med}
            cells = "".join(f"{fmt(vals.get(n)):>9}" for n in rounds)
            print(f"{'':<10} {c:<{width}}{cells}{fmt(med):>10}")
        print()
    bad = [r["tag"] for r in runs if r["kind"] == "timed" and not r.get("ok")]
    if bad:
        print(f"FAILED or rejected timed runs (excluded): {bad}\n")
    return res


def _local(run_dir: str, path: str | None, sub: str, name: str) -> str:
    """A run's saved file: the one under this run directory (which may be a copy synced from
    the node), else the path the driver recorded."""
    here = os.path.join(run_dir, sub, name)
    return here if os.path.exists(here) or not path else path


def reverify(run_dir: str, runs: list[dict], extra=None) -> list[dict]:
    """Run the acceptance checks again on every run of `run_dir`, from its saved log and clock
    record and a fresh read of its manifest (S3 outputs need credentials). `extra(run, rec,
    manifest)` may append a driver's own problems to rec["problems"]. Returns the runs with
    their check fields, `problems` and `ok` replaced (the previous verdict kept as `ok_before`),
    prints every run whose verdict changed, and writes them to runs.reverified.jsonl beside
    runs.jsonl, which is left as it is."""
    out = []
    for r in runs:
        log = _local(run_dir, r.get("log"), "logs", f"{r['tag']}.log")
        clock = _local(run_dir, r.get("clock_json"), "legs", f"{r['tag']}.clock.json")
        exp = r.get("expect") or {}
        res = {k: r.get(k) for k in ("exit_code", "timed_out", "timeout_s")}
        rec, man = judge_run({**r, "log": log}, res, clock, exp.get("files"),
                             bool(exp.get("textscan")))
        if extra is not None:
            extra(r, rec, man)
        rec["ok"] = not rec["problems"]
        new = {**r, **rec, "ok_before": r.get("ok")}
        if new["ok"] != r.get("ok"):
            print(f"  reverify {r['tag']}: ok {r.get('ok')} -> {new['ok']}"
                  + (f" ({'; '.join(rec['problems'])})" if rec["problems"] else ""))
        out.append(new)
    with open(os.path.join(run_dir, "runs.reverified.jsonl"), "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"  reverified {len(out)} run(s); written to runs.reverified.jsonl\n")
    return out


def round_values(runs: list[dict], config: str, key: str) -> dict:
    """{round: value} of `key` over the successful timed runs of `config`."""
    return {r["round"]: r.get(key) for r in runs
            if r["kind"] == "timed" and r["config"] == config and r.get("ok")
            and r.get(key) is not None}
