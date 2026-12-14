"""The run manifest each phase writes next to its outputs (see manifest.py),
and the run fingerprint that decides whether partials may be merged at all.

The parquet's schema metadata says what the ground truth IS; the manifest says
what the RUN was — ranks, files, timings, hardware, the filter each search
actually used. These cover the parts a consumer parses: that a manifest lands
for every phase (one per rank when sharded), that it names the outputs it
describes, and that the search-level detail survives from config to JSON.
"""

from __future__ import annotations

import json
import logging
import os
import re

import numpy as np
import pytest

pytest.importorskip("torch")
import pyarrow as pa
import pyarrow.parquet as pq

from nova_bf import twopass as tp
from nova_bf.compute import run_compute
from nova_bf.config import (
    BruteForceConfig,
    CorpusConfig,
    Filter,
    FilterCondition,
    OutputConfig,
    ParamsConfig,
    QueriesConfig,
    RowSelector,
    SearchSpec,
)
from nova_bf.io import ParquetFile
from nova_bf import manifest as run_manifest
from nova_bf.manifest import corpus_fingerprint, gpu_peak
from nova_bf.merge import run_merge

DIM, K = 8, 3


def _write(path, vectors, **columns):
    data = {"dense_embedding": pa.array(vectors.tolist(), type=pa.list_(pa.float32()))}
    data.update({k: pa.array(v) for k, v in columns.items()})
    pq.write_table(pa.table(data), str(path))


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    rng = np.random.default_rng(0)
    tmp = tmp_path_factory.mktemp("manifest")
    cdir = tmp / "corpus"
    cdir.mkdir()
    g = 0
    for fi, n in enumerate((5, 4)):
        rows = rng.standard_normal((n, DIM)).astype(np.float32)
        _write(
            cdir / f"f{fi}.parquet", rows,
            id=[f"c{g + r}" for r in range(n)],
            language=["eng" if (g + r) % 2 == 0 else "fra" for r in range(n)],
        )
        g += n
    qpath = tmp / "queries.parquet"
    _write(qpath, rng.standard_normal((4, DIM)).astype(np.float32), qid=[f"q{i}" for i in range(4)])
    return {"cdir": str(cdir), "qpath": str(qpath)}


def _cfg(ds, out) -> BruteForceConfig:
    return BruteForceConfig(
        corpus=CorpusConfig(path=ds["cdir"], id_column="id"),
        queries=QueriesConfig(path=ds["qpath"], id_column="qid"),
        output=OutputConfig(path=str(out)),
        params=ParamsConfig(io_workers=2),
        searches=[
            SearchSpec(name="plain", metric="dot", k=K),
            SearchSpec(
                name="eng", metric="dot", k=K,
                filter=Filter(must=[FilterCondition(field="language", match="eng")]),
            ),
        ],
    )


def _read(path) -> dict:
    return json.loads(path.read_text())


@pytest.mark.parametrize("failure", ["build", "submit", "drain"])
def test_write_failure_shuts_down_pool(ds, tmp_path, monkeypatch, failure):
    from concurrent.futures import ThreadPoolExecutor
    from nova_bf import compute

    pools = []

    class TrackingPool(ThreadPoolExecutor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.is_writer = kwargs.get("thread_name_prefix") == "bf-write"
            self.submissions = 0
            self.shutdown_options = None
            if self.is_writer:
                pools.append(self)

        def submit(self, *args, **kwargs):
            self.submissions += 1
            if self.is_writer and failure == "submit" and self.submissions == 2:
                raise RuntimeError("injected write failure")
            return super().submit(*args, **kwargs)

        def shutdown(self, **kwargs):
            self.shutdown_options = kwargs
            return super().shutdown(**kwargs)

    monkeypatch.setattr(compute, "ThreadPoolExecutor", TrackingPool)
    original_build = compute.build_result_table
    builds = 0

    def build(*args, **kwargs):
        nonlocal builds
        builds += 1
        if failure == "build" and builds == 2:
            raise RuntimeError("injected write failure")
        return original_build(*args, **kwargs)

    monkeypatch.setattr(compute, "build_result_table", build)
    if failure == "drain":
        def fail_write(*args, **kwargs):
            raise RuntimeError("injected write failure")
        monkeypatch.setattr(compute.Store, "write", fail_write)
    cfg = _cfg(ds, tmp_path)
    if failure == "drain":
        cfg.searches = [SearchSpec(name=f"s{i}", metric="dot", k=K) for i in range(33)]
    with pytest.raises(RuntimeError, match="injected write failure"):
        run_compute(cfg)
    assert len(pools) == 1
    assert pools[0].shutdown_options == {"wait": True, "cancel_futures": True}
    assert not any(t.is_alive() for t in pools[0]._threads)
    assert not list(tmp_path.glob("*manifest*.json"))
    if failure == "drain":
        assert pools[0].submissions == 32


def test_scan_failure_before_id_coordinator_starts(ds, tmp_path, monkeypatch):
    from threading import Event, Thread
    from nova_bf import compute

    release = Event()
    coordinators = []
    reads = []

    def thread(*args, **kwargs):
        target = kwargs.get("target")
        if target is not None and target.__name__ == "_rank_ids":
            def delayed():
                if release.wait(10):
                    target()
            kwargs["target"] = delayed
            worker = Thread(*args, **kwargs)
            coordinators.append(worker)
            return worker
        return Thread(*args, **kwargs)

    original_read = compute.Store.read_columns

    def read(store, path, columns, *args, **kwargs):
        if str(path).startswith(ds["cdir"]):
            if columns == ["id"]:
                reads.append(path)
            else:
                raise RuntimeError("injected scan failure")
        return original_read(store, path, columns, *args, **kwargs)

    # Injects its scan failure through Store.read_columns: pin the pyarrow path.
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "0")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_COLUMNS", "0")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_SPARSE", "0")
    monkeypatch.setattr(compute, "Thread", thread)
    monkeypatch.setattr(compute.Store, "read_columns", read)
    cfg = _cfg(ds, tmp_path)
    cfg.params.tiebreak = "id"
    try:
        with pytest.raises(RuntimeError, match="a reader thread failed") as exc:
            run_compute(cfg)
        assert str(exc.value.__cause__) == "injected scan failure"
    finally:
        release.set()
        for worker in coordinators:
            worker.join(timeout=10)
    assert len(coordinators) == 1
    assert not coordinators[0].is_alive()
    assert reads == []


def test_single_node_manifest_describes_the_run(ds, tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("NOVA_BF_PINNED", raising=False)
    monkeypatch.delenv("NOVA_BF_HOST_POOL_POISON", raising=False)
    out = tmp_path / "single"
    out.mkdir()
    cfg = _cfg(ds, out)
    with caplog.at_level(logging.INFO, logger="nova_bf"):
        results = run_compute(cfg)

    doc = _read(out / "_bf_manifest_queries_compute.json")
    assert doc["phase"] == "compute"
    assert doc["destination"] == str(out)
    assert doc["source"]["corpus"]["path"] == ds["cdir"]
    assert doc["source"]["queries"]["path"] == ds["qpath"]
    assert doc["tiebreak"] == "ordinal"
    # CLI/param overrides land as what RAN, not what the YAML said.
    assert doc["params"]["io_workers"] == 2
    assert doc["params"]["dense_transfer"] == {
        "mode": 2,
        "pinned_slices": 0,
        "copy_stream_slices": 0,
    }
    # Two files through a CPU run's pageable pool (2 x io_workers + 1 allowed).
    pool = doc["params"]["dense_host_pool"]
    assert pool["buffers_max"] == 5 and pool["pinned"] is False and pool["poison"] is False
    assert 1 <= pool["buffers"] <= 2 and pool["created"] == pool["buffers"]
    assert pool["created"] + pool["reused"] == 2 and pool["grown"] == 0
    assert doc["sharding"] == {
        "num_jobs": None, "job_rank": None,
        "corpus_files_total": 2, "corpus_files_this_worker": 2,
        "max_files": None, "partial_slice": False,
    }
    # Which code produced it, and where it ran — an orphan manifest can't be
    # traced back to a rank's log.
    assert doc["code"]["python_version"]
    assert doc["code"]["numpy_version"] and doc["code"]["pyarrow_version"]
    if "git_commit" in doc["code"]:  # absent for a wheel install / no git
        assert len(doc["code"]["git_commit"]) == 40
        assert doc["code"]["git_describe"] and doc["code"]["git_branch"]
        assert isinstance(doc["code"]["git_dirty"], bool)
    if "supernova_version" in doc["code"]:  # absent outside a repo checkout
        assert doc["code"]["supernova_version"].count(".") == 2
    assert doc["job"]["hostname"] and doc["job"]["pid"] > 0

    # The corpus as an ORDERED file list: hit ids are derived from the global
    # file index, so the order is part of the id scheme.
    fp = doc["source"]["corpus"]["fingerprint"]
    assert fp["files"] == 2
    assert len(fp["sha256"]) == 64
    assert fp["first"].endswith("f0.parquet") and fp["last"].endswith("f1.parquet")

    # `params` is what RAN: sizes resolved at runtime, not the configured nulls.
    assert doc["params"]["batch_size_by_vector_type"] == {"dense": 8192}  # the dense_batch_size default

    assert doc["counts"]["queries_in_file"] == 4
    assert doc["counts"]["queries_searched"] == 4  # no search subsets its rows
    assert doc["counts"]["corpus_rows_scanned"] == 9
    assert doc["timing"]["elapsed_seconds"] >= 0
    # the final top-K sort + copy-back is timed on its own, and `search_seconds`
    # is the scan plus it (the figure comparable with a baseline's timed pass)
    t = doc["timing"]
    assert t["result_sort_seconds"] >= 0
    assert abs(t["search_seconds"] - (t["scan_seconds"] + t["result_sort_seconds"])) <= 0.011
    assert t["search_seconds"] <= t["elapsed_seconds"] + 0.011
    # ...and the same figure is in the log, where benchmark scripts read it
    # (runs/dense/parity_summary.py, the filtered run.sh / realfile.sh): one
    # line per run, after the bf-bench line, equal to the manifest's values
    lines = [r.getMessage() for r in caplog.records
             if r.getMessage().startswith(("bf-bench-search ", "bf-bench io_workers"))]
    assert [x.split()[0] for x in lines] == ["bf-bench", "bf-bench-search"]
    m = re.fullmatch(r"bf-bench-search search_s=([\d.]+) scan_s=([\d.]+) "
                     r"result_sort_s=([\d.]+) setup_s=([\d.]+)", lines[1])
    assert m, lines[1]
    assert abs(float(m.group(1)) - t["search_seconds"]) <= 0.011
    assert abs(float(m.group(2)) - t["scan_seconds"]) <= 0.011
    assert abs(float(m.group(3)) - t["result_sort_seconds"]) <= 0.0011
    # the setup phase (kernel precompilation) is timed apart from the scan
    assert abs(float(m.group(4)) - t["setup_seconds"]) <= 0.0011
    assert t["setup_seconds"] <= t["elapsed_seconds"] + 0.011
    assert doc["params"]["precompile"]["scan_compiles"] == 0

    # Every search it computed, with the filter that defined it.
    by_name = {s["name"]: s for s in doc["searches"]}
    assert set(by_name) == {"plain", "eng"}
    assert by_name["plain"]["filter"] is None
    assert by_name["eng"]["filter"]["must"][0]["match"] == "eng"
    assert by_name["plain"]["k"] == K
    assert by_name["plain"]["corpus_dtype"] == "float32"
    assert by_name["plain"]["queries"] == 4
    # A whole-corpus run can report short top-Ks; the outputs it names exist.
    assert by_name["plain"]["queries_short_of_k"] == 0
    assert sorted(doc["output_files"]) == sorted(
        p.rsplit("/", 1)[-1] for p in results.values()
    )
    for name in doc["output_files"]:
        assert (out / name).exists()


def test_compute_records_result_write_time(ds, tmp_path, monkeypatch, caplog):
    """Each search's write duration lands in its manifest entry and its `wrote`
    log line; the run totals separate blocked time from summed write time."""
    import time as _time
    from nova_bf import compute

    # A slow writer, so the recorded durations have a known lower bound.
    delay = 0.05
    original_write = compute.Store.write

    def slow_write(self, filename, table):
        _time.sleep(delay)
        return original_write(self, filename, table)

    monkeypatch.setattr(compute.Store, "write", slow_write)
    out = tmp_path / "write-timing"
    out.mkdir()
    with caplog.at_level(logging.INFO, logger="nova_bf"):
        run_compute(_cfg(ds, out))

    doc = _read(out / "_bf_manifest_queries_compute.json")
    per_search = {s["name"]: s["timing"] for s in doc["searches"]}
    assert set(per_search) == {"plain", "eng"}
    for t in per_search.values():
        assert t["write_seconds"] >= delay
        assert t["build_seconds"] >= 0
    t = doc["timing"]
    summed = sum(s["write_seconds"] for s in per_search.values())
    assert abs(t["write_seconds_summed"] - summed) <= 0.003
    assert t["result_build_seconds"] >= 0
    # The main thread only waits while some write is running, so the blocked
    # time can never exceed the writes' summed durations.
    assert 0 <= t["write_wait_seconds"] <= t["write_seconds_summed"] + 0.01

    msgs = [r.getMessage() for r in caplog.records]
    wrote = {}
    for m in msgs:
        mm = re.fullmatch(r"search='(\w+)' wrote \S+ \(\d+ queries\) write_s=([\d.]+)", m)
        if mm:
            wrote[mm.group(1)] = float(mm.group(2))
    assert set(wrote) == {"plain", "eng"}
    for name, secs in wrote.items():
        assert abs(secs - per_search[name]["write_seconds"]) <= 0.0011
    lines = [m for m in msgs if m.startswith("bf-bench-write ")]
    assert len(lines) == 1, lines
    m = re.fullmatch(r"bf-bench-write searches=2 result_build_s=([\d.]+) "
                     r"write_wait_s=([\d.]+) write_s_summed=([\d.]+)", lines[0])
    assert m, lines[0]
    assert abs(float(m.group(1)) - t["result_build_seconds"]) <= 0.0011
    assert abs(float(m.group(2)) - t["write_wait_seconds"]) <= 0.0011
    assert abs(float(m.group(3)) - t["write_seconds_summed"]) <= 0.0011


def test_manifest_records_the_configured_twopass_policy(ds, tmp_path):
    out = tmp_path / "twopass-off"
    out.mkdir()
    cfg = _cfg(ds, out)
    cfg.params.two_pass = "off"

    run_compute(cfg)

    doc = _read(out / "_bf_manifest_queries_compute.json")
    assert doc["params"]["two_pass"] == "off"
    twopass = doc["params"]["kernels"]["twopass"]
    assert twopass["policy"] == "off"
    assert twopass["permitted"] is False
    assert twopass["live_row_audit_rate"] == tp.DEFAULT_AUDIT_RATE


def test_manifest_records_the_live_row_audit_sampling_rate(ds, tmp_path,
                                                            monkeypatch):
    """The manifest must state whether live-row verification was sampled."""
    monkeypatch.setenv("NOVA_BF_TWOPASS_AUDIT", "7")
    out = tmp_path / "audit-rate"
    out.mkdir()

    run_compute(_cfg(ds, out))

    doc = _read(out / "_bf_manifest_queries_compute.json")
    assert (doc["params"]["kernels"]["twopass"]
            ["live_row_audit_rate"]) == 7


def test_sharded_run_writes_one_manifest_per_rank_and_a_merge_manifest(ds, tmp_path):
    out = tmp_path / "sharded"
    out.mkdir()
    cfg = _cfg(ds, out)
    num_jobs = 2
    for rank in range(num_jobs):
        run_compute(cfg, num_jobs=num_jobs, job_rank=rank)

    mdir = out / "_bf_manifest_queries_compute"
    ranks = sorted(mdir.glob("rank*.json"))
    assert [p.name for p in ranks] == ["rank000.json", "rank001.json"]
    per_rank = [_read(p) for p in ranks]
    # Every rank fingerprints the corpus BEFORE its stride slice, so the hash is
    # about the corpus, not the slice — ranks that disagree here disagreed about
    # the corpus itself (an include/exclude drift), which is the failure this
    # is meant to expose.
    fps = {json.dumps(d["source"]["corpus"]["fingerprint"], sort_keys=True) for d in per_rank}
    assert len(fps) == 1
    for rank, doc in enumerate(per_rank):
        assert doc["sharding"]["job_rank"] == rank
        assert doc["sharding"]["num_jobs"] == num_jobs
        assert doc["sharding"]["corpus_files_total"] == 2
        assert doc["sharding"]["corpus_files_this_worker"] == 1
        # A partial's short-of-k count would describe a stride slice, not the
        # ground truth, so it is deliberately absent.
        assert "queries_short_of_k" not in doc["searches"][0]
        for name in doc["output_files"]:
            assert (out / name).exists()
    # The ranks together cover the corpus exactly once.
    assert sum(d["counts"]["corpus_rows_scanned"] for d in per_rank) == 9

    run_merge(cfg)
    # ONE MANIFEST PER SEARCH, always -- there is no run-level merge manifest.
    assert not (out / "_bf_manifest_queries_merge.json").exists()
    by_name = {}
    for spec in cfg.searches:
        doc = _read(out / f"_bf_manifest_queries_merge/{spec.name}.json")
        assert doc["phase"] == "merge"
        assert doc["counts"]["partials_merged"] == num_jobs
        assert doc["counts"]["queries"] == 4
        # Merge never opens the corpus, so it has no file list to fingerprint —
        # the compute manifests own that, and `partial_dir` traces back to them.
        assert "fingerprint" not in doc["source"]["corpus"]
        assert [e["name"] for e in doc["searches"]] == [spec.name]
        by_name[spec.name] = doc["searches"][0]
        for name in doc["output_files"]:
            assert (out / name).exists()
    assert by_name["eng"]["partials"] == num_jobs
    assert by_name["eng"]["filter"]["must"][0]["match"] == "eng"
    # Storage dtypes are carried off the partials, not re-derived from a corpus
    # merge never opens.
    assert by_name["eng"]["corpus_dtype"] == "float32"


def test_manifest_failure_does_not_fail_the_run(ds, tmp_path, monkeypatch, caplog):
    """A manifest records outputs that already landed — losing it must not lose
    them (a multi-hour GT run is not worth an S3 hiccup on a 4 KB PUT)."""
    import nova_bf.io as bf_io

    out = tmp_path / "boom"
    out.mkdir()

    def explode(self, filename, data):
        raise OSError("simulated storage failure")

    monkeypatch.setattr(bf_io.Store, "write_bytes", explode)
    results = run_compute(_cfg(ds, out))

    assert not list(out.glob("_bf_manifest*"))
    for path in results.values():  # the parquets are still there and readable
        assert pq.read_table(path).num_rows == 4


def test_corpus_fingerprint_is_order_sensitive():
    """Reordering the corpus is not the same corpus: `make_point_id` and the
    ordinal tie-break both key off the global file index, so two runs over the
    same files in a different order produce different hit ids."""
    files = [ParquetFile(read_path=f"bucket/c/f{i}.parquet", key=f"c/f{i}.parquet") for i in range(3)]
    base = corpus_fingerprint(files)
    assert base["files"] == 3
    assert corpus_fingerprint(list(files)) == base  # stable across calls
    assert corpus_fingerprint(files[::-1])["sha256"] != base["sha256"]
    assert corpus_fingerprint(files[:2])["sha256"] != base["sha256"]
    # Hashed over the loader key (what make_point_id consumes), not read_path,
    # so the same logical corpus fingerprints the same from a different mount.
    moved = [ParquetFile(read_path=f"other-bucket/{f.key}", key=f.key) for f in files]
    assert corpus_fingerprint(moved)["sha256"] == base["sha256"]
    assert corpus_fingerprint([]) == {"files": 0, "sha256": corpus_fingerprint([])["sha256"],
                                      "first": None, "last": None}


def test_gpu_peak_is_empty_without_cuda():
    assert gpu_peak("cpu") == {}
    assert gpu_peak(None) == {}


def _maps(paths):
    """/proc/self/maps text mapping each of `paths` (fake addresses)."""
    return "".join(f"7f00-7f01 r-xp 00000000 08:01 1 {p}\n" for p in paths)


def _pip_cuda_lib(name):
    """A real pip-wheel CUDA library file (torch's nvidia/ dir), or None."""
    import glob
    import site

    hits = sorted(p for d in site.getsitepackages()
                  for p in glob.glob(os.path.join(d, "nvidia", "cu*", "lib", name))
                  + glob.glob(os.path.join(d, "nvidia", "*", "lib", name)))
    return hits[0] if hits else None


def test_loaded_cuda_libraries_names_each_copy_and_moves_two_copies_to_duplicates():
    from nova_bf.manifest import loaded_cuda_libraries

    got = loaded_cuda_libraries("cuda", _maps([
        "/env/lib/libcublas.so.13.4.1.3", "/env/lib/libcublas.so.13.4.1.3",   # one file, 2 maps
        "/env/lib/libcublasLt.so.13", "/site/nvidia/cu13/lib/libcublasLt.so.13",
        "/site/nvidia/cu13/lib/libcurand.so.10", "/site/nvidia/cu13/lib/libnvJitLink.so.13",
        "/site/nvidia/cu13/lib/libnvrtc-builtins.so.13.2",
        "/env/lib/libcudart.so.13", "/env/lib/libtorch_cuda.so", "/env/lib/libcublas_fake.txt",
        "/env/lib/libcusolverMg.so.12", "/env/lib/libcufftw.so.12",   # other libraries
    ]))
    # the fake files cannot be asked: version "" (never loaded, never raises)
    assert got["cuda_libraries"] == {
        "libcublas": {"path": "/env/lib/libcublas.so.13.4.1.3", "version": ""},
        "libcudart": {"path": "/env/lib/libcudart.so.13", "version": ""},
        "libcurand": {"path": "/site/nvidia/cu13/lib/libcurand.so.10", "version": ""},
        "libnvJitLink": {"path": "/site/nvidia/cu13/lib/libnvJitLink.so.13", "version": ""},
        "libnvrtc-builtins": {"path": "/site/nvidia/cu13/lib/libnvrtc-builtins.so.13.2",
                              "version": ""},
    }
    # two copies: no single one can be named, so both go to the duplicates
    assert got["cuda_library_duplicates"] == {"libcublasLt": [
        {"path": "/env/lib/libcublasLt.so.13", "version": ""},
        {"path": "/site/nvidia/cu13/lib/libcublasLt.so.13", "version": ""}]}
    assert got["cublas_version"] == ""


def test_loaded_cuda_libraries_is_empty_unless_the_run_used_cuda():
    from nova_bf.manifest import loaded_cuda_libraries

    # a CPU run still maps the libraries (import torch) but never used them
    maps = _maps(["/site/nvidia/cu13/lib/libcublas.so.13", "/site/nvidia/cu13/lib/libcudart.so.13"])
    assert loaded_cuda_libraries("cpu", maps) == {}
    assert loaded_cuda_libraries(None, maps) == {}
    # a CUDA run with nothing mapped (or no /proc): the empty record, not {}
    empty = {"cuda_libraries": {}, "cuda_library_duplicates": {}, "cublas_version": ""}
    assert loaded_cuda_libraries("cuda", _maps(["/usr/lib/libc.so.6"])) == empty
    assert loaded_cuda_libraries("cuda:0", _maps([])) == empty


def test_loaded_cuda_libraries_reads_each_real_version():
    """With torch's pip wheels on disk, each mapped copy reports its own
    version (no GPU needed): cuBLAS / cuRAND MAJOR.MINOR.PATCH, the CUDA
    runtime MAJOR.MINOR."""
    import ctypes

    from nova_bf.manifest import loaded_cuda_libraries

    paths = [_pip_cuda_lib("libcublasLt.so.*[0-9]"), _pip_cuda_lib("libcublas.so.*[0-9]"),
             _pip_cuda_lib("libcudart.so.*[0-9]"), _pip_cuda_lib("libcurand.so.*[0-9]")]
    if None in paths:
        pytest.skip("no pip CUDA wheels in this environment")
    for p in paths:
        ctypes.CDLL(p)   # this test maps them itself (already mapped: a no-op)
    got = loaded_cuda_libraries("cuda")   # the REAL /proc/self/maps
    if got["cuda_library_duplicates"]:
        pytest.skip(f"this test process maps two copies: {got['cuda_library_duplicates']}")
    libs = got["cuda_libraries"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", got["cublas_version"]), got
    assert got["cublas_version"] == libs["libcublas"]["version"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", libs["libcurand"]["version"]), got
    assert re.fullmatch(r"\d+\.\d+", libs["libcudart"]["version"]), got


def test_loaded_cuda_library_version_never_maps_a_new_copy(tmp_path):
    """The version is asked through a handle on the ALREADY-mapped file
    (RTLD_NOLOAD): a copy that is not mapped stays unmapped and gets ""."""
    import shutil

    from nova_bf.manifest import _mapped_cuda_libraries, loaded_cuda_libraries

    src = _pip_cuda_lib("libcudart.so.*[0-9]")
    if src is None:
        pytest.skip("no pip CUDA runtime wheel in this environment")
    copy = os.path.realpath(str(tmp_path / os.path.basename(src)))
    shutil.copyfile(src, copy)   # another file: not the mapped one, if any
    got = loaded_cuda_libraries("cuda", _maps([copy]))
    assert got["cuda_libraries"] == {"libcudart": {"path": copy, "version": ""}}
    assert copy not in _mapped_cuda_libraries().get("libcudart", [])


def test_query_counts_distinguish_the_file_from_what_was_searched(ds, tmp_path):
    """With `rows` subsets a search covers fewer queries than the file holds, so
    the two counts must not be one field: a reader taking `queries` for "queries
    searched" would overstate every subsetted run."""
    out = tmp_path / "subset"
    out.mkdir()
    cfg = BruteForceConfig(
        corpus=CorpusConfig(path=ds["cdir"], id_column="id"),
        queries=QueriesConfig(path=ds["qpath"], id_column="qid"),
        output=OutputConfig(path=str(out)),
        params=ParamsConfig(io_workers=2),
        searches=[
            SearchSpec(name="a", metric="dot", k=K,
                       rows=RowSelector(column="qid", isin=["q0", "q1"])),
            # overlaps `a` on q1: the union is 3 rows, not the 4 a sum would give
            SearchSpec(name="b", metric="dot", k=K,
                       rows=RowSelector(column="qid", isin=["q1", "q2"])),
        ],
    )
    run_compute(cfg)

    doc = _read(out / "_bf_manifest_queries_compute.json")
    assert doc["counts"]["queries_in_file"] == 4
    assert doc["counts"]["queries_searched"] == 3
    by_name = {s["name"]: s for s in doc["searches"]}
    assert by_name["a"]["queries"] == 2 and by_name["b"]["queries"] == 2
    assert by_name["a"]["rows"] == {"column": "qid", "isin": ["q0", "q1"]}


# ---------------------------------------------------------------------------
# provenance the document is supposed to carry
# ---------------------------------------------------------------------------


def test_code_versions_reports_git_for_an_in_repo_checkout():
    import pathlib
    import shutil
    import subprocess

    pkg = pathlib.Path(run_manifest.__file__).resolve().parent
    inside = shutil.which("git") and subprocess.run(
        ["git", "-C", str(pkg), "rev-parse", "--is-inside-work-tree"],
        capture_output=True, text=True).stdout.strip() == "true"
    if not inside:
        pytest.skip("nova_bf is not inside a git checkout here (e.g. a staged copy "
                    "on a test node), so there is no commit to report")
    info = run_manifest.code_versions()
    assert info.get("git_commit"), "in-repo run should still report a commit"
    assert len(info["git_commit"]) >= 7


def test_code_versions_omits_git_when_the_repo_is_not_ours(monkeypatch, tmp_path):
    """A wheel install inside an unrelated checkout: git walks upward and
    answers about that repo. A plausible sha for the wrong code is worse than
    no sha, so the whole git block must drop out."""
    # Patch the module's own __file__ (which `pkg_dir` is derived from) rather
    # than os.path.abspath — patching that also changes os.path.realpath, which
    # calls it internally, so the check would compare two fake paths and agree.
    pkg = tmp_path / "site-packages" / "nova_bf"
    pkg.mkdir(parents=True)
    monkeypatch.setattr(run_manifest, "__file__", str(pkg / "manifest.py"))

    class R:
        def __init__(self, out): self.stdout = out

    def fake_run(cmd, **kw):
        if "--show-toplevel" in cmd:
            return R("/some/other/repo\n")     # does NOT contain pkg_dir
        return R("deadbeef\n")

    monkeypatch.setattr(run_manifest.subprocess, "run", fake_run)
    info = run_manifest.code_versions()
    assert "git_commit" not in info, (
        "git answered about a repo that does not contain this package")
    assert info.get("python_version"), "non-git fields must still be reported"


def test_detect_compute_records_the_gpu_uuid_and_driver(monkeypatch):
    import types
    import urllib.request

    import torch

    def no_imds(*a, **kw):
        raise OSError("no instance metadata here")

    monkeypatch.setattr(urllib.request, "urlopen", no_imds)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: "NVIDIA A10G")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda i=0: types.SimpleNamespace(total_memory=24 << 30,
                                                          uuid="1234-abcd"))
    monkeypatch.setattr(run_manifest, "_nvidia_driver", lambda: "580.159.04")
    got = run_manifest.detect_compute("cuda")
    assert got["gpu"] == "NVIDIA A10G" and got["gpu_uuid"] == "GPU-1234-abcd"
    assert got["driver_version"] == "580.159.04" and got["gpu_total_bytes"] == 24 << 30
    assert "instance_type" not in got                      # off EC2
    # the paper launcher's variables are not recorded by nova-bf
    monkeypatch.setenv("PAPER_STACK_SHA", "a" * 64)
    assert not any(k.startswith("paper_") for k in run_manifest.detect_compute("cuda"))


def test_nvidia_driver_parses_proc(tmp_path):
    p = tmp_path / "version"
    p.write_text("NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  580.159.04  "
                 "Release Build  (dvs-builder@U16-I1-N08-12-1)  Thu Oct  2 2025\n")
    assert run_manifest._nvidia_driver(str(p)) == "580.159.04"
    p.write_text("NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.82.07  Sun Aug 3\n")
    assert run_manifest._nvidia_driver(str(p)) == "580.82.07"


def test_duplicate_cuda_libraries_refuse_a_cuda_run_unless_overridden(monkeypatch):
    dup = _maps(["/env/lib/libcusparse.so.12", "/site/nvidia/cu13/lib/libcusparse.so.12",
                 "/site/nvidia/cu13/lib/libcublas.so.13"])
    monkeypatch.delenv(run_manifest.ALLOW_DUPLICATE_CUDA_LIBS_ENV, raising=False)
    with pytest.raises(RuntimeError, match=r"(?s)two copies of a CUDA library.*libcusparse: "
                                           r"/env/lib/libcusparse.so.12, /site/"):
        run_manifest.refuse_duplicate_cuda_libraries("cuda", dup)
    with pytest.raises(RuntimeError, match="libcusparse"):
        run_manifest.refuse_duplicate_cuda_libraries("cuda:0", dup)
    # not refused: a CPU run (it never used them), one copy of each, the override
    run_manifest.refuse_duplicate_cuda_libraries("cpu", dup)
    run_manifest.refuse_duplicate_cuda_libraries(
        "cuda", _maps(["/site/nvidia/cu13/lib/libcusparse.so.12"]))
    monkeypatch.setenv(run_manifest.ALLOW_DUPLICATE_CUDA_LIBS_ENV, "1")
    run_manifest.refuse_duplicate_cuda_libraries("cuda", dup)


def test_run_compute_refuses_duplicate_cuda_libraries_before_any_read(ds, tmp_path, monkeypatch):
    """The start-of-run check, wired in: a (stand-in) CUDA run that maps two
    copies stops before it reads anything or writes any output."""
    from nova_bf import compute

    monkeypatch.delenv(run_manifest.ALLOW_DUPLICATE_CUDA_LIBS_ENV, raising=False)
    seen = []
    real = run_manifest.refuse_duplicate_cuda_libraries

    def as_cuda(device, maps_text=None):
        seen.append(device)
        return real("cuda", _maps(["/a/libcublas.so.13", "/b/libcublas.so.13"]))

    monkeypatch.setattr(run_manifest, "refuse_duplicate_cuda_libraries", as_cuda)
    read = []
    monkeypatch.setattr(compute.Store, "read_columns",
                        lambda *a, **k: read.append(a) or (_ for _ in ()).throw(AssertionError))
    out = tmp_path / "dup"
    out.mkdir()
    with pytest.raises(RuntimeError, match="two copies of a CUDA library"):
        run_compute(_cfg(ds, out))
    # The device run_compute itself chose (cpu on a laptop, cuda on a GPU box).
    import torch

    assert seen == [compute._select_device(torch)], seen
    assert not read and not list(out.iterdir())


# --- 18 + today's additions: the manifest records what RAN ----------------


def _clear_switches(monkeypatch):
    for var in ("NOVA_BF_NO_PRUNE", "NOVA_BF_NO_FOLD_KERNEL",
                "NOVA_BF_NO_TOPK_KERNEL", "NOVA_BF_NO_TWOPASS",
                "NOVA_BF_NO_FUSED_ROWMAX", "NOVA_BF_NO_SPARSE_POSTING",
                "NOVA_BF_PQ_MASK", "NOVA_BF_NO_TEXT_BITS_KERNEL"):
        monkeypatch.delenv(var, raising=False)


def test_kernel_usage_reports_the_resolved_switches(monkeypatch):
    _clear_switches(monkeypatch)
    got = run_manifest.kernel_usage(0)
    assert {k: v["permitted"] for k, v in got.items()} == {
        "prune": True, "fold_kernel": True, "topk_kernel": True,
        "twopass": True, "fused_rowmax_kernel": True,
        "sparse_posting_kernel": True, "per_query_mask": True,
        "text_bits_kernel": True}

    monkeypatch.setenv("NOVA_BF_NO_PRUNE", "1")
    monkeypatch.setenv("NOVA_BF_NO_FOLD_KERNEL", "1")
    got = run_manifest.kernel_usage(0)
    assert {k: v["permitted"] for k, v in got.items()} == {
        "prune": False, "fold_kernel": False, "topk_kernel": True,
        "twopass": True, "fused_rowmax_kernel": True,
        "sparse_posting_kernel": True, "per_query_mask": True,
        "text_bits_kernel": True}

    # `""` is unset-shaped and must not read as "disabled"
    monkeypatch.setenv("NOVA_BF_NO_PRUNE", "")
    assert run_manifest.kernel_usage(0)["prune"]["permitted"] is True

    # the packed per-query mask path is off only when `nosync` is forced
    for mode, permitted in (("packed", True), ("nosync", False), ("", True)):
        monkeypatch.setenv("NOVA_BF_PQ_MASK", mode)
        assert run_manifest.kernel_usage(0)["per_query_mask"]["permitted"] is permitted


def test_kernel_usage_records_a_configured_twopass_opt_out(monkeypatch):
    _clear_switches(monkeypatch)

    got = run_manifest.kernel_usage(0, two_pass_policy="off")["twopass"]

    assert got["policy"] == "off"
    assert got["permitted"] is False


def test_a_missing_triton_does_not_report_the_twopass_as_unavailable(monkeypatch):
    """`kernels.twopass.unavailable` must mean the two-pass turned ITSELF off.

    A machine without Triton still runs the two-pass: pass one takes
    `approx_rowmax`'s portable chunked row max and the bound is unchanged. So
    the Triton import error belongs to `fused_rowmax_kernel`, which is the
    entry that describes the kernel — reporting it under `twopass` would have
    the manifest call a feature that ran unavailable, which is the one thing
    the manifest must not get wrong.
    """
    from nova_bf import twopass

    _clear_switches(monkeypatch)
    # Exactly the state the module lands in when `import triton` fails.
    monkeypatch.setattr(twopass, "_UNAVAILABLE", "ImportError: no module triton")
    monkeypatch.setattr(twopass, "_gemm_rowmax", None)
    monkeypatch.setattr(twopass, "_rowmax_scaled", None)
    got = run_manifest.kernel_usage(0)
    assert got["twopass"]["unavailable"] is None, got["twopass"]
    assert got["twopass"]["permitted"] is True
    assert "triton" in got["fused_rowmax_kernel"]["unavailable"]

    # A real two-pass disable IS reported there.
    monkeypatch.setattr(twopass, "_DISABLED_REASON", "a height failed")
    got = run_manifest.kernel_usage(0)
    assert got["twopass"]["unavailable"] == "a height failed"


def test_kernel_usage_reports_what_RAN_not_what_was_permitted(monkeypatch):
    """The finding this replaced: `kernel_switches()` returned the three
    `NOVA_BF_NO_*` vars and called them "ACTIVE", so a kernel that was
    permitted but never executed — no triton, a shape its gate refuses, or a
    `disable()` after a launch failure — was recorded as active for the whole
    run. The manifest exists to say what produced a ground truth, so that was
    the one thing it must not get wrong."""
    from nova_bf import merge_triton, topk_triton

    _clear_switches(monkeypatch)

    # Permitted, but nothing ever launched.
    monkeypatch.setattr(topk_triton, "_LAUNCHES", 0)
    monkeypatch.setattr(merge_triton, "_LAUNCHES", 0)
    got = run_manifest.kernel_usage(0)
    for name in ("prune", "fold_kernel", "topk_kernel"):
        assert got[name]["permitted"] is True
        assert got[name]["launches"] == 0, \
            f"{name} reports launches it never made"

    # Now they ran. `permitted` alone could not tell these two states apart.
    monkeypatch.setattr(topk_triton, "_LAUNCHES", 41)
    monkeypatch.setattr(merge_triton, "_LAUNCHES", 7)
    got = run_manifest.kernel_usage(1234)
    assert got["topk_kernel"]["launches"] == 41
    assert got["fold_kernel"]["launches"] == 7
    assert got["prune"]["launches"] == 1234


def test_kernel_usage_shows_a_kernel_that_ran_then_STOPPED(monkeypatch):
    """The combination the old report could not express at all: a kernel that
    worked for most of a run and then `disable()`d itself after a launch
    failure, leaving the rest of a long run substantially slower on the portable
    path. `launches > 0` with a reason set is the signature."""
    from nova_bf import topk_triton

    _clear_switches(monkeypatch)
    monkeypatch.setattr(topk_triton, "_LAUNCHES", 900)
    monkeypatch.setattr(topk_triton, "_UNAVAILABLE",
                        "RuntimeError: CUDA error: out of memory")

    got = run_manifest.kernel_usage(0)["topk_kernel"]
    assert got["permitted"] is True
    assert got["launches"] == 900
    assert got["unavailable"] == "RuntimeError: CUDA error: out of memory", \
        "a mid-run disable must be visible in the manifest"


class _StubKernel:
    """Stands in for a Triton JIT kernel: `_kernel[(grid,)](args...)`."""

    def __init__(self):
        self.calls = 0

    def __getitem__(self, grid):
        def launch(*a, **kw):
            self.calls += 1
        return launch


def _no_cuda_device(monkeypatch):
    """`torch.cuda.device(cpu_tensor.device)` raises `ValueError: Expected a
    cuda device`, so the launch site cannot be reached on CPU without this."""
    import contextlib

    import torch
    monkeypatch.setattr(torch.cuda, "device",
                        lambda dev: contextlib.nullcontext())


def test_topk_kernel_launch_site_increments_the_counter(monkeypatch):
    """The counter must sit at the LAUNCH, not somewhere merely reachable.

    A CPU box never launches either Triton kernel, so removing the increment
    is invisible to every other test here — it was a surviving mutant. This
    stubs the kernel object and the CUDA device guard so the launch site itself
    executes, then asserts the count moved.
    """
    import torch

    from nova_bf import topk_triton

    stub = _StubKernel()
    monkeypatch.setattr(topk_triton, "_cutfill", stub)
    monkeypatch.setattr(topk_triton, "_LAUNCHES", 0)
    _no_cuda_device(monkeypatch)

    scores = torch.zeros((3, 8), dtype=torch.float32)
    ordinal = torch.arange(8, dtype=torch.int64)
    topk_triton.topk(scores, ordinal, k=4)

    assert stub.calls == 1, "the kernel was not launched; the test proves nothing"
    assert topk_triton._LAUNCHES == 1, \
        "the kernel launched but the manifest counter did not move"


def test_fold_kernel_launch_site_increments_the_counter(monkeypatch):
    """Same as above for `merge_triton.fold`, the other surviving mutant."""
    import torch

    from nova_bf import merge_triton

    stub = _StubKernel()
    monkeypatch.setattr(merge_triton, "_fold", stub)
    monkeypatch.setattr(merge_triton, "_LAUNCHES", 0)
    _no_cuda_device(monkeypatch)

    n_q, k, w = 3, 4, 2
    state_key = torch.zeros((n_q, k), dtype=torch.int64)
    state_enc = torch.zeros((n_q, k), dtype=torch.int64)
    part_key = torch.zeros((n_q, w), dtype=torch.int64)
    part_enc = torch.zeros(w, dtype=torch.int64)
    merge_triton.fold(state_key, state_enc, part_key, part_enc, k)

    assert stub.calls == 1, "the kernel was not launched; the test proves nothing"
    assert merge_triton._LAUNCHES == 1, \
        "the kernel launched but the manifest counter did not move"


def test_kernel_launch_counters_reset_between_runs(monkeypatch):
    """Process-global counters. Two `run_compute` calls in one process (every
    test, and the single-node path) would otherwise attribute the first run's
    launches to the second."""
    from nova_bf import merge_triton, topk_triton
    from nova_bf.compute import _PRUNE_APPLIED, _reset_prune_instrumentation

    monkeypatch.setattr(topk_triton, "_LAUNCHES", 5)
    monkeypatch.setattr(merge_triton, "_LAUNCHES", 5)
    _PRUNE_APPLIED["count"] = 5

    topk_triton.reset_usage()
    merge_triton.reset_usage()
    _reset_prune_instrumentation()

    assert topk_triton._LAUNCHES == 0
    assert merge_triton._LAUNCHES == 0
    assert _PRUNE_APPLIED["count"] == 0


def test_two_runs_in_one_process_do_not_ACCUMULATE_launches(tmp_path):
    """The reset must be WIRED INTO `run_compute`, not merely callable.

    The test above calls `reset_usage()` directly, so deleting the call from
    `run_compute` satisfied it — a surviving mutant. This runs the same config
    twice in one process and asserts the second manifest reports the same count
    as the first rather than the sum, which is the only thing that pins the
    call site.
    """
    pytest.importorskip("torch")
    import json

    from nova_bf.compute import run_compute
    from test_prune_search_paths import _sparse_cfg, _sparse_corpus

    cdir, qpath = _sparse_corpus(tmp_path, n_files=2, per_file=50, seed=9)

    def _prune(out):
        run_compute(_sparse_cfg(cdir, qpath, out, k=4))
        doc = json.loads(next(out.rglob("*manifest*.json")).read_text())
        return doc["params"]["kernels"]["prune"]

    first = _prune(tmp_path / "m1")
    second = _prune(tmp_path / "m2")

    assert first["launches"] > 0, "nothing pruned, so this cannot detect accumulation"
    assert second["launches"] == first["launches"], (
        f"the second run reported {second['launches']} where the first reported "
        f"{first['launches']}: the counters were not reset, so a rank's "
        "manifest includes the previous run's launches")
    # The liveness counters live in a SEPARATE accumulator (`_LIVE_STATS`) that
    # is cleared by the same reset, so they need the same guard: deleting that
    # one line left `launches` correct while `query_slice_rows` doubled.
    for field in ("query_slice_rows", "live_query_slice_rows"):
        assert first[field] > 0, (field, first)
        assert second[field] == first[field], (
            f"{field}: second run reported {second[field]} where the first "
            f"reported {first[field]} — `_LIVE_STATS` survived into it")
    assert second["by_search"] == first["by_search"], (first, second)


# --- peak host RSS, and which sparse paths actually ran -------------------


def test_host_peak_reports_bytes_not_kib():
    """Linux `ru_maxrss` is KiB, macOS is bytes. The field sits next to
    `peak_gpu_allocated_bytes`, so a 1024x misread is easy and silent."""
    import resource

    got = run_manifest.host_peak()["peak_host_rss_bytes"]
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    expect = raw if os.sys.platform == "darwin" else raw * 1024
    assert got == expect
    assert got > 1_000_000, "a live process cannot peak under 1 MB"


def test_sparse_branches_are_counted_and_reset_per_run(tmp_path):
    """The swapped and cuSPARSE paths have DIFFERENT run-to-run determinism
    (~1/10,000 vs ~1423/10,000), so which one ran decides whether two
    artifacts may legitimately differ. Counters are process-global, so they
    must also reset — otherwise run two reports run one's branches too."""
    pytest.importorskip("torch")
    import json

    from nova_bf import compute as C
    from nova_bf.compute import run_compute
    from test_prune_search_paths import _sparse_cfg, _sparse_corpus

    cdir, qpath = _sparse_corpus(tmp_path, n_files=3, per_file=60, seed=4)

    def cfg(out):
        c = _sparse_cfg(cdir, qpath, out, k=5)
        # These are the cuSPARSE-path buckets; on CUDA "auto" would take the
        # posting-list kernel instead (it books `scored_posting`).
        c.params.sparse_kernel = "cusparse"
        return c

    run_compute(cfg(tmp_path / "r1"))
    first = dict(C._SPARSE_BRANCHES)
    assert sum(first.values()) > 0, "no sparse branch was recorded"
    # positive-weight fixture -> the cheap gate, never the structural one
    assert first["gate_zero"] > 0 and first["gate_structural"] == 0

    run_compute(cfg(tmp_path / "r2"))
    second = dict(C._SPARSE_BRANCHES)
    assert second == first, f"counters accumulated across runs: {first} -> {second}"


def test_params_record_the_resolved_cpu_thread_count(ds, tmp_path):
    """`params` is what RAN. `cpu_thread_count: 0` means "use every usable
    CPU", so the configured value answers nothing when you are reading a
    manifest later asking why one rank was slow — the resolved number has to
    be here. "Usable" honours CPU affinity and cgroup quota, so compare with
    that, not `os.cpu_count()` (they differ in a pinned container, or under
    pytest-xdist, whose workers the conftest pins to a slice of the CPUs).
    """
    from nova_bf.compute import _usable_cpu_count

    out = tmp_path / "cpu"
    out.mkdir()
    run_compute(_cfg(ds, out))

    doc = _read(out / "_bf_manifest_queries_compute.json")
    got = doc["params"]["cpu_thread_count"]
    assert got == _usable_cpu_count(), (
        f"expected the RESOLVED thread count, got {got!r}")
    assert got > 0


def test_torch_threads_knob_sizes_torch_pool_and_is_recorded(ds, tmp_path, monkeypatch):
    """NOVA_BF_TORCH_THREADS sizes Torch's CPU pool apart from the decode
    pool; unset, Torch follows the resolved cpu_thread_count. Either way the
    manifest records what ran."""
    torch = pytest.importorskip("torch")
    from nova_bf.compute import _usable_cpu_count

    before = torch.get_num_threads()
    try:
        out = tmp_path / "unset"
        out.mkdir()
        monkeypatch.delenv("NOVA_BF_TORCH_THREADS", raising=False)
        run_compute(_cfg(ds, out))
        doc = _read(out / "_bf_manifest_queries_compute.json")
        assert doc["params"]["torch_thread_count"] == _usable_cpu_count()

        out = tmp_path / "set"
        out.mkdir()
        monkeypatch.setenv("NOVA_BF_TORCH_THREADS", "2")
        run_compute(_cfg(ds, out))
        doc = _read(out / "_bf_manifest_queries_compute.json")
        assert doc["params"]["torch_thread_count"] == 2
        assert doc["params"]["cpu_thread_count"] == _usable_cpu_count()
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(before)


def test_sparse_branches_reach_the_manifest(tmp_path):
    pytest.importorskip("torch")
    import json

    from nova_bf.compute import run_compute
    from test_prune_search_paths import _sparse_cfg, _sparse_corpus

    out = tmp_path / "m"
    cdir, qpath = _sparse_corpus(tmp_path, n_files=2, per_file=50, seed=9)
    run_compute(_sparse_cfg(cdir, qpath, out, k=4))

    manifests = list(out.rglob("*manifest*.json"))
    assert manifests, "no manifest was written"
    doc = json.loads(manifests[0].read_text())
    assert "sparse_branches" in doc["params"], doc["params"].keys()
    assert doc["compute"].get("peak_host_rss_bytes", 0) > 0


def test_sparse_chunk_config_and_branch_reach_the_manifest(tmp_path, monkeypatch):
    """`params.sparse_chunk` reaches the manifest for free — `params` is a full
    `cfg.params.model_dump()` (see manifest.base_manifest) — but that's easy
    to break silently (a field renamed, or manifest assembly switching to an
    explicit allow-list) without any test noticing, since nothing else reads
    it back. Pins both halves together: the CONFIGURED value, and the
    `scored_chunked` branch bucket (see `_sparse_scores`) actually firing when
    it's forced to."""
    pytest.importorskip("torch")
    import json

    from nova_bf import compute as C
    from nova_bf.compute import run_compute
    from test_prune_search_paths import _sparse_cfg, _sparse_corpus

    out = tmp_path / "m"
    cdir, qpath = _sparse_corpus(tmp_path, n_files=2, per_file=50, seed=9)
    cfg = _sparse_cfg(cdir, qpath, out, k=4, batch=17)
    cfg.params.sparse_chunk = True
    cfg.params.sparse_kernel = "cusparse"   # the chunked bucket is a cuSPARSE-path bucket
    # Fixture-scale budget: force the "does not fit whole" branch so
    # scored_chunked actually increments rather than staying at zero.
    monkeypatch.setattr(C, "_SPARSE_SWAP_MAX_DENSE_BYTES", 64)
    run_compute(cfg)

    manifests = list(out.rglob("*manifest*.json"))
    assert manifests, "no manifest was written"
    doc = json.loads(manifests[0].read_text())
    assert doc["params"]["sparse_chunk"] is True
    assert doc["params"]["sparse_branches"]["scored_chunked"] > 0
    assert doc["params"]["sparse_branches"]["scored_swapped"] == 0


def test_kernel_usage_counters_actually_MOVE_in_a_real_run(tmp_path):
    """The counters must be wired into the hot path, not merely readable.

    Every other test here patches `_LAUNCHES` / passes a count, so an increment
    that was never reached would satisfy all of them. This one runs a real
    `run_compute` and reads the number out of the manifest it wrote. The Triton
    kernels do not launch on CPU, so `prune` is the one whose count is asserted
    nonzero here; the GPU counters are covered by the parity suite on CUDA.
    """
    pytest.importorskip("torch")
    import json

    from nova_bf.compute import run_compute
    from test_prune_search_paths import _sparse_cfg, _sparse_corpus

    out = tmp_path / "m"
    cdir, qpath = _sparse_corpus(tmp_path, n_files=2, per_file=50, seed=9)
    run_compute(_sparse_cfg(cdir, qpath, out, k=4))

    doc = json.loads(next(out.rglob("*manifest*.json")).read_text())
    kernels = doc["params"]["kernels"]
    assert set(kernels) == {"prune", "fold_kernel", "topk_kernel",
                            "fused_rowmax_kernel", "sparse_posting_kernel",
                            "twopass", "per_query_mask", "text_bits_kernel"}, kernels
    base = {"permitted", "launches", "unavailable"}
    for name, entry in kernels.items():
        assert base <= set(entry), (name, entry)
    # `prune` carries the liveness measurement as well — see
    # `manifest.kernel_usage`. `launches` says a threshold was APPLIED; these
    # say what it was worth, which is the number the "make dead rows free"
    # work is justified by.
    assert set(kernels["prune"]) == base | {
        "live_query_slice_rows", "query_slice_rows", "live_fraction",
        "by_search"}, kernels["prune"]
    assert set(kernels["fold_kernel"]) == base, kernels["fold_kernel"]
    # the text bits kernels also count the (query, slice) pairs they built,
    # found dead, and zero-filled without a launch
    assert set(kernels["text_bits_kernel"]) == base | {
        "slices", "declines", "query_slices", "dead_query_slices",
        "zero_filled_query_slices"}, kernels["text_bits_kernel"]
    # topk also counts launches compiled with the threshold-select fast path,
    # and launches that read a per-query filter as packed bits
    assert set(kernels["topk_kernel"]) == base | {
        "select_launches", "bitmask_launches", "bitmask_unavailable"}, kernels["topk_kernel"]
    # `twopass` carries what it skipped as well as whether it ran: the live
    # fraction it measured, and the padded fraction the GEMM actually scored
    # (the gap between them is what keeping cuBLAS on one kernel costs).
    assert base <= set(kernels["twopass"]), kernels["twopass"]
    assert {"slices_twopass", "slices_plain", "rows_full", "rows_live",
            "rows_padded", "live_fraction", "padded_fraction",
            "verifications"} <= set(kernels["twopass"]), kernels["twopass"]
    # `unavailable` here means the two-pass DISABLED itself, and nothing else.
    # A missing Triton is not that: pass one falls back to the portable
    # chunked row max and the two-pass keeps working, so inheriting the import
    # error would report a working feature as unavailable. Triton's own status
    # is `fused_rowmax_kernel`'s to report.
    assert kernels["twopass"]["unavailable"] is None, kernels["twopass"]
    assert kernels["prune"]["permitted"] is True
    assert kernels["prune"]["launches"] > 0, (
        "the prune counter never incremented, so the manifest is reporting the "
        f"switch again rather than what ran: {kernels['prune']}")
    # The liveness counters have to be wired into the hot path too, for the
    # same reason `launches` does: a number that is merely readable proves
    # nothing about the run that produced it.
    assert kernels["prune"]["query_slice_rows"] > 0, kernels["prune"]
    assert 0.0 <= kernels["prune"]["live_fraction"] <= 1.0, kernels["prune"]
    assert kernels["prune"]["by_search"], "no per-search liveness breakdown"
    pr = kernels["prune"]
    assert sum(v["query_slice_rows"] for v in pr["by_search"].values()) \
        == pr["query_slice_rows"]
    # `query_slice_rows > 0` alone left four ways to fake this, all of which
    # passed: hard-coding live to 0 (which reads as "pruning removed ALL the
    # work" — a spectacular claim), halving live_fraction, setting live equal
    # to rows, and truncating by_search. Bound and cross-check it instead.
    assert pr["live_query_slice_rows"] > 0, (
        "no row was ever live, which would mean the prune threshold rejected "
        f"every query against every slice: {pr}")
    assert pr["live_query_slice_rows"] <= pr["query_slice_rows"], pr
    assert sum(v["live_query_slice_rows"] for v in pr["by_search"].values()) \
        == pr["live_query_slice_rows"], pr
    assert pr["live_fraction"] == round(
        pr["live_query_slice_rows"] / pr["query_slice_rows"], 6), pr
    for name, v in pr["by_search"].items():
        assert 0 < v["live_query_slice_rows"] <= v["query_slice_rows"], (name, v)
        assert v["live_fraction"] == round(
            v["live_query_slice_rows"] / v["query_slice_rows"], 6), (name, v)
        assert v["slices"] > 0, (name, v)
    # `launches` and `slices` both increment once per member per slice, so they
    # are the same count by construction. Cheap, and it is what catches
    # `_LIVE_STATS` surviving into a second run in one process.
    assert pr["launches"] == sum(v["slices"] for v in pr["by_search"].values()), pr


# --- 15: never invent a run fingerprint ------------------------------------


def _fake_twopass_stats(monkeypatch, **overrides):
    """`twopass.stats()` from a freshly reset run, with the given counters set,
    so `kernel_usage` can be checked against numbers chosen by hand."""
    from nova_bf import twopass

    twopass.reset()
    fake = twopass.stats()
    fake.update(overrides)
    monkeypatch.setattr(twopass, "stats", lambda: dict(fake))


def test_twopass_fractions_are_computed_from_the_right_counters(monkeypatch):
    # Distinct numerators, so a swapped or mis-divided field cannot pass.
    _fake_twopass_stats(
        monkeypatch, rows_full=1000, rows_live=125, rows_padded=400,
        tile_pairs_full=80, tile_pairs_live=20,
        slices_fused=3, slices_unfused=2, slices_twopass=4,
        slices_discarded=1, gemms=3)
    tp = run_manifest.kernel_usage(0)["twopass"]
    assert tp["live_fraction"] == 0.125
    assert tp["padded_fraction"] == 0.4
    assert tp["tile_live_fraction"] == 0.25
    assert tp["launches"] == 3 and "gemms" not in tp
    assert tp["counters_consistent"] is True


def test_twopass_fractions_are_none_without_two_pass_work(monkeypatch):
    _fake_twopass_stats(monkeypatch)
    tp = run_manifest.kernel_usage(0)["twopass"]
    assert tp["live_fraction"] is None and tp["padded_fraction"] is None
    assert tp["tile_live_fraction"] is None
    assert tp["counters_consistent"] is True


@pytest.mark.parametrize("side", ["ran", "booked"])
def test_unbalanced_twopass_counters_are_flagged(monkeypatch, caplog, side):
    """`counters_consistent` must be able to read False: one extra pass-one run
    that was never booked, or one booking with no pass-one run behind it, is
    flagged in the manifest and warned about -- not raised (a manifest must
    never fail a run)."""
    import logging

    counts = dict(slices_fused=3, slices_unfused=2, slices_twopass=4,
                  slices_discarded=1)
    if side == "ran":
        counts["slices_unfused"] += 1
    else:
        counts["slices_twopass"] += 1
    _fake_twopass_stats(monkeypatch, **counts)
    with caplog.at_level(logging.WARNING, logger="nova_bf"):
        tp = run_manifest.kernel_usage(0)["twopass"]
    assert tp["counters_consistent"] is False, tp
    msgs = [r.getMessage() for r in caplog.records
            if "two-pass counters are inconsistent" in r.getMessage()]
    assert len(msgs) == 1, [r.getMessage() for r in caplog.records]
    ran = counts["slices_fused"] + counts["slices_unfused"]
    booked = counts["slices_twopass"] + counts["slices_discarded"]
    assert f"{ran} pass-one runs" in msgs[0] and f"{booked} booked" in msgs[0]
