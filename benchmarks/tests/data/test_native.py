"""--read-mode native: nova-bf's rust_fetch dense reader (CPU only, local
parquet). Blocks must be byte-identical to the arrow decode's for every reader
kind and both production layouts (Pes2o-VE: fixed_size_list<float>[2560],
uncompressed, multi-row-group; FineWeb: list<halffloat> 768, snappy, 11 row
groups), a refused file must fail loudly, and run.main must record the mode
end to end for both engines."""

import csv
import dataclasses
import os

import numpy as np
import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import pytest

pytest.importorskip("rust_fetch")

import make_dummy  # noqa: E402
from bench.systems import harness_cli as run  # noqa: E402
from bench.systems import guards
from bench.record import results_io, schema
from bench.data import sources  # noqa: E402
from bench.data.sources import NativeRefused, ParquetSource, Stages  # noqa: E402

try:  # the cuVS end-to-end test reuses test_cuvs_backend's fake cuvs (needs torch)
    import torch  # noqa: F401
    from test_cuvs_backend import _cuvs_factory, fake_cuvs  # noqa: F401
except ImportError:
    _cuvs_factory = None

FS = pafs.LocalFileSystem()


@pytest.fixture(autouse=True)
def drop_native_clients():
    """Each test's rust_fetch Clients go with it (see native_drop_clients)."""
    yield
    sources.native_drop_clients()

# (column, list_type, value dtype, compression, rows per file, d, row-group size):
# small stand-ins of the two production layouts, plus make_dummy's default
SHAPES = {
    "pes2o": ("embedding", "fixed", np.float32, "none", [300, 70], 2560, 128),
    "fineweb": ("dense_embedding", "list", np.float16, "snappy", [1100, 450], 768, 100),
    "onerg": ("embedding", "list", np.float32, "snappy", [400, 3], 32, None),
}


def _corpus(root, shape, seed=0):
    column, lt, vt, comp, rows, d, rg = SHAPES[shape]
    root.mkdir()
    for i, n in enumerate(rows):
        x = np.random.default_rng([seed, i]).standard_normal((n, d)).astype(vt)
        make_dummy.write_vectors(str(root / f"part-{i:05d}.parquet"), x, column,
                                 row_group_size=rg, compression=comp, value_dtype=vt,
                                 list_type=lt)
    return str(root), column


@pytest.fixture(scope="module", params=sorted(SHAPES))
def shaped(request, tmp_path_factory):
    path, column = _corpus(tmp_path_factory.mktemp("native") / request.param, request.param)
    return request.param, path, column


def _blocks(src):
    out = []
    for b in src:
        out.append((b.offset, b.vectors.dtype, b.vectors.shape, b.vectors.tobytes(), b.info))
        del b
    return out


def _arrow_blocks(path, column, dtype=None):
    return [(o, dt, sh, by) for o, dt, sh, by, _ in
            _blocks(ParquetSource(path, column, prefetch=0, read_mode="arrow", dtype=dtype))]


def test_read_file_byte_identical(shaped):
    name, path, column = shaped
    _, files = sources.list_parquet(path)
    for ref in files:
        a = sources.read_file(FS, ref.path, column, mode="arrow")
        rec, st = {}, Stages()
        n = sources.read_file(FS, ref.path, column, size=ref.size, mode="native",
                              rec=rec, stats=st)
        assert (n.dtype, n.shape) == (a.dtype, a.shape) and n.flags.c_contiguous
        assert n.tobytes() == a.tobytes()
        assert rec["read_path"] == "native" and rec["native_read"] == rec["read_table"] > 0
        assert st.get("native_fallbacks") == 0 and st.get("files") == 1
        md = pq.read_metadata(ref.path)
        assert st.get("row_groups") == md.num_row_groups
    if name == "fineweb":
        assert pq.read_metadata(files[0].path).num_row_groups == 11
        assert n.dtype == np.float16


@pytest.mark.parametrize("prefetch", [2, 0])
def test_source_blocks_identical_to_arrow(shaped, prefetch):
    name, path, column = shaped
    want = _arrow_blocks(path, column)
    with ParquetSource(path, column, prefetch=prefetch, workers=2,
                       read_mode="native").start() as src:
        got = []
        for b in src:
            if src.reader == "process":
                # decoded straight into the ring slot: nothing to publish
                assert b.vectors.base in src.ring.mms
            got.append((b.offset, b.vectors.dtype, b.vectors.shape, b.vectors.tobytes(),
                        b.info))
            del b
        st = src.stats.as_dict()
    assert [g[:4] for g in got] == want
    assert all(g[4]["read_path"] == "native" for g in got)
    assert st["native_fallbacks"] == 0 and st["native_read"] > 0
    assert st["bytes"] == sum(pq.read_metadata(p).row_group(i).column(0).total_compressed_size
                              for p in [r.path for r in src.files]
                              for i in range(pq.read_metadata(p).num_row_groups))


@pytest.mark.parametrize("prefetch", [2, 0])
def test_host_widen_identical(tmp_path, prefetch):
    """A host cast (f16 -> f32 widen) follows the native decode exactly as it
    follows arrow's."""
    path, column = _corpus(tmp_path / "fw", "fineweb")
    want = _arrow_blocks(path, column, dtype=np.float32)
    with ParquetSource(path, column, prefetch=prefetch, workers=2, read_mode="native",
                       dtype=np.float32).start() as src:
        got = [g[:4] for g in _blocks(src)]
    assert got == want


# ------------------------------------------------------------ refusals

def _refused_corpus(root):
    """part-0: plain list<float>; part-1: brotli (rust_fetch refuses the codec)."""
    root.mkdir()
    rng = np.random.default_rng(3)
    xs = [rng.standard_normal((n, 16)).astype(np.float32) for n in (200, 90)]
    make_dummy.write_vectors(str(root / "part-0.parquet"), xs[0])
    make_dummy.write_vectors(str(root / "part-1.parquet"), xs[1], compression="brotli")
    return str(root), np.concatenate(xs)


def test_refused_file_fails_loudly(tmp_path):
    path, _ = _refused_corpus(tmp_path / "c")
    bad = str(tmp_path / "c" / "part-1.parquet")
    with pytest.raises(NativeRefused, match="nova-bf would read it with pyarrow") as e:
        sources.read_file(FS, bad, "embedding", mode="native")
    assert "BROTLI" in str(e.value)
    for prefetch in (2, 0):
        with ParquetSource(path, prefetch=prefetch, workers=2,
                           read_mode="native").start() as src:
            with pytest.raises(NativeRefused):
                _blocks(src)


def test_float64_refused(tmp_path):
    p = str(tmp_path / "f64.parquet")
    x = np.random.default_rng(1).standard_normal((40, 8))
    pq.write_table(pa.table({"embedding": pa.array(list(x), pa.list_(pa.float64()))}), p)
    with pytest.raises(NativeRefused, match="DOUBLE"):
        sources.read_file(FS, p, "embedding", mode="native")


def test_schema_guard():
    plan = type("P", (), {"dtype": "float32", "n_rows": 10, "dim": 4})()
    foot = sources.Footer(10, 1, 160, 4, "float", 32, 10, "list", "SNAPPY")
    assert sources.native_schema_mismatch(foot, plan) is None
    for bad in (sources.Footer(10, 1, 160, 4, "halffloat", 16, 10, "list"),
                sources.Footer(11, 1, 160, 4, "float", 32, 11, "list"),
                sources.Footer(10, 1, 160, 5, "float", 32, 10, "fixed_size_list"),
                sources.Footer(10, 1, 160, 4, "float", 32, 10, None)):
        assert sources.native_schema_mismatch(bad, plan)


def test_custom_endpoint_and_other_fs_refused(monkeypatch):
    s3 = type("S3", (), {"type_name": "s3", "region": "us-east-1"})()
    assert sources.native_url(s3, "b/k.parquet") == ("s3://b/k.parquet", "us-east-1")
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://minio:9000")
    with pytest.raises(ValueError, match="AWS_ENDPOINT_URL"):
        sources.native_url(s3, "b/k.parquet")
    with pytest.raises(ValueError, match="gcs"):
        sources.native_url(type("G", (), {"type_name": "gcs"})(), "b/k")


def test_client_per_process_and_settings():
    a = sources.native_client(None, 64, 8 << 20)
    assert sources.native_client(None, 64, 8 << 20) is a
    assert (a.concurrency, a.part_size) == (64, 8 << 20)
    assert sources.native_client(None, 32, 8 << 20) is not a


def test_client_cache_key_has_the_slow_factor(monkeypatch):
    """a Client built under one NOVA_BF_RUST_FETCH_SLOW_FACTOR is never reused under
    another, on either side"""
    from nova_bf import io as nbio
    monkeypatch.delenv("NOVA_BF_RUST_FETCH_SLOW_FACTOR", raising=False)
    a, na = sources.native_client(None, 64, 8 << 20), nbio._native_client(None)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_SLOW_FACTOR", "0")
    b, nb = sources.native_client(None, 64, 8 << 20), nbio._native_client(None)
    assert b is not a and nb is not na
    assert sources.native_client(None, 64, 8 << 20) is b and nbio._native_client(None) is nb


def test_client_threads_follow_the_process(monkeypatch):
    """The parent (inline reads, io_tune's floor) keeps rust_fetch's default runtime
    threads; a reader process's Clients get READER_CLIENT_THREADS, a Client of their own."""
    import rust_fetch
    made = []
    real = rust_fetch.Client

    def spy(**kw):
        made.append(kw)
        return real(**kw)

    monkeypatch.setattr(rust_fetch, "Client", spy)
    a = sources.native_client(None, 16, 8 << 20)
    assert "threads" not in made[-1]
    monkeypatch.setattr(sources, "_CLIENT_THREADS", sources.READER_CLIENT_THREADS)
    b = sources.native_client(None, 16, 8 << 20)
    assert made[-1]["threads"] == sources.READER_CLIENT_THREADS == 2 and b is not a
    assert "decode_threads" not in made[-1]
    # a reader process's decode settings reach its Client (a Client of their own)
    monkeypatch.setattr(sources, "_CLIENT_DECODE",
                        sources.reader_decode_settings(3, 4, file_bytes=1))
    c = sources.native_client(None, 16, 8 << 20)
    assert (made[-1]["decode_threads"], made[-1]["decode_backlog_bytes"]) == (3, 256 << 20)
    assert (c.decode_threads, c.decode_backlog_bytes) == (3, 256 << 20) and c is not b


def test_concurrency_mapping(shaped):
    """One Client per reader process at its share of the budget (total
    scope), or the whole budget per process (per-file); the inline reader
    has the whole budget."""
    _, path, column = shaped
    kw = dict(prefetch=2, workers=2, read_mode="native", range_concurrency=128)
    assert ParquetSource(path, column, **kw).range_concurrency == 64
    assert ParquetSource(path, column, range_scope="per-file", **kw).range_concurrency == 128
    assert ParquetSource(path, column, **dict(kw, prefetch=0)).range_concurrency == 128


# ------------------------------------------------------------ run.main

def test_parse_args_defaults():
    base = ["--regime", "stream", "--corpus", "x", "--csv", "y.csv", "--backend", "cpu"]
    a = run.parse_args(base + ["--read-mode", "native"])
    assert (a.read_mode, a.range_concurrency, a.range_mib) == ("native", 128, 16)
    a = run.parse_args(base)  # native is the default (and the only mode)
    assert (a.read_mode, a.range_concurrency, a.range_mib) == ("native", 128, 16)
    a = run.parse_args(base + ["--read-mode", "native", "--range-concurrency", "32",
                               "--range-mib", "8"])
    assert (a.range_concurrency, a.range_mib) == (32, 8)
    for gone in (["--native-fallback"], ["--read-mode", "arrow"], ["--read-mode", "auto"],
                 ["--read-mode", "ranged"], ["--read-mode", "sequential"]):
        with pytest.raises(SystemExit):
            run.parse_args(base + gone)
    # sparse: nova-bf's fetch path (rust_fetch download + pyarrow decode), same
    # rust_fetch defaults (tests/test_sparse_native.py covers the reads)
    a = run.parse_args(base + ["--read-mode", "native", "--modality", "sparse",
                               "--query-file", "q"])
    assert (a.read_mode, a.range_concurrency, a.range_mib) == ("native", 128, 16)


def _rows(out):
    rows = list(csv.DictReader(open(out)))
    return rows, list(csv.DictReader(open(results_io.trace_path(str(out)))))


@pytest.mark.parametrize("prefetch", ["2", "0"])
def test_main_faiss_native_verified(tmp_path, prefetch, capsys):
    path, column = _corpus(tmp_path / "fw", "fineweb")
    out = tmp_path / "r.csv"
    run.main(["--regime", "stream", "--corpus", path, "--column", column,
              "--read-mode", "native", "--nq", "8", "--k", "5", "--warmup", "0", "--backend", "cpu",
              "--repeats", "2", "--prefetch", prefetch, "--workers", "2", "--verify",
              "--csv", str(out)])
    assert capsys.readouterr().out.count("verify OK") == 1
    rows, trace = _rows(out)
    assert len(rows) == 2 and list(rows[0]) == schema.CSV_FIELDS
    for r in rows:
        assert (r["read_mode"], r["read_mode_effective"]) == ("native", "native")
        assert (r["range_mib"], r["native_fallback"], r["native_fallbacks"]) == \
            ("16", "refuse", "0")
        assert r["verified"] == "ok"
    assert rows[0]["range_concurrency"] == ("64" if prefetch == "2" else "128")
    assert all(float(r["native_read_s"]) > 0 for r in rows)
    assert float(rows[0]["native_read_s"]) == pytest.approx(float(rows[0]["read_table_s"]))
    assert {t["read_path"] for t in trace} == {"native"}


def test_main_refuses_a_file(tmp_path):
    path, _ = _refused_corpus(tmp_path / "c")
    out = tmp_path / "r.csv"
    args = ["--regime", "stream", "--corpus", path, "--read-mode", "native", "--nq", "4", "--backend", "cpu",
            "--k", "3", "--warmup", "0", "--repeats", "1", "--csv", str(out)]
    with pytest.raises(NativeRefused):
        run.main(args)


def test_main_cuvs_native(tmp_path, monkeypatch, capsys, request):
    """--backend cuvs (fake cuvs on torch's CPU device, as test_cuvs_backend)
    over the same native reads, process readers and the inline reader."""
    if _cuvs_factory is None:
        pytest.skip("torch not installed")
    request.getfixturevalue("fake_cuvs")
    _cuvs_factory(monkeypatch)
    path, column = _corpus(tmp_path / "fw", "fineweb")
    out = tmp_path / "r.csv"
    for prefetch in ("2", "0"):
        run.main(["--regime", "stream", "--prefetch", prefetch, "--corpus", path,
                  "--column", column, "--backend", "cuvs", "--read-mode", "native",
                  "--nq", "8", "--k", "5", "--warmup", "0", "--repeats", "1", "--verify",
                  "--csv", str(out)])
    assert capsys.readouterr().out.count("verify OK") == 2
    rows, trace = _rows(out)
    assert [(r["engine"], r["reader"], r["read_mode_effective"]) for r in rows] == \
        [("cuvs", "process", "native"), ("cuvs", "inline", "native")]
    assert {t["read_path"] for t in trace} == {"native"}


def test_memory_guard_models(monkeypatch):
    # 20 row groups of 100 rows x 1000-D fp32, Snappy: 400 kB column chunks
    foot = sources.Footer(2000, 20, 8_000_000, 1000, "float", 32, 100, "fixed_size_list",
                          "SNAPPY")
    files = [sources.FileRef("a", 8_100_000)]
    footers = {"a": foot}
    # a decoding chunk's scratch: its decoded rows (100 x 1000 x 4 B), under the 64 MiB cap
    c, scratch = 400_000, 400_000
    # 8 downloading, the 3 whole chunks a 3.5-chunk backlog holds waiting, 2 decoding
    tight = {"decode_threads": 2, "decode_backlog_bytes": 3 * c + c // 2}
    staging = (8 + 3 + 2) * c + 2 * scratch
    assert guards.native_read_transient(files, footers, tight) == staging
    assert guards.native_read_bytes(files, footers, 1000, 4, slot=True, decode=tight) == staging
    assert guards.native_read_bytes(files, footers, 1000, 4, decode=tight) == \
        staging + 2000 * 1000 * 4
    # a backlog smaller than a chunk still lets one chunk wait
    small = {"decode_threads": 2, "decode_backlog_bytes": 1}
    assert guards.native_read_transient(files, footers, small) == (8 + 1 + 2) * c + 2 * scratch
    # rust_fetch's defaults (an inline read): a decode thread per CPU and a 1 GiB
    # backlog, so every chunk of the file can be held at once
    monkeypatch.setattr(sources, "usable_cpu_count", lambda: 4)
    assert guards.native_read_transient(files, footers) == 20 * c + 4 * scratch
    # never more decoding chunks than the file has
    one = {"a": sources.Footer(100, 1, 400_000, 1000, "float", 32, 100, "fixed_size_list",
                               "SNAPPY")}
    assert guards.native_read_transient(files, one, tight) == c + scratch
    # an uncompressed column decodes in place: staging only
    raw = {"a": sources.Footer(2000, 20, 8_000_000, 1000, "float", 32, 100, "fixed_size_list",
                               "UNCOMPRESSED")}
    assert guards.native_read_transient(files, raw, tight) == (8 + 3 + 2) * c
    # a smaller last row group fits beside the whole chunks when there is room
    last = {"a": sources.Footer(1950, 20, 7_800_000, 1000, "float", 32, 100, "fixed_size_list",
                                "SNAPPY")}
    assert guards.native_read_transient(files, last, tight) == \
        (8 + 2) * c + 3 * c + 200_000 + 2 * scratch
    # big rows: the scratch is capped at 64 MiB per decode thread
    big = {"a": sources.Footer(2_000_000, 20, 8_000_000_000, 100_000, "float", 32, 100_000,
                               "fixed_size_list", "SNAPPY")}
    assert guards.native_read_transient(files, big, small) == \
        (8 + 1 + 2) * 400_000_000 + 2 * (64 << 20)
    # chunks are charged at the footer's largest, not the column's average
    lumpy = {"a": sources.Footer(2000, 20, 8_000_000, 1000, "float", 32, 100,
                                 "fixed_size_list", "SNAPPY", max_chunk_bytes=500_000)}
    assert guards.native_read_transient(files, lumpy, small) == \
        (8 + 1 + 2) * 500_000 + 2 * scratch


def test_footer_carries_the_largest_chunk(tmp_path):
    """read_footer's max_chunk_bytes: the largest row group's compressed bytes of the column
    (Snappy chunks of different sizes, so the average would be smaller)"""
    rng = np.random.default_rng(1)
    v = rng.standard_normal((300, 16)).astype(np.float32)
    v[:100] = 0  # compresses far better than the rest
    p = tmp_path / "f.parquet"
    pq.write_table(pa.table({"emb": pa.array(list(v), pa.list_(pa.float32())),
                             "id": pa.array(np.arange(300))}), p, compression="snappy",
                   row_group_size=100, use_dictionary=False)
    md = pq.read_metadata(p)
    sizes = [md.row_group(i).column(0).total_compressed_size for i in range(md.num_row_groups)]
    f = sources.read_footer(pafs.LocalFileSystem(), str(p), "emb")
    assert f.max_chunk_bytes == max(sizes) > f.column_bytes / f.num_row_groups


def _fineweb_like_args(**kw):
    """--verify stream run args on a 32-CPU host: reader processes take their share of the
    decode threads (``reader_pool``: split, or every process all of them)."""
    a = run.parse_args(["--regime", "stream", "--corpus", "x", "--backend", "gpu",
                        "--prefetch", "16", "--workers", "16", "--verify", "--k", "100",
                        "--nq", "10000", "--csv", "x.csv"])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


# synthetic, realistically sized: 1.2M rows of 1024-D fp16 in 12 Snappy row groups of 200 MB
_BIG = sources.Footer(1_200_000, 12, 12 * 200_000_000, 1024, "halffloat", 16, 100_000, "list",
                      "SNAPPY")


def test_verify_guard_accepts_and_refuses_native_reads(monkeypatch):
    """16 reader processes that may each decode on 32 threads (NOVA_BF_RUST_FETCH_DECODE_THREADS
    = 512, a total split over them): on 100 GiB a dozen such files fit (each process holds at
    most its file's chunks plus a page of scratch per decode thread), thirty do not"""
    monkeypatch.setattr(guards, "usable_cpu_count", lambda: 32)
    monkeypatch.setattr(sources, "usable_cpu_count", lambda: 32)
    monkeypatch.setattr(sources, "novabf_cpus", lambda: 32)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DECODE_THREADS", "512")
    monkeypatch.setattr(guards, "mem_available_bytes", lambda: 100 * 2**30)
    args = _fineweb_like_args()

    def check(n):
        files = [sources.FileRef(f"f{i}", 5 << 30) for i in range(n)]
        guards.verify_memory_guard(args, files, {r.path: _BIG for r in files}, 1024, 10000, None)
    check(12)
    with pytest.raises(SystemExit, match="host RAM"):
        check(30)


def test_filtered_verify_guard_sizes_reader_shares_by_downloads(monkeypatch):
    """a filtered run splits each file's download from its filter: more reader processes
    than downloads, sharing nova-bf's decode threads and backlog, while every process is
    charged"""
    for k in ("NOVA_BF_RUST_FETCH_DECODE_THREADS", "NOVA_BF_RUST_FETCH_THREADS",
              "NOVA_BF_RUST_FETCH_BACKLOG_MIB", "NOVA_BF_RUST_FETCH_STAGING_MIB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(guards, "usable_cpu_count", lambda: 32)
    monkeypatch.setattr(sources, "usable_cpu_count", lambda: 32)
    monkeypatch.setattr(sources, "novabf_cpus", lambda: 32)
    monkeypatch.setattr(guards, "mem_available_bytes", lambda: 1 << 50)
    seen = []
    real = guards.native_read_bytes

    def spy(*a, **kw):
        seen.append(kw.get("decode"))
        return real(*a, **kw)
    monkeypatch.setattr(guards, "native_read_bytes", spy)
    args = _fineweb_like_args(prefetch=4, workers=4, filter_config="f.yaml")
    downloads, processes, _ = sources.reader_layout(4, 4, 6, split=True)
    assert processes > downloads
    files = [sources.FileRef(f"f{i}", 5 << 30) for i in range(6)]
    guards.verify_memory_guard(args, files, {r.path: _BIG for r in files}, 1024, 10000, None)
    # every process gets nova-bf's whole decode threads (16 on 32 CPUs), a backlog of at
    # least what one reader could fill of nova-bf's (its whole 1 GiB: these files' columns
    # are larger) and its tokio threads; the guard charges the decode settings
    assert sources.novabf_decode_threads() == 16
    assert seen == [{"decode_threads": 16, "decode_backlog_bytes": 1 << 30}]


# ---------------------------------------------------------------------------
# filter columns fetched beside the dense read ($NOVA_BF_RUST_FETCH_OVERLAP)
# ---------------------------------------------------------------------------

FCOLS = ["text", "lang", "n"]


def _filter_corpus(root, files=3, rows=900, d=64):
    """Local files with a vector column and filter / payload columns of several kinds,
    in several row groups."""
    root.mkdir()
    rng = np.random.default_rng(11)
    out = []
    for i in range(files):
        x = rng.standard_normal((rows, d)).astype(np.float16)
        t = make_dummy.vectors_table(x, "embedding", np.float16).append_column(
            "text", pa.array([f"row {i}-{r} " + "lorem " * int(rng.integers(0, 40))
                              for r in range(rows)])).append_column(
            "lang", pa.array(rng.choice(["en", "de", "fr"], rows))).append_column(
            "n", pa.array(rng.integers(0, 1000, rows)))
        p = str(root / f"part-{i:05d}.parquet")
        pq.write_table(t, p, row_group_size=200, compression="snappy")
        out.append(p)
    return out


class _HookedClient:
    """A rust_fetch Client with hooks around ``read_dense_into``; the rest passes through."""

    def __init__(self, client, before=None, after=None):
        self._c, self._before, self._after = client, before, after

    def __getattr__(self, name):
        return getattr(self._c, name)

    def read_dense_into(self, plan, *a, **k):
        if self._before:
            self._before(plan)
        r = self._c.read_dense_into(plan, *a, **k)
        if self._after:
            self._after(plan)
        return r


def _hook_dense(monkeypatch, **hooks):
    real = sources.native_client
    monkeypatch.setattr(sources, "native_client",
                        lambda *a, **k: _HookedClient(real(*a, **k), **hooks))


def _read(path, overlap, monkeypatch, stats=None):
    monkeypatch.setenv(sources.NATIVE_OVERLAP_ENV, "1" if overlap else "0")
    rec, extra = {}, {}
    x = sources.read_file(FS, path, "embedding", stats=stats, mode="native", rec=rec,
                          extra_columns=FCOLS, extra=extra)
    return x, extra["table"], rec


def test_filter_columns_overlap_identical_to_serial_and_arrow(tmp_path, monkeypatch):
    for p in _filter_corpus(tmp_path / "c"):
        x0, t0, r0 = _read(p, False, monkeypatch)
        x1, t1, r1 = _read(p, True, monkeypatch)
        at = {}
        xa = sources.read_file(FS, p, "embedding", mode="arrow", extra_columns=FCOLS, extra=at)
        assert x0.dtype == x1.dtype == xa.dtype
        assert x0.tobytes() == x1.tobytes() == xa.tobytes()
        assert t0.equals(t1) and t1.equals(at["table"])
        # serial: the columns start after the dense read
        assert r0["payload_overlap"] == 0 and r0["payload_start"] >= r0["w_start"]
        assert r1["payload_overlap"] >= 0 and r1["payload_path"] == "native-fetch"
        assert r1["payload_start"] <= r1["payload_end"] == r1["w_end"]


def test_filter_columns_overlap_under_auto_only_when_reading_ahead(tmp_path, monkeypatch):
    """auto: a read given read-ahead's FileDownloads runs the columns beside the dense read
    (it passes the dense read an on_plan), one without reads them after it"""
    p = _filter_corpus(tmp_path / "c", files=1)[0]
    monkeypatch.delenv(sources.NATIVE_OVERLAP_ENV, raising=False)
    real, plans = sources.read_native, []

    def spy(*a, on_plan=None, **k):
        plans.append(on_plan is not None)
        return real(*a, on_plan=on_plan, **k)
    monkeypatch.setattr(sources, "read_native", spy)
    outs = []
    for dl in (None, sources.FileDownloads()):
        extra = {}
        outs.append(sources.read_file(FS, p, "embedding", mode="native", rec={},
                                      extra_columns=FCOLS, extra=extra, downloads=dl))
        if dl is not None:
            dl.finish()
    assert plans == [False, True] and outs[0].tobytes() == outs[1].tobytes()


def test_filter_columns_fetch_beside_the_dense_read(tmp_path, monkeypatch):
    """The dense chunk download waits for the columns' fetch and decode to finish: it can
    only get there if the two overlap. The columns are pinned to the dense plan's ETag."""
    import threading
    p = _filter_corpus(tmp_path / "c", files=1)[0]
    done, pins = threading.Event(), []
    real = sources._native_fetch_columns

    def cols(*a, pin_etag=None, **k):
        r = real(*a, pin_etag=pin_etag, **k)
        pins.append(pin_etag)
        done.set()
        return r
    monkeypatch.setattr(sources, "_native_fetch_columns", cols)
    plans = []

    def before(plan):
        plans.append(plan.etag)
        assert done.wait(30), "the filter columns were not fetched beside the dense read"
    _hook_dense(monkeypatch, before=before)
    stats = Stages()
    x, t, rec = _read(p, True, monkeypatch, stats)
    assert pins == plans and pins[0] is not None
    # all of the columns' read ran under the dense read
    assert rec["payload_overlap"] > 0 and rec["payload_overlap"] == pytest.approx(
        rec["payload_fetch"] + rec["payload_read_table"], abs=0.05)
    assert stats.get("payload_overlap") == rec["payload_overlap"]
    monkeypatch.undo()
    x0, t0, _ = _read(p, False, monkeypatch)
    assert x.tobytes() == x0.tobytes() and t.equals(t0)


def test_overlapped_filter_columns_refuse_a_rewritten_file(tmp_path, monkeypatch):
    """Rewritten after the dense read, before the columns' fetch: the pin refuses it."""
    import threading
    p = _filter_corpus(tmp_path / "c", files=1)[0]
    newer = pq.read_table(p)
    newer = newer.set_column(newer.schema.get_field_index("n"), "n",
                             pa.array(np.arange(newer.num_rows)))
    dense_done = threading.Event()
    _hook_dense(monkeypatch, after=lambda plan: dense_done.set())
    real = sources._native_fetch_columns

    def cols(*a, **k):
        assert dense_done.wait(30)
        pq.write_table(newer, p, row_group_size=200, compression="snappy")
        return real(*a, **k)
    monkeypatch.setattr(sources, "_native_fetch_columns", cols)
    with pytest.raises(NativeRefused, match="refused the filter columns.*object changed"):
        _read(p, True, monkeypatch)


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("half", ["dense", "columns", "both"])
def test_filter_read_errors_in_either_half(tmp_path, monkeypatch, overlap, half):
    import threading
    p = _filter_corpus(tmp_path / "c", files=1)[0]

    def dense(plan):
        raise OSError("dense went away")
    if half in ("dense", "both"):
        _hook_dense(monkeypatch, before=dense)
    if half in ("columns", "both"):
        def cols(*a, **k):
            raise OSError("columns went away")
        monkeypatch.setattr(sources, "_native_fetch_columns", cols)
    want = "dense went away" if half != "columns" else "columns went away"
    with pytest.raises(OSError, match=want):
        _read(p, overlap, monkeypatch)
    assert not [t for t in threading.enumerate() if t.name == "bench-read-cols"]


def test_missing_filter_column_raises_keyerror_either_way(tmp_path, monkeypatch):
    p = _filter_corpus(tmp_path / "c", files=1)[0]
    for overlap in ("0", "1"):
        monkeypatch.setenv(sources.NATIVE_OVERLAP_ENV, overlap)
        with pytest.raises(KeyError, match="nope"):
            sources.read_file(FS, p, "embedding", mode="native", rec={},
                              extra_columns=["nope"], extra={})


def test_bad_overlap_env_is_an_error(monkeypatch):
    monkeypatch.setenv(sources.NATIVE_OVERLAP_ENV, "maybe")
    with pytest.raises(ValueError, match="NOVA_BF_RUST_FETCH_OVERLAP"):
        sources.native_overlap_setting()
    monkeypatch.delenv(sources.NATIVE_OVERLAP_ENV)
    assert sources.native_overlap_setting() == "auto"


@pytest.mark.parametrize("env, ahead, want", [
    (None, True, True), (None, False, False), ("auto", True, True), ("auto", False, False),
    ("1", False, True), ("0", True, False)])
def test_overlap_follows_read_ahead_unless_set(monkeypatch, env, ahead, want):
    """auto (the default): the columns' overlap is on exactly when the readers read ahead;
    1 / 0 override it (read-ahead without the overlap stays testable)"""
    if env is None:
        monkeypatch.delenv(sources.NATIVE_OVERLAP_ENV, raising=False)
    else:
        monkeypatch.setenv(sources.NATIVE_OVERLAP_ENV, env)
    assert sources.native_overlap_for(ahead) is want


def test_the_columns_are_charged_beside_the_dense_read_only_with_the_overlap(tmp_path):
    """overlap on: the dense read's transient + the columns; off (read after it): the larger
    of the dense read and what its Client retains (staging pool cap, decode scratch) + the
    columns"""
    p = _filter_corpus(tmp_path / "c", files=1)[0]
    foot = sources.read_footer(FS, p, "embedding")
    tight = {"decode_threads": 2, "decode_backlog_bytes": 1}
    base = sources.native_dense_read_transient(foot, tight)
    cols = sources.native_columns_read_bytes(foot, FCOLS)
    on = sources.native_dense_read_transient(foot, tight, FCOLS, overlap=True)
    off = sources.native_dense_read_transient(foot, tight, FCOLS, overlap=False)
    assert on == base + cols and base <= off <= on
    # a dense read whose staging outgrows rust_fetch's default cap raises it to its need
    # first (native_raise_staging), so it retains all of it after the read
    big = dataclasses.replace(foot, max_chunk_bytes=sources.NATIVE_STAGING_POOL_BYTES,
                              num_row_groups=4)
    b_on = sources.native_dense_read_transient(big, tight, FCOLS, overlap=True)
    b_off = sources.native_dense_read_transient(big, tight, FCOLS, overlap=False)
    assert b_off == b_on
    files = [sources.FileRef(p, 0)]
    assert guards.native_read_transient(files, {p: foot}, tight, FCOLS, False) == off


def test_native_fetch_stats_sum_the_clients_and_count_per_file(monkeypatch):
    """the process's Clients' download counters, summed (none without the method); a
    file's are the difference over its read, as fetch_<name>"""
    class C:
        def __init__(self, n):
            self.n = n

        def fetch_stats(self):
            return {"stalls": self.n, "retries": 2 * self.n}
    a, b = C(1), C(3)
    monkeypatch.setitem(sources._NATIVE, "pid", os.getpid())
    monkeypatch.setitem(sources._NATIVE, "clients", {"a": a, "b": b, "old": object()})
    before = sources.native_fetch_stats()
    assert before == {"stalls": 4, "retries": 8}
    a.n = 2
    st = sources.Stages()
    assert sources.add_fetch_stats(st, before) == {"stalls": 5, "retries": 10}
    assert st.as_dict() == {"fetch_stalls": 1, "fetch_retries": 2}


def test_footer_lists_other_columns_and_models_charge_them(tmp_path):
    p = _filter_corpus(tmp_path / "c", files=1)[0]
    foot = sources.read_footer(FS, p, "embedding")
    md = pq.read_metadata(p)
    want = {}
    for i in range(md.num_row_groups):
        for j in range(md.num_columns):
            cc = md.row_group(i).column(j)
            top = cc.path_in_schema.split(".")[0]
            if top != "embedding":
                c, u = want.get(top, (0, 0))
                want[top] = (c + cc.total_compressed_size, u + cc.total_uncompressed_size)
    assert foot.other_columns == want and set(want) == set(FCOLS)
    cols = sum(c + u for c, u in want.values())
    assert sources.native_columns_read_bytes(foot, FCOLS) == cols
    assert sources.native_columns_read_bytes(foot, ()) == 0
    assert sources.native_columns_read_bytes(foot, ["absent"]) == 0
    tight = {"decode_threads": 2, "decode_backlog_bytes": 1}
    base = sources.native_dense_read_transient(foot, tight)
    assert sources.native_dense_read_transient(foot, tight, FCOLS) == base + cols
    files = [sources.FileRef(p, 0)]
    assert guards.native_read_transient(files, {p: foot}, tight, FCOLS) == base + cols
    # a Footer built without the other columns charges none
    bare = sources.Footer(10, 1, 160, 4, "float", 32, 10, "list", "SNAPPY")
    assert sources.native_columns_read_bytes(bare, FCOLS) == 0


def test_filtered_verify_guard_charges_the_filter_columns(monkeypatch):
    import dataclasses
    monkeypatch.setattr(guards, "usable_cpu_count", lambda: 32)
    monkeypatch.setattr(sources, "usable_cpu_count", lambda: 32)
    monkeypatch.setattr(guards, "mem_available_bytes", lambda: 1 << 50)
    seen, per = [], []
    real = guards.native_read_bytes

    def spy(*a, **kw):
        per.append(real(*a, **kw))
        return per[-1]

    def need(*pos, **kw):
        seen.append(pos[8])
        return 0
    monkeypatch.setattr(guards, "native_read_bytes", spy)
    monkeypatch.setattr(guards, "verify_memory_need", need)
    big = dataclasses.replace(_BIG, other_columns={"text": (1_500_000_000, 3_000_000_000),
                                                    "url": (50_000_000, 100_000_000)})
    args = _fineweb_like_args(prefetch=4, workers=4, filter_config="f.yaml")
    files = [sources.FileRef(f"f{i}", 5 << 30) for i in range(6)]
    footers = {r.path: big for r in files}
    # the overlap set on: the columns held beside every dense read
    monkeypatch.setenv(sources.NATIVE_OVERLAP_ENV, "1")
    guards.verify_memory_guard(args, files, footers, 1024, 10000, None)
    guards.verify_memory_guard(args, files, footers, 1024, 10000, None, columns=["text"])
    _, processes, _ = sources.reader_layout(4, 4, 6, split=True)
    plain, filt = seen
    assert filt - plain == processes * 4_500_000_000
    # auto: the text column (over the auto limit) turns read-ahead off, and with it the
    # overlap; read after the dense read, the columns are charged beside what its Client
    # keeps: every staging buffer of the dense read, its cap having been raised to them
    monkeypatch.delenv(sources.NATIVE_OVERLAP_ENV)
    guards.verify_memory_guard(args, files, footers, 1024, 10000, None, columns=["text"])
    serial = seen[-1]
    assert plain < serial <= filt

import os  # noqa: E402


# ---------------------------------------------------------------------------
# read-ahead ($NOVA_BF_IO_READ_AHEAD): two readers per download take turns
# ---------------------------------------------------------------------------


def test_reader_layout_read_ahead():
    assert sources.reader_layout(4, 4, 10, read_ahead=True) == (4, 8, 8)
    # the filter split's layout either way (nova-bf's uncompacted cap: 1.5 x io_workers)
    assert sources.reader_layout(4, 4, 10, split=True, read_ahead=True) == (4, 6, 8)
    assert sources.reader_layout(4, 4, 10, split=True) == (4, 6, 8)
    assert sources.reader_layout(16, 4, 10, read_ahead=True) == (4, 8, 16)
    assert sources.reader_layout(4, 4, 5, read_ahead=True) == (4, 5, 8)
    assert sources.reader_layout(1, 1, 1, read_ahead=True) == (1, 1, 1)  # one file: no turns
    assert sources.reader_layout(4, 4, 10) == (4, 4, 4)


def _source_blocks(path, ahead, monkeypatch, **kw):
    monkeypatch.setenv(sources.READ_AHEAD_ENV, "1" if ahead else "0")
    with ParquetSource(path, prefetch=2, workers=2, read_mode="native", **kw) as src:
        src.start()
        # two readers per download, but no more readers than files
        assert src.readers == (min(4, len(src.files)) if ahead else 2) and src.downloads == 2
        return [(b.offset, np.asarray(b.vectors).tobytes()) for b in src]


@pytest.mark.parametrize("shape", ["fineweb", "onerg"])
def test_read_ahead_blocks_identical(tmp_path, monkeypatch, shape):
    path, column = _corpus(tmp_path / "c", shape)
    on = _source_blocks(path, True, monkeypatch, column=column)
    off = _source_blocks(path, False, monkeypatch, column=column)
    assert on and on == off


def test_read_ahead_filtered_blocks_identical(tmp_path, monkeypatch):
    from bench.data.filters import reader as filtered
    _filter_corpus(tmp_path / "c", files=5, rows=300)
    job = filtered.FilterJob({"must": [{"field": "lang", "match": "en"}]}, threads=1,
                             selfcheck=False)
    got = {}
    for ahead in (False, True):
        monkeypatch.setenv(sources.READ_AHEAD_ENV, "1" if ahead else "0")
        with ParquetSource(str(tmp_path / "c"), column="embedding", prefetch=2, workers=2,
                           read_mode="native", filter_job=job) as src:
            src.start()
            got[ahead] = [(b.offset, np.asarray(b.vectors).tobytes(),
                           b.filter.row_mask().tobytes()) for b in src]
    assert got[True] and got[True] == got[False]


@pytest.mark.parametrize("ahead", [True, False])
def test_next_file_starts_while_the_last_one_finishes(tmp_path, monkeypatch, ahead):
    """One download: each file's read waits, after its downloads end, until the next file's
    read has started -- only another reader taking its turn can start it. Downloads never
    overlap (one permit)."""
    import functools
    import readhooks
    path, column = _corpus(tmp_path / "c", "onerg")
    _corpus(tmp_path / "c2", "onerg", seed=1)   # four files: two more in another directory
    import shutil
    for i, name in enumerate(sorted(os.listdir(tmp_path / "c2"))):
        shutil.copy(tmp_path / "c2" / name, tmp_path / "c" / f"part-1{i:04d}.parquet")
    names = sorted(os.listdir(tmp_path / "c"))
    marks = tmp_path / "marks"
    marks.mkdir()
    fn = functools.partial(readhooks.read_ahead_probe, marks=str(marks),
                           after=dict(zip(names, names[1:])))
    monkeypatch.setenv(sources.READ_AHEAD_ENV, "1" if ahead else "0")
    with ParquetSource(path, column=column, prefetch=1, workers=1, read_mode="native",
                       read_fn=fn) as src:
        src.start()
        if not ahead:
            with pytest.raises(Exception, match="did not start while"):
                list(src)
            return
        assert len(list(src)) == len(names)
    t = [float((marks / f"{n}.start").read_text()) for n in names]
    assert t == sorted(t)   # one download at a time, in file order


def _hold_decode(tmp_path, monkeypatch, ahead, make_src, wait_s):
    """Read every file once with each file's pyarrow decodes (they run after the file's
    downloads have landed) held until the next file's read has started; returns the
    files whose decode the next file did not start beside (``.late`` marks)."""
    import functools
    import readhooks
    marks = tmp_path / "marks"
    marks.mkdir()
    monkeypatch.setenv(sources.READ_AHEAD_ENV, "1" if ahead else "0")
    src = make_src(lambda names: functools.partial(
        readhooks.read_ahead_probe, marks=str(marks), after=dict(zip(names, names[1:])),
        hold_decode=True, wait_s=wait_s))
    with src:
        src.start()
        assert src.downloads == 1
        n = len(list(src))
    return n, sorted(p.name for p in marks.glob("*.late"))


@pytest.mark.parametrize("overlap", ["0", "1"])
@pytest.mark.parametrize("ahead", [True, False])
def test_read_ahead_releases_the_download_before_the_filter_columns_decode(
        tmp_path, monkeypatch, ahead, overlap):
    """One download, a filtered read (vectors + filter columns, fetched beside the vectors
    or after them): with read-ahead the next file starts while this file's filter columns
    are still to decode -- the permit went back as the downloads landed; without it the
    permit is held until the block is in its slot, so the decode waits in vain"""
    from bench.data.filters import reader as filtered
    monkeypatch.setenv(sources.NATIVE_OVERLAP_ENV, overlap)
    paths = _filter_corpus(tmp_path / "c", files=4, rows=300)
    names = [os.path.basename(p) for p in paths]
    job = filtered.FilterJob({"must": [{"field": "lang", "match": "en"}]}, threads=1,
                             selfcheck=False)
    n, late = _hold_decode(tmp_path, monkeypatch, ahead, lambda fn: ParquetSource(
        str(tmp_path / "c"), column="embedding", prefetch=1, workers=1, read_mode="native",
        filter_job=job, read_fn=fn(names)), wait_s=10.0 if ahead else 1.0)
    assert n == 4
    if ahead:
        assert late == []
    else:
        assert late == [f"{x}.late" for x in names[:-1]]


def _mv_corpus(root):
    """Three small multivector files (two row groups each); returns their names."""
    root.mkdir()
    rng = np.random.default_rng(3)
    names = []
    for i in range(3):
        col = [rng.standard_normal((t, 8), dtype=np.float32).tolist()
               for t in rng.integers(1, 5, 60)]
        names.append(f"part-{i:05d}.parquet")
        pq.write_table(pa.table({"vec": pa.array(col, pa.list_(pa.list_(pa.float32())))}),
                       str(root / names[-1]), row_group_size=30)
    return names


@pytest.mark.parametrize("ahead", [True, False])
def test_read_ahead_releases_the_download_before_a_multivector_decode(
        tmp_path, monkeypatch, ahead):
    """The multivector read through the rust_fetch download, then pyarrow decode (the path
    with the native multivector decoder off): with read-ahead the next file starts before
    this one decodes"""
    import functools
    from bench.data.formats import multivector as multivec
    # the held decode is pyarrow's, which only this path runs
    monkeypatch.setenv(sources.NATIVE_MULTIVECTOR_ENV, "0")
    root = tmp_path / "c"
    names = _mv_corpus(root)
    n, late = _hold_decode(tmp_path, monkeypatch, ahead, lambda fn: ParquetSource(
        str(root), column="vec", prefetch=1, workers=1, read_mode="native",
        codec=multivec.CODEC,
        # a read_fn of its own gets the codec as read_file would (ParquetSource adds it
        # only to its default read_fn)
        read_fn=functools.partial(fn(names), codec=multivec.CODEC)),
        wait_s=10.0 if ahead else 1.0)
    assert n == 3
    assert late == ([] if ahead else [f"{x}.late" for x in names[:-1]])


@pytest.mark.parametrize("ahead", [True, False])
def test_read_ahead_releases_the_download_before_a_native_multivector_decode_returns(
        tmp_path, monkeypatch, ahead):
    """The native multivector decoder (the default) decodes inside rust_fetch, so there is
    no separate decode to hold: with read-ahead the next file starts before this file's
    read has returned (the decoder raised the download permit as its chunks landed);
    without it the permit is held until the block is in its slot, so the next file
    cannot start while this one's read is still unfinished"""
    import functools
    import readhooks
    from bench.data.formats import multivector as multivec
    pytest.importorskip("rust_fetch")
    monkeypatch.delenv(sources.NATIVE_MULTIVECTOR_ENV, raising=False)
    root = tmp_path / "c"
    names = _mv_corpus(root)
    marks = tmp_path / "marks"
    marks.mkdir()
    fn = functools.partial(readhooks.read_ahead_probe, marks=str(marks),
                           after=dict(zip(names, names[1:])), codec=multivec.CODEC,
                           wait_s=10.0 if ahead else 1.0)
    monkeypatch.setenv(sources.READ_AHEAD_ENV, "1" if ahead else "0")
    with ParquetSource(str(root), column="vec", prefetch=1, workers=1, read_mode="native",
                       codec=multivec.CODEC, read_fn=fn) as src:
        src.start()
        assert src.downloads == 1
        if not ahead:
            with pytest.raises(Exception, match="did not start while"):
                list(src)
            return
        blocks = list(src)
    assert len(blocks) == 3
    assert all(b.info["read_path"] == "native" for b in blocks)


def test_auto_read_ahead_is_resolved_alike_in_both_readers(tmp_path, monkeypatch):
    """auto: off once the columns fetched besides the vectors exceed the bound (compressed,
    the first file's footer), else on; an explicit setting wins. The harness and nova-bf
    resolve the same file and columns alike (nova-bf also counts its id column)."""
    from types import SimpleNamespace
    compute = pytest.importorskip("nova_bf.compute")
    # two files: one file leaves no second reader, so a source falls back to read-ahead off
    paths = _filter_corpus(tmp_path / "c", files=2, rows=900)
    fs, files = sources.list_parquet(str(tmp_path / "c"))
    foot = sources.read_footer(fs, files[0].path, "embedding")
    store = SimpleNamespace(read_metadata=pq.read_metadata)
    nb_files = [SimpleNamespace(read_path=paths[0])]
    text = foot.other_columns["text"][0]
    assert text > 0
    monkeypatch.setattr(compute, "READ_AHEAD_AUTO_MAX_COLUMN_BYTES", text)
    monkeypatch.setattr(sources, "READ_AHEAD_AUTO_MAX_COLUMN_BYTES", text)
    monkeypatch.setenv(sources.READ_AHEAD_ENV, "auto")
    for cols, on in ((["text"], True), (["text", "lang"], False), ([], True)):
        h = sources.resolve_read_ahead(foot, cols)
        n = compute.resolve_read_ahead(store, nb_files, cols)
        assert h["on"] is n["on"] is on and h["setting"] == n["setting"] == "auto", cols
        assert h["why"] == n["why"]
    for env, on in (("1", True), ("0", False)):
        monkeypatch.setenv(sources.READ_AHEAD_ENV, env)
        assert sources.resolve_read_ahead(foot, ["text", "lang"])["on"] is on
        assert compute.resolve_read_ahead(store, nb_files, ["text", "lang"])["on"] is on
    # a source resolves it from its filter fields, and records why
    monkeypatch.setenv(sources.READ_AHEAD_ENV, "auto")
    from bench.data.filters import reader as filtered
    for fields, on in ((["text"], True), (["text", "lang"], False)):
        job = filtered.FilterJob({"must": [{"field": f, "match": "x"} for f in fields]},
                                 threads=1, selfcheck=False)
        src = ParquetSource(str(tmp_path / "c"), column="embedding", prefetch=1, workers=1,
                            read_mode="native", filter_job=job)
        assert src.read_ahead is on and src.read_ahead_setting == "auto"
        assert ("<=" if on else ">") in src.read_ahead_why
    # too few files for a second reader: off as the readers run it, with the reason
    _filter_corpus(tmp_path / "one", files=1, rows=900)
    job = filtered.FilterJob({"must": [{"field": "text", "match": "x"}]},
                             threads=1, selfcheck=False)
    src = ParquetSource(str(tmp_path / "one"), column="embedding", prefetch=1, workers=1,
                        read_mode="native", filter_job=job)
    assert src.read_ahead is False and src.read_ahead_setting == "auto"
    assert src.read_ahead_why.startswith("off: 1 file(s)") and "<=" in src.read_ahead_why


def test_read_ahead_keeps_each_processs_decode_share(tmp_path, monkeypatch):
    """Read-ahead doubles the reader processes: each process's rust_fetch Client gets
    nova-bf's one Client's decode threads either way"""
    import readhooks
    path, column = _corpus(tmp_path / "c", "onerg")
    seen = {}
    for ahead in (False, True):
        monkeypatch.setenv(sources.READ_AHEAD_ENV, "1" if ahead else "0")
        with ParquetSource(path, column=column, prefetch=2, workers=2, read_mode="native",
                           pa_cpu_threads=4, read_fn=readhooks.client_decode_probe) as src:
            src.start()
            got = [b.info for b in src]
            assert src.downloads == 2 and src.readers == (min(4, len(got)) if ahead else 2)
            want = [{k: v for k, v in d.items() if k != "threads"}
                    for d in sources.reader_client_settings(
                        src.readers, file_bytes=sources.reader_file_bytes(src.footers.values()),
                        downloads=src.downloads)]
            assert src.decode_threads()[0] == sources.novabf_decode_threads() * src.readers
        seen[ahead] = {i["pid"]: i["client_decode"] for i in got}
        assert all(d in want for d in seen[ahead].values())


def test_read_ahead_reader_failure_is_raised(tmp_path, monkeypatch):
    import functools
    import readhooks
    path, column = _corpus(tmp_path / "c", "onerg")
    monkeypatch.setenv(sources.READ_AHEAD_ENV, "1")
    fn = functools.partial(readhooks.failing_read, fail="part-00001.parquet")
    with ParquetSource(path, column=column, prefetch=2, workers=1, read_mode="native",
                       read_fn=fn) as src:
        src.start()
        assert src.readers == 2 and src.downloads == 1
        with pytest.raises(Exception, match="s3 went away"):
            list(src)


def test_read_ahead_guard_charges_every_reader(monkeypatch):
    monkeypatch.setattr(guards, "usable_cpu_count", lambda: 32)
    monkeypatch.setattr(sources, "usable_cpu_count", lambda: 32)
    monkeypatch.setattr(guards, "mem_available_bytes", lambda: 1 << 50)
    seen, per = [], []
    real = guards.native_read_bytes

    def spy(*a, **kw):
        per.append(real(*a, **kw))
        return per[-1]

    def need(*pos, **kw):
        seen.append(pos[8])
        return 0
    monkeypatch.setattr(guards, "native_read_bytes", spy)
    monkeypatch.setattr(guards, "verify_memory_need", need)
    args = _fineweb_like_args(prefetch=4, workers=4)
    files = [sources.FileRef(f"f{i}", 5 << 30) for i in range(6)]
    footers = {r.path: _BIG for r in files}
    for ahead in ("0", "1"):
        monkeypatch.setenv(sources.READ_AHEAD_ENV, ahead)
        guards.verify_memory_guard(args, files, footers, 1024, 10000, None)
    # 4 downloads: 4 reader processes, 6 with read-ahead (8, capped at the 6 files); every
    # process is charged its read (its decode share shrinks as the processes grow)
    assert len(per) == 2
    assert seen[0] == 4 * per[0] and seen[1] == 6 * per[1]
