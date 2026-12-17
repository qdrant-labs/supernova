"""rust_fetch dense read path (on by default; `params.rust_fetch_dense`,
NOVA_BF_RUST_FETCH_DENSE overrides; `Store.read_dense`).

Contract: when it returns an array, the bytes equal `dense_to_2d` on the
pyarrow read; when it can't reproduce that exactly, it returns None and the
reader falls back to pyarrow; and a whole `run_compute` produces the same
output files with the flag on as off -- with ids, filters and a second
vector type riding along on the pyarrow side.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

rust_fetch = pytest.importorskip("rust_fetch")
pytest.importorskip("torch")

from nova_bf import io as nio
from nova_bf.compute import run_compute
from nova_bf.config import (
    BruteForceConfig,
    CorpusConfig,
    OutputConfig,
    ParamsConfig,
    QueriesConfig,
    SearchSpec,
)
from nova_bf.io import Store, dense_to_2d


@pytest.fixture
def native_on(monkeypatch):
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "1")


def _dense_col(v, kind="list"):
    n, dim = v.shape
    vt = pa.float16() if v.dtype == np.float16 else pa.float32()
    flat = pa.array(v.reshape(-1), type=vt)
    if kind == "fixed":
        return pa.FixedSizeListArray.from_arrays(flat, dim)
    return pa.ListArray.from_arrays(pa.array(np.arange(n + 1, dtype=np.int32) * dim), flat)


def _pyarrow_ref(path, col):
    return dense_to_2d(pq.read_table(path, columns=[col])[col])


@pytest.mark.parametrize("np_type", [np.float32, np.float16])
@pytest.mark.parametrize("kind", ["list", "fixed"])
@pytest.mark.parametrize("compression", ["none", "snappy", "zstd"])
def test_read_dense_matches_dense_to_2d(tmp_path, native_on, np_type, kind, compression):
    v = np.random.default_rng(3).standard_normal((300, 10)).astype(np_type)
    p = tmp_path / "f.parquet"
    pq.write_table(pa.table({"id": pa.array(range(300)), "dense_embedding": _dense_col(v, kind)}),
                   str(p), compression=compression, row_group_size=70)
    store = Store(str(tmp_path))
    f = store.list_parquets()[0]
    got = store.read_dense(f.read_path, "dense_embedding", f.size)
    ref = _pyarrow_ref(str(p), "dense_embedding")
    assert got is not None
    assert got.dtype == ref.dtype and got.shape == ref.shape
    assert got.tobytes() == ref.tobytes()
    assert got.flags.c_contiguous


@pytest.fixture
def fresh_rust_fetch_cfg(monkeypatch):
    """Built-in defaults, no env overrides, restored afterwards."""
    for k in ("DENSE", "SPARSE", "COLUMNS", "OVERLAP", "CONC", "PART_MIB", "CHUNKS",
              "STAGING_MIB", "THREADS", "DECODE_THREADS", "BACKLOG_MIB"):
        monkeypatch.delenv(f"NOVA_BF_RUST_FETCH_{k}", raising=False)
    monkeypatch.setattr(nio, "_NATIVE_CFG", dict(nio._NATIVE_DEFAULTS))
    monkeypatch.setattr(nio, "_NATIVE_READERS", {"io_workers": None})


def _one_file(tmp_path):
    p = tmp_path / "f.parquet"
    pq.write_table(pa.table({"dense_embedding": _dense_col(np.ones((3, 2), np.float32))}), str(p))
    return p


def test_on_by_default(tmp_path, fresh_rust_fetch_cfg):
    p = _one_file(tmp_path)
    assert nio.rust_fetch_dense_enabled() and nio.rust_fetch_columns_enabled()
    assert Store(str(tmp_path)).read_dense(str(p), "dense_embedding") is not None


def test_env_zero_disables(tmp_path, fresh_rust_fetch_cfg, monkeypatch):
    p = _one_file(tmp_path)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "0")
    assert Store(str(tmp_path)).read_dense(str(p), "dense_embedding") is None


def test_config_disables_and_env_overrides_config(tmp_path, fresh_rust_fetch_cfg, monkeypatch):
    p = _one_file(tmp_path)
    nio.configure_rust_fetch(dense=False, columns=False, concurrency=7)
    assert Store(str(tmp_path)).read_dense(str(p), "dense_embedding") is None
    assert not nio.rust_fetch_columns_enabled()
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "1")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_CONC", "9")
    assert Store(str(tmp_path)).read_dense(str(p), "dense_embedding") is not None
    got = nio.rust_fetch_settings()
    assert got["dense"] is True and got["columns"] is False and got["concurrency"] == 9


@pytest.mark.parametrize("cfg, env, ahead, want_setting, want", [
    ("auto", None, True, "auto", True), ("auto", None, False, "auto", False),
    (True, None, False, True, True), (False, None, True, False, False),
    (True, "auto", False, "auto", False), ("auto", "0", True, False, False),
    ("auto", "1", False, True, True), ("auto", None, None, "auto", False)])
def test_overlap_auto_follows_read_ahead_and_explicit_wins(fresh_rust_fetch_cfg, monkeypatch,
                                                            cfg, env, ahead, want_setting, want):
    """params.rust_fetch_overlap (default auto) and NOVA_BF_RUST_FETCH_OVERLAP (1/0/auto):
    auto is on exactly when the scan reads ahead (unresolved: off); explicit wins"""
    nio.configure_rust_fetch(overlap=cfg)
    if env is not None:
        monkeypatch.setenv("NOVA_BF_RUST_FETCH_OVERLAP", env)
    assert nio.rust_fetch_overlap_setting() == want_setting
    assert nio.rust_fetch_overlap_enabled(ahead) is want
    assert nio.rust_fetch_settings()["overlap"] == want_setting


def test_overlap_defaults_to_auto(fresh_rust_fetch_cfg, monkeypatch):
    from nova_bf.config import ParamsConfig
    assert ParamsConfig().rust_fetch_overlap == "auto"
    assert nio.rust_fetch_overlap_setting() == "auto"
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_OVERLAP", "maybe")
    with pytest.raises(ValueError, match="NOVA_BF_RUST_FETCH_OVERLAP"):
        nio.rust_fetch_overlap_setting()


def test_fetch_stats_sum_the_clients(monkeypatch):
    """the process's clients' download counters, summed; a client without them adds none;
    the settings carry the clients' stall timeout"""
    class C:
        stall_timeout_s = 10.0

        def __init__(self, n):
            self.n = n

        def fetch_stats(self):
            return {"stalls": self.n, "retries": 2 * self.n}
    monkeypatch.setitem(nio._NATIVE, "pid", os.getpid())
    monkeypatch.setitem(nio._NATIVE, "clients", {"a": C(1), "b": C(2), "c": object()})
    assert nio.rust_fetch_fetch_stats() == {"stalls": 3, "retries": 6}
    assert nio.rust_fetch_settings()["stall_timeout_s"] == 10.0
    monkeypatch.setitem(nio._NATIVE, "clients", {})
    assert nio.rust_fetch_fetch_stats() == {} and nio.rust_fetch_settings()["stall_timeout_s"] is None


def test_bad_env_bool_is_an_error(fresh_rust_fetch_cfg, monkeypatch):
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_COLUMNS", "maybe")
    with pytest.raises(ValueError, match="NOVA_BF_RUST_FETCH_COLUMNS"):
        nio.rust_fetch_columns_enabled()


def test_params_config_turns_it_off_for_a_run(tmp_path, fresh_rust_fetch_cfg, monkeypatch):
    """`params.rust_fetch_dense: false` alone (no env) keeps the run on pyarrow."""
    cdir, qpath = _corpus(tmp_path, np.float32)
    calls = []
    real = Store.read_dense_versioned

    def spy(self, *a, **k):
        r = real(self, *a, **k)
        calls.append(r is not None)
        return r

    monkeypatch.setattr(Store, "read_dense_versioned", spy)
    off = _run(cdir, qpath, tmp_path / "off", SEARCHES["dense_only"],
               rust_fetch_dense=False, rust_fetch_columns=False)
    assert calls == []
    on = _run(cdir, qpath, tmp_path / "on", SEARCHES["dense_only"])
    assert calls and all(calls), calls
    assert off and off == on


@pytest.mark.parametrize("rows,typ", [
    ([[1.0, 2.0], None], pa.list_(pa.float32())),            # null row
    ([[1.0, 2.0], [3.0]], pa.list_(pa.float32())),           # ragged
    ([[1.0, 2.0], [3.0, 4.0]], pa.list_(pa.float64())),      # widened by dense_to_2d
])
def test_unsupported_layouts_return_none(tmp_path, native_on, rows, typ):
    p = tmp_path / "f.parquet"
    pq.write_table(pa.table({"dense_embedding": pa.array(rows, typ)}), str(p))
    assert Store(str(tmp_path)).read_dense(str(p), "dense_embedding") is None


def test_empty_file_matches_dense_to_2d(tmp_path, native_on):
    p = tmp_path / "f.parquet"
    pq.write_table(pa.table({"dense_embedding": _dense_col(np.zeros((0, 4), np.float32))}), str(p))
    got = Store(str(tmp_path)).read_dense(str(p), "dense_embedding")
    ref = _pyarrow_ref(str(p), "dense_embedding")
    assert got.shape == ref.shape == (0, 0) and got.dtype == ref.dtype


def test_store_uri_gating(native_on):
    assert Store("s3://bucket/prefix")._native_ok
    s = Store("s3://bucket/prefix?region=us-west-2")
    assert s._native_ok and s._native_region == "us-west-2"
    assert not Store("s3://bucket/prefix?endpoint_override=localhost:9000&scheme=http")._native_ok


def test_missing_extension_falls_back(tmp_path, native_on, monkeypatch, caplog):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "rust_fetch":
            raise ImportError("not installed")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setitem(nio._NATIVE, "warned", set())
    p = tmp_path / "f.parquet"
    pq.write_table(pa.table({"dense_embedding": _dense_col(np.ones((3, 2), np.float32))}), str(p))
    with caplog.at_level(logging.WARNING, logger="nova_bf.io"):
        assert Store(str(tmp_path)).read_dense(str(p), "dense_embedding") is None
    assert "rust_fetch is not importable" in caplog.text


# --- whole runs: flag on == flag off ----------------------------------------


def _corpus(root, np_type, *, ragged_file=False):
    rng = np.random.default_rng(5)
    cdir = root / "c"
    cdir.mkdir(parents=True)
    g = 0
    for fi, n in enumerate((37, 1, 50, 23)):
        v = rng.standard_normal((n, 12)).astype(np_type)
        dense = _dense_col(v)
        if ragged_file and fi == 2:
            # One file the native path must refuse; the run reads it with
            # pyarrow ... which rejects ragged rows itself, so make it a
            # float64 file instead (valid, but not a native layout).
            dense = pa.array(v.astype(np.float64).tolist(), pa.list_(pa.float64()))
        sparse = pa.array(
            [{"indices": [int(i) for i in rng.choice(30, 3, replace=False)],
              "values": [float(x) for x in rng.random(3)]} for _ in range(n)],
            pa.struct([("indices", pa.list_(pa.uint32())), ("values", pa.list_(pa.float32()))]),
        )
        t = pa.table({
            "sid": pa.array([f"d{g + r}" for r in range(n)]),
            "dense_embedding": dense,
            "lang": pa.array(rng.choice(["en", "de"], n)),
            "sparse_embedding": sparse,
        })
        pq.write_table(t, str(cdir / f"f{fi}.parquet"), row_group_size=16)
        g += n
    qv = rng.standard_normal((6, 12)).astype(np.float32)
    qs = pa.array(
        [{"indices": [int(i) for i in rng.choice(30, 4, replace=False)],
          "values": [float(x) for x in rng.random(4)]} for _ in range(6)],
        pa.struct([("indices", pa.list_(pa.uint32())), ("values", pa.list_(pa.float32()))]),
    )
    qpath = root / "q.parquet"
    pq.write_table(pa.table({
        "qid": pa.array([f"q{i}" for i in range(6)]),
        "dense_embedding": _dense_col(qv),
        "sparse_embedding": qs,
        "want": pa.array(["en", "de", "en", "de", "en", "en"]),
    }), str(qpath))
    return cdir, qpath


def _run(cdir, qpath, out, searches, id_column="sid", **params):
    out.mkdir()
    run_compute(BruteForceConfig(
        corpus=CorpusConfig(path=str(cdir), id_column=id_column),
        queries=QueriesConfig(path=str(qpath), id_column="qid", payload_fields=["want"]),
        output=OutputConfig(path=str(out)),
        params=ParamsConfig(io_workers=2, dense_batch_size=16, **params),
        searches=searches,
    ))
    return {
        p.name: pq.read_table(str(p)).to_pydict()
        for p in sorted(out.glob("*.parquet"))
    }


SEARCHES = {
    "dense_only": [SearchSpec(name="d", k=7, metric="cosine")],
    "dense_filtered": [
        SearchSpec(name="d", k=7, metric="dot"),
        SearchSpec(name="f", k=5, metric="dot",
                   filter={"must": [{"field": "lang", "match_from_query": "want"}]}),
    ],
    "dense_and_sparse": [
        SearchSpec(name="d", k=7, metric="euclidean"),
        SearchSpec(name="s", k=4, metric="dot", vector_type="sparse"),
    ],
}


@pytest.mark.parametrize("np_type", [np.float32, np.float16])
@pytest.mark.parametrize("which", list(SEARCHES))
@pytest.mark.parametrize("id_column", ["sid", None])
def test_run_outputs_identical_flag_on_vs_off(tmp_path, monkeypatch, np_type, which, id_column):
    cdir, qpath = _corpus(tmp_path, np_type)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "0")
    off = _run(cdir, qpath, tmp_path / "off", SEARCHES[which], id_column)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "1")
    on = _run(cdir, qpath, tmp_path / "on", SEARCHES[which], id_column)
    assert off and off == on


def test_run_with_one_fallback_file_is_identical(tmp_path, monkeypatch):
    cdir, qpath = _corpus(tmp_path, np.float32, ragged_file=True)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "0")
    off = _run(cdir, qpath, tmp_path / "off", SEARCHES["dense_filtered"])
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "1")
    on = _run(cdir, qpath, tmp_path / "on", SEARCHES["dense_filtered"])
    assert off and off == on


def test_native_path_is_actually_taken(tmp_path, monkeypatch):
    """Guard against the equality tests passing because the flag silently
    did nothing."""
    cdir, qpath = _corpus(tmp_path, np.float32)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "1")
    calls = []
    real = Store.read_dense_versioned

    def spy(self, *a, **k):
        r = real(self, *a, **k)
        calls.append(r is not None)
        return r

    monkeypatch.setattr(Store, "read_dense_versioned", spy)
    _run(cdir, qpath, tmp_path / "on", SEARCHES["dense_filtered"])
    assert calls and all(calls), calls


# --- hardening from the 2026-11-01 review rounds ----------------------------


def test_endpoint_override_env_keeps_pyarrow(monkeypatch, native_on):
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", "http://localhost:1")
    assert not Store("s3://bucket/prefix")._native_ok


def test_transport_failure_disables_native_for_the_store(tmp_path, native_on, monkeypatch):
    p = tmp_path / "f.parquet"
    pq.write_table(pa.table({"dense_embedding": _dense_col(np.ones((3, 2), np.float32))}), str(p))
    store = Store(str(tmp_path))

    class Boom:
        def dense_plan(self, *a, **k):
            raise OSError("simulated transport failure")

    monkeypatch.setattr(nio, "_native_client", lambda region, s3=None: Boom())
    assert store.read_dense(str(p), "dense_embedding") is None
    assert store._native_failed
    monkeypatch.setattr(nio, "_native_client", lambda region, s3=None: pytest.fail("native used after failure"))
    assert store.read_dense(str(p), "dense_embedding") is None


def test_stale_listing_size_is_not_trusted(tmp_path, native_on):
    v = np.random.default_rng(0).standard_normal((10, 4)).astype(np.float32)
    p = tmp_path / "f.parquet"
    pq.write_table(pa.table({"dense_embedding": _dense_col(v)}), str(p))
    got = Store(str(tmp_path)).read_dense(str(p), "dense_embedding", size=1)  # wildly wrong
    assert got is not None and got.tobytes() == v.tobytes()


def test_object_rewritten_mid_read_falls_back(tmp_path, native_on, monkeypatch):
    v = np.ones((10, 4), np.float32)
    p = tmp_path / "f.parquet"
    pq.write_table(pa.table({"dense_embedding": _dense_col(v)}), str(p), row_group_size=2)
    client = nio._native_client(None)
    real_plan = type(client).dense_plan

    class Rewriting:
        def dense_plan(self, *a, **k):
            plan = client.dense_plan(*a, **k)
            # Rewrite the file between planning and reading (new version).
            pq.write_table(pa.table({"dense_embedding": _dense_col(v * 2)}), str(p), row_group_size=2)
            return plan

        def read_dense_into(self, *a, **k):
            return client.read_dense_into(*a, **k)

        def raise_staging_pool_bytes(self, n):  # an earlier run left the auto cap on
            return client.raise_staging_pool_bytes(n)

    monkeypatch.setattr(nio, "_native_client", lambda region, s3=None: Rewriting())
    assert Store(str(tmp_path)).read_dense(str(p), "dense_embedding") is None


@pytest.mark.parametrize("role", ["id", "filter"])
def test_dense_column_with_another_role_uses_pyarrow(tmp_path, monkeypatch, role):
    cdir, qpath = _corpus(tmp_path, np.float32)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "1")
    calls = []
    monkeypatch.setattr(Store, "read_dense_versioned", lambda self, *a, **k: calls.append(1))
    searches = [SearchSpec(name="d", k=3, metric="dot")]
    with pytest.raises(Exception):  # nonsensical configs: they fail, but via pyarrow
        if role == "id":
            _run(cdir, qpath, tmp_path / "o", searches, id_column="dense_embedding")
        else:
            _run(cdir, qpath, tmp_path / "o", [SearchSpec(
                name="f", k=3, metric="dot",
                filter={"must": [{"field": "dense_embedding", "match_from_query": "want"}]})])
    assert not calls


def test_interpreter_exit_with_daemon_readers_mid_call_does_not_abort(tmp_path):
    """nova-bf's reader threads are daemon threads; without the atexit drain,
    finalizing while one is inside a native call aborts the process (rc 134)."""
    import subprocess
    import sys
    import textwrap

    v = np.random.default_rng(0).standard_normal((100_000, 32)).astype(np.float32)
    pq.write_table(pa.table({"e": _dense_col(v, "fixed")}), str(tmp_path / "f.parquet"), row_group_size=5000)
    src = str(Path(nio.__file__).resolve().parents[1])
    code = textwrap.dedent(f"""
        import os, sys, threading, time
        sys.path.insert(0, {src!r})
        os.environ["NOVA_BF_RUST_FETCH_DENSE"] = "1"
        from nova_bf.io import Store
        st = Store({str(tmp_path)!r}); p = {str(tmp_path / "f.parquet")!r}
        def loop():
            while True:
                st.read_dense(p, "e")
        for _ in range(6):
            threading.Thread(target=loop, daemon=True).start()
        time.sleep(0.5)
    """)
    for _ in range(3):
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=120)
        assert r.returncode == 0, (r.returncode, r.stderr[-500:])


def test_file_rewritten_between_native_and_side_column_reads_is_reread(tmp_path, monkeypatch):
    """Ids must never be paired with vectors from another file version (the
    columns read after the dense read; see the overlap tests for beside it)."""
    cdir, qpath = _corpus(tmp_path, np.float32)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_OVERLAP", "0")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "0")
    files = sorted(cdir.glob("*.parquet"))
    target = files[0]
    # Version B: same rows/ids, different vectors.
    t = pq.read_table(str(target))
    vb = np.random.default_rng(123).standard_normal((len(t), 12)).astype(np.float32)
    tb = t.set_column(t.schema.get_field_index("dense_embedding"), "dense_embedding", _dense_col(vb))
    real = Store.read_dense_versioned

    def rewrite_after(self, read_path, column, **kw):
        r = real(self, read_path, column, **kw)
        if read_path.endswith(target.name):
            pq.write_table(tb, str(target), row_group_size=16)
        return r

    expect_root = tmp_path / "expect"
    expect_root.mkdir()
    ec = expect_root / "c"
    ec.mkdir()
    for p in files:
        pq.write_table(tb if p == target else pq.read_table(str(p)), str(ec / p.name), row_group_size=16)
    expected = _run(ec, qpath, tmp_path / "off", SEARCHES["dense_filtered"])
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "1")
    monkeypatch.setattr(Store, "read_dense_versioned", rewrite_after)
    got = _run(cdir, qpath, tmp_path / "on", SEARCHES["dense_filtered"])
    assert got == expected


def test_drain_cancels_inflight_native_calls(tmp_path):
    """The atexit drain must not wait out a stalled native read."""
    import subprocess
    import sys
    import textwrap

    src = str(Path(nio.__file__).resolve().parents[1])
    code = textwrap.dedent(f"""
        import os, sys, threading, time
        sys.path.insert(0, {src!r})
        os.environ["NOVA_BF_RUST_FETCH_DENSE"] = "1"
        import nova_bf.io as nio
        # A stalled 'S3' endpoint: accepts, never answers.
        import socket
        srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(64)
        port = srv.getsockname()[1]
        import rust_fetch
        c = rust_fetch.Client(endpoint=f"http://127.0.0.1:{{port}}", allow_http=True,
                              part_timeout_s=600, connect_timeout_s=600, region="us-east-1")
        nio._NATIVE["pid"] = os.getpid(); nio._NATIVE["clients"][None] = c
        os.environ["AWS_ACCESS_KEY_ID"] = "x"; os.environ["AWS_SECRET_ACCESS_KEY"] = "y"
        def stuck():
            nio._native_enter()
            try:
                c.dense_plan("s3://b/k.parquet", "e")
            except Exception:
                pass
            finally:
                nio._native_exit()
        threading.Thread(target=stuck, daemon=True).start()
        time.sleep(0.5)
        sys.exit(3)
    """)
    import time as _t
    t0 = _t.time()
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=120)
    assert r.returncode == 3, (r.returncode, r.stderr[-500:])
    assert _t.time() - t0 < 20


def test_fork_resets_inflight_accounting():
    import os

    nio._native_enter()
    try:
        pid = os.fork()
        if pid == 0:
            ok = nio._INFLIGHT["n"] == 0
            os._exit(0 if ok else 1)
        _, st = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(st) == 0
    finally:
        nio._native_exit()


@pytest.mark.parametrize("name,sub,native", [
    ("__filename", "plain", False),   # pyarrow's dataset reserves __-fields
    ("e", "e=7", False),              # hive segments: pyarrow parses ANY k=v
    ("e", "x=1", False),              # directory into a partition field
    ("emb", "e=7", False),
    ("e", "%65=5", False),
    ("e", "k=%FF", False),
    ("e", "plain_dir", True),
])
def test_dataset_special_names_keep_pyarrow(tmp_path, native_on, name, sub, native):
    d = tmp_path / sub
    d.mkdir()
    p = d / f"{name}.parquet"
    pq.write_table(pa.table({name: _dense_col(np.ones((3, 4), np.float32), "fixed")}), str(p))
    got = Store(str(d)).read_dense(str(p), name)
    assert (got is not None) == native


def test_equals_sign_in_the_file_name_is_not_a_partition(tmp_path, native_on):
    p = tmp_path / "e=5.parquet"
    pq.write_table(pa.table({"e": _dense_col(np.ones((3, 4), np.float32), "fixed")}), str(p))
    assert Store(str(tmp_path)).read_dense(str(p), "e") is not None


# --- native DOWNLOAD of pyarrow-decoded columns (NOVA_BF_RUST_FETCH_COLUMNS) -------


@pytest.fixture
def fetch_on(monkeypatch):
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_COLUMNS", "1")
    # Fill unfetched bytes with garbage: any read outside the fetched ranges
    # then breaks equality (or decoding) instead of silently reading zeros.
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_CANARY", "1")
    # Small test files would otherwise arrive whole in the speculative tail
    # read; shrink it and stop coalescing so the projected ranges are what
    # actually gets exercised (gaps between them stay canary garbage).
    monkeypatch.setattr(nio, "_FETCH_TAIL", 64)
    monkeypatch.setattr(nio, "_FETCH_COALESCE", 0)
    monkeypatch.setattr(nio, "_FETCH_PAD", 0)


def _mixed_table(n, rng):
    sparse = pa.array(
        [{"indices": [int(i) for i in rng.choice(50, 3, replace=False)],
          "values": [float(x) for x in rng.random(3)]} for _ in range(n)],
        pa.struct([("indices", pa.list_(pa.uint32())), ("values", pa.list_(pa.float32()))]),
    )
    return pa.table({
        "id": pa.array([f"doc-{i}" for i in range(n)]),
        "text": pa.array([" ".join(rng.choice(["alpha", "beta", "gamma", "δέλτα"], 5)) for _ in range(n)]),
        "dense_embedding": _dense_col(rng.standard_normal((n, 6)).astype(np.float16)),
        "sparse_embedding": sparse,
        "score": pa.array(rng.random(n)),
        "lang": pa.array(rng.choice(["en", "de"], n)).dictionary_encode(),
        "tags": pa.array([["a", "b"][: i % 3] for i in range(n)], pa.list_(pa.string())),
        "kv": pa.array([[("k", i)] for i in range(n)], pa.map_(pa.string(), pa.int64())),
        "maybe": pa.array([None if i % 5 == 0 else i for i in range(n)], pa.int32()),
    })


WRITE_OPTS = [
    {},
    {"compression": "zstd", "row_group_size": 17},
    {"compression": "gzip", "use_dictionary": False, "data_page_version": "2.0"},
    {"compression": "lz4", "data_page_size": 128, "write_page_index": True},
    {"compression": "snappy", "write_page_checksum": True, "row_group_size": 5},
    {"compression": "brotli", "column_encoding": {"score": "BYTE_STREAM_SPLIT"}, "use_dictionary": ["id"]},
    {"store_schema": False},
]


@pytest.mark.parametrize("opts", WRITE_OPTS, ids=[str(i) for i in range(len(WRITE_OPTS))])
@pytest.mark.parametrize("cols", [
    ["id"], ["text", "sparse_embedding"], ["kv", "tags", "maybe", "lang"],
    ["id", "text", "sparse_embedding", "score", "lang", "tags", "kv", "maybe", "dense_embedding"],
])
def test_fetched_columns_equal_pyarrow_path_read(tmp_path, fetch_on, opts, cols):
    rng = np.random.default_rng(7)
    p = tmp_path / "f.parquet"
    pq.write_table(_mixed_table(60, rng), str(p), **opts)
    store = Store(str(tmp_path))
    ref = store.read_columns(str(p), cols)
    got = store.read_columns_fetched(str(p), cols)
    assert got is not None
    assert got[0].equals(ref) and got[0].schema.equals(ref.schema, check_metadata=True)


def test_fetch_downloads_only_the_requested_columns(tmp_path, fetch_on, monkeypatch):
    rng = np.random.default_rng(1)
    t = _mixed_table(3000, rng)
    p = tmp_path / "f.parquet"
    pq.write_table(t, str(p), row_group_size=1000)
    client = nio._native_client(None)
    fetched_bytes = []
    real = type(client).read_ranges_into

    class Spy:
        def head(self, url):
            return client.head(url)

        def read_ranges_into(self, url, dest, ranges, if_match=None):
            fetched_bytes.append(sum(r[1] for r in ranges))
            return client.read_ranges_into(url, dest, ranges, if_match=if_match)

    monkeypatch.setattr(nio, "_native_client", lambda region, s3=None: Spy())
    monkeypatch.setattr(nio, "_FETCH_TAIL", 8192)  # tail smaller than the file
    monkeypatch.setattr(nio, "_FETCH_COALESCE", 0)
    got = Store(str(tmp_path)).read_columns_fetched(str(p), ["id"])
    assert got is not None and got[0].equals(pq.read_table(str(p), columns=["id"]))
    total = os.path.getsize(p)
    id_bytes = sum(pq.read_metadata(str(p)).row_group(i).column(0).total_compressed_size
                   for i in range(3))
    assert sum(fetched_bytes) < id_bytes + 8192 + 3 * nio._FETCH_PAD + 4096
    assert sum(fetched_bytes) < total / 2


def test_fetch_falls_back_when_pinned_version_is_gone(tmp_path, fetch_on):
    p = tmp_path / "f.parquet"
    pq.write_table(_mixed_table(10, np.random.default_rng(0)), str(p))
    assert Store(str(tmp_path)).read_columns_fetched(str(p), ["id"], etag="\"not-it\"") is None


@pytest.mark.parametrize("dense_flag", [False, True])
@pytest.mark.parametrize("which", list(SEARCHES))
def test_run_outputs_identical_with_native_fetch(tmp_path, monkeypatch, which, dense_flag):
    cdir, qpath = _corpus(tmp_path, np.float16)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "0")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_COLUMNS", "0")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_SPARSE", "0")
    off = _run(cdir, qpath, tmp_path / "off", SEARCHES[which])
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_COLUMNS", "1")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_CANARY", "1")
    monkeypatch.setattr(nio, "_FETCH_TAIL", 64)
    monkeypatch.setattr(nio, "_FETCH_COALESCE", 0)
    if dense_flag:
        monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "1")
    calls = []
    real = Store.read_columns_fetched

    def spy(self, *a, **k):
        r = real(self, *a, **k)
        calls.append(r is not None)
        return r

    monkeypatch.setattr(Store, "read_columns_fetched", spy)
    on = _run(cdir, qpath, tmp_path / "on", SEARCHES[which])
    assert off and off == on
    assert calls and all(calls), calls


@pytest.mark.parametrize("dense_flag", [False, True])
def test_id_pass_uses_native_fetch_and_outputs_match(tmp_path, monkeypatch, dense_flag):
    """tiebreak='id': the startup id pass reads the id column through the
    native download (one call per corpus file) and nothing changes."""
    cdir, qpath = _corpus(tmp_path, np.float32)
    n_files = len(list(cdir.glob("*.parquet")))
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "0")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_COLUMNS", "0")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_SPARSE", "0")
    off = _run(cdir, qpath, tmp_path / "off", SEARCHES["dense_filtered"], tiebreak="id")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_COLUMNS", "1")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_CANARY", "1")
    monkeypatch.setattr(nio, "_FETCH_TAIL", 64)
    monkeypatch.setattr(nio, "_FETCH_COALESCE", 0)
    if dense_flag:
        monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "1")
    id_calls = []
    real = Store.read_columns_fetched

    def spy(self, read_path, columns, *a, **k):
        r = real(self, read_path, columns, *a, **k)
        if list(columns) == ["sid"]:
            id_calls.append(r is not None)
        return r

    monkeypatch.setattr(Store, "read_columns_fetched", spy)
    on = _run(cdir, qpath, tmp_path / "on", SEARCHES["dense_filtered"], tiebreak="id")
    assert off and off == on
    assert len(id_calls) == n_files and all(id_calls), id_calls


def test_id_pass_falls_back_to_pyarrow_when_fetch_declines(tmp_path, monkeypatch):
    cdir, qpath = _corpus(tmp_path, np.float32)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "0")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_COLUMNS", "0")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_SPARSE", "0")
    off = _run(cdir, qpath, tmp_path / "off", SEARCHES["dense_only"], tiebreak="id")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_COLUMNS", "1")
    monkeypatch.setattr(Store, "read_columns_fetched", lambda self, *a, **k: None)
    on = _run(cdir, qpath, tmp_path / "on", SEARCHES["dense_only"], tiebreak="id")
    assert off and off == on


def test_fetch_declines_files_with_duplicate_top_level_names(tmp_path, fetch_on):
    """Duplicate top-level names (even unread ones): the fetch must defer, so
    pass/fail stays whatever the pyarrow path does. pyarrow's dataset layer
    refused such files up to pyarrow 25 and reads the requested column from
    26 on; either is fine as long as the native path never reads the file
    itself (and, when pyarrow does read it, the answer is the right one)."""
    p = tmp_path / "dup.parquet"
    t = pa.Table.from_arrays([pa.array(["a", "b"]), pa.array([1, 2]), pa.array([3, 4])],
                             names=["id", "x", "x"])
    pq.write_table(t, str(p))
    store = Store(str(tmp_path))
    try:
        got = store.read_columns(str(p), ["id"])
    except Exception:  # noqa: BLE001 - pyarrow <= 25 refuses the file
        got = None
    if got is not None:
        assert got.column_names == ["id"] and got["id"].to_pylist() == ["a", "b"]
    assert store.read_columns_fetched(str(p), ["id"]) is None


def test_missing_column_defers_without_downloading_the_file(tmp_path, fetch_on, monkeypatch):
    p = tmp_path / "f.parquet"
    pq.write_table(_mixed_table(2000, np.random.default_rng(3)), str(p), row_group_size=500)
    client = nio._native_client(None)
    fetched = []

    class Spy:
        def head(self, url):
            return client.head(url)

        def read_ranges_into(self, url, dest, ranges, if_match=None):
            fetched.append(sum(r[1] for r in ranges))
            return client.read_ranges_into(url, dest, ranges, if_match=if_match)

    monkeypatch.setattr(nio, "_native_client", lambda region, s3=None: Spy())
    assert Store(str(tmp_path)).read_columns_fetched(str(p), ["nope"]) is None
    footer = pq.read_metadata(str(p)).serialized_size
    assert sum(fetched) <= 64 + footer + 8  # tail + footer only, never the file
    assert sum(fetched) < os.path.getsize(p) / 4


def test_a_short_range_fails_loudly_instead_of_reading_stale_memory(tmp_path, monkeypatch):
    """No canary here (production): unfetched bytes must still never decode
    as data -- e.g. a previous file's bytes left in recycled heap memory."""
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_COLUMNS", "1")
    monkeypatch.setattr(nio, "_FETCH_TAIL", 64)
    monkeypatch.setattr(nio, "_FETCH_COALESCE", 0)
    rng = np.random.default_rng(5)
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    ids = lambda pfx: pa.array([f"{pfx}{i:07d}" for i in range(20000)])  # noqa: E731
    pq.write_table(pa.table({"id": ids("A"), "x": pa.array(rng.random(20000))}), str(a))
    pq.write_table(pa.table({"id": ids("B"), "x": pa.array(rng.random(20000))}), str(b))
    store = Store(str(tmp_path))
    assert store.read_columns_fetched(str(a), ["id"]) is not None   # leaves A's bytes behind
    real = nio._column_ranges
    monkeypatch.setattr(nio, "_column_ranges",
                        lambda *a, **k: (lambda r: r[:-1] if r else r)(real(*a, **k)))  # drop one range
    got = store.read_columns_fetched(str(b), ["id"])
    assert got is None or got[0].column("id")[0].as_py().startswith("B")


def test_narrow_fetch_keeps_only_fetched_pages_resident(tmp_path, monkeypatch):
    """A narrow read of a big file must not keep the file resident: no 2 MiB
    huge pages faulted in by a few KB of writes, and the image's pages are
    returned once pyarrow has decoded (only the keepalive object remains)."""
    import gc

    monkeypatch.setenv("NOVA_BF_RUST_FETCH_COLUMNS", "1")
    n, dim = 24000, 256
    rng = np.random.default_rng(0)
    vec = pa.FixedSizeListArray.from_arrays(pa.array(rng.standard_normal(n * dim).astype(np.float32)), dim)
    p = tmp_path / "big.parquet"
    pq.write_table(pa.table({"id": pa.array([f"d{i}" for i in range(n)]), "vec": vec}), str(p),
                   row_group_size=500, compression="none")
    del vec
    gc.collect()

    def rss_mb():
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024

    store = Store(str(tmp_path))
    store.read_columns_fetched(str(p), ["id"])   # warm the client / imports
    nio._FETCH_KEEPALIVE.clear()
    gc.collect()
    before = rss_mb()
    got = store.read_columns_fetched(str(p), ["id"])
    grew = rss_mb() - before
    assert got is not None and got[0].equals(pq.read_table(str(p), columns=["id"]))
    assert os.path.getsize(p) > 20 * 1024 * 1024
    assert grew < 8, f"narrow fetch of a {os.path.getsize(p) >> 20} MiB file kept {grew:.0f} MiB resident"


# ---- staging pool cap (params.rust_fetch_staging_mib) and runtime threads
# (params.rust_fetch_threads)


def _row_group_file(tmp_path, row_group_size=70):
    """By default five row groups of unequal size (70 x4 + 20 rows), so the
    largest chunk is not every chunk."""
    v = np.random.default_rng(8).standard_normal((300, 10)).astype(np.float32)
    p = tmp_path / f"rg{row_group_size}.parquet"
    pq.write_table(pa.table({"dense_embedding": _dense_col(v)}), str(p),
                   compression="none", row_group_size=row_group_size)
    md = pq.read_metadata(str(p))
    biggest = max(md.row_group(g).column(0).total_compressed_size
                  for g in range(md.num_row_groups))
    return p, biggest


def _read(tmp_path, p):
    got = Store(str(tmp_path)).read_dense(str(p), "dense_embedding")
    assert got.tobytes() == _pyarrow_ref(str(p), "dense_embedding").tobytes()
    return nio._native_client(None)


@pytest.fixture
def client_spy(monkeypatch):
    """Records the keyword arguments of every rust_fetch.Client nova-bf makes;
    a fresh client cache so each test builds its own."""
    made = []
    real = rust_fetch.Client

    def spy(**kw):
        made.append(kw)
        return real(**kw)

    monkeypatch.setattr(rust_fetch, "Client", spy)
    monkeypatch.setitem(nio._NATIVE, "clients", {})
    return made


def test_plan_max_chunk_bytes_is_the_largest_column_chunk(tmp_path, fresh_rust_fetch_cfg):
    p, biggest = _row_group_file(tmp_path)
    plan = rust_fetch.Client().dense_plan(str(p), "dense_embedding", None)
    assert plan.num_row_groups == pq.read_metadata(str(p)).num_row_groups == 5
    assert plan.max_chunk_bytes == biggest
    assert plan.max_chunk_bytes < plan.column_bytes


def test_auto_staging_cap_is_io_workers_times_the_largest_chunk(tmp_path, fresh_rust_fetch_cfg,
                                                                client_spy, monkeypatch):
    """the largest chunk times the chunks that can hold a buffer at once: io_workers x
    min(chunks in flight, chunks in the plan) downloading, the backlog's worth waiting
    and decode_threads decoding, but never more than every reader's whole file"""
    one, one_chunk = _row_group_file(tmp_path, row_group_size=300)   # one row group
    p, biggest = _row_group_file(tmp_path)                           # five
    nio.configure_rust_fetch(io_workers=3)
    c = _read(tmp_path, one)
    # created empty, raised from the plan before the read
    assert client_spy[-1]["staging_pool_bytes"] == 0
    assert c.staging_pool_bytes == 3 * one_chunk
    # five chunks, 8 in flight by default: all five
    assert 15 * biggest > 3 * one_chunk
    c = _read(tmp_path, p)
    assert c.staging_pool_bytes == 3 * 5 * biggest
    n, held = c.staging_retained()
    assert n >= 1 and 0 < held <= 15 * biggest
    assert nio.rust_fetch_settings()["staging_mib"] == "auto"
    # fewer in flight than chunks: that many per reader downloading, plus the backlog
    # (or one chunk, if larger) waiting and one chunk per decode thread (a fresh client,
    # the cap only rises)
    monkeypatch.setitem(nio._NATIVE, "clients", {})
    nio.configure_rust_fetch(io_workers=3, chunks=2, decode_threads=1)
    # (these chunks are tiny: a backlog under one of them, so it holds one chunk)
    backlog_mib = nio._backlog_mib
    monkeypatch.setattr(nio, "_backlog_mib", lambda: 0)
    assert _read(tmp_path, p).staging_pool_bytes == 3 * 2 * biggest + biggest + 1 * biggest
    # a backlog of many chunks: capped at every reader's whole file
    monkeypatch.setattr(nio, "_backlog_mib", backlog_mib)
    monkeypatch.setitem(nio._NATIVE, "clients", {})
    nio.configure_rust_fetch(io_workers=3, chunks=2, decode_threads=1, backlog_mib=1)
    assert 3 * 2 * biggest + (1 << 20) + biggest > 15 * biggest
    assert _read(tmp_path, p).staging_pool_bytes == 15 * biggest


def test_explicit_staging_cap_overrides_auto(tmp_path, fresh_rust_fetch_cfg, client_spy,
                                             monkeypatch):
    p, _ = _row_group_file(tmp_path)
    nio.configure_rust_fetch(staging_mib=5, io_workers=3)
    c = _read(tmp_path, p)
    assert client_spy[-1]["staging_pool_bytes"] == 5 << 20 and c.staging_pool_bytes == 5 << 20
    assert nio.rust_fetch_settings()["staging_mib"] == 5
    # zero keeps no buffer; the env var overrides the config
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_STAGING_MIB", "0")
    c = _read(tmp_path, p)
    assert c.staging_pool_bytes == 0 and c.staging_retained() == (0, 0)
    assert nio.rust_fetch_settings()["staging_mib"] == 0
    # a bad env value is ignored with a warning: the config's value stays
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_STAGING_MIB", "-1")
    assert nio._staging_mib() == 5


def test_no_configured_run_keeps_rust_fetchs_default_cap(tmp_path, fresh_rust_fetch_cfg,
                                                          client_spy):
    p, _ = _row_group_file(tmp_path)
    c = _read(tmp_path, p)
    assert "staging_pool_bytes" not in client_spy[-1]
    assert c.staging_pool_bytes == rust_fetch.Client().staging_pool_bytes


def test_client_threads_auto_config_and_env(tmp_path, fresh_rust_fetch_cfg, client_spy,
                                            monkeypatch):
    p, _ = _row_group_file(tmp_path)
    monkeypatch.setattr(nio, "_usable_cpus", lambda: 64)
    _read(tmp_path, p)
    assert client_spy[-1]["threads"] == nio._NATIVE_THREADS_MAX == 16
    monkeypatch.setattr(nio, "_usable_cpus", lambda: 4)
    _read(tmp_path, p)
    assert client_spy[-1]["threads"] == 4
    nio.configure_rust_fetch(threads=3)
    _read(tmp_path, p)
    assert client_spy[-1]["threads"] == 3 and nio.rust_fetch_settings()["threads"] == 3
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_THREADS", "5")
    _read(tmp_path, p)
    assert client_spy[-1]["threads"] == 5 and nio.rust_fetch_settings()["threads"] == 5


def test_params_reach_the_reader_and_outputs_do_not_change(tmp_path, fresh_rust_fetch_cfg,
                                                           client_spy):
    """run_compute passes rust_fetch_staging_mib / rust_fetch_threads and its io_workers;
    a run keeping no staging buffers writes the same files as the auto cap"""
    cdir, qpath = _corpus(tmp_path, np.float32)
    auto = _run(cdir, qpath, tmp_path / "auto", SEARCHES["dense_only"], rust_fetch_threads=3)
    assert nio._NATIVE_READERS["io_workers"] == 2
    assert client_spy and all(kw["threads"] == 3 and kw["staging_pool_bytes"] == 0
                              for kw in client_spy)
    zero = _run(cdir, qpath, tmp_path / "zero", SEARCHES["dense_only"], rust_fetch_staging_mib=0)
    assert auto and auto == zero


def test_client_decode_settings_auto_config_and_env(tmp_path, fresh_rust_fetch_cfg, client_spy,
                                                    monkeypatch):
    """decode threads: usable CPUs minus the tokio workers, at least half the CPUs;
    params and then env override it (and the backlog) and reach the Client"""
    p, _ = _row_group_file(tmp_path)  # every _read checks the bytes against pyarrow
    monkeypatch.setattr(nio, "_usable_cpus", lambda: 32)
    c = _read(tmp_path, p)
    assert client_spy[-1]["decode_threads"] == 16 == c.decode_threads  # 32 - 16 workers
    assert client_spy[-1]["decode_backlog_bytes"] == 1024 << 20 == c.decode_backlog_bytes
    monkeypatch.setattr(nio, "_usable_cpus", lambda: 48)
    _read(tmp_path, p)
    assert client_spy[-1]["decode_threads"] == 32  # 48 - 16
    monkeypatch.setattr(nio, "_usable_cpus", lambda: 6)
    _read(tmp_path, p)
    assert client_spy[-1]["decode_threads"] == 3  # 6 - 6 workers, floored at half
    nio.configure_rust_fetch(decode_threads=1, backlog_mib=1)
    c = _read(tmp_path, p)
    assert (c.decode_threads, c.decode_backlog_bytes) == (1, 1 << 20)
    assert nio.rust_fetch_settings()["decode_threads"] == 1
    assert nio.rust_fetch_settings()["backlog_mib"] == 1
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DECODE_THREADS", "2")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_BACKLOG_MIB", "3")
    c = _read(tmp_path, p)
    assert (c.decode_threads, c.decode_backlog_bytes) == (2, 3 << 20)
    assert nio.rust_fetch_settings()["decode_threads"] == 2


@pytest.mark.parametrize("env,raw", [("DECODE_THREADS", "0"), ("DECODE_THREADS", "1025"),
                                     ("DECODE_THREADS", "many"), ("DECODE_THREADS", "-3"),
                                     ("BACKLOG_MIB", "0"), ("BACKLOG_MIB", "-1"),
                                     ("BACKLOG_MIB", "lots")])
def test_bad_decode_env_is_refused_at_configure_time(fresh_rust_fetch_cfg, monkeypatch, env, raw):
    """like a bad params value: refused when the run is configured, not at its first read,
    and before anything is applied (the previous run's settings stay)"""
    nio.configure_rust_fetch(io_workers=3, decode_threads=5, backlog_mib=7)
    before = (dict(nio._NATIVE_CFG), dict(nio._NATIVE_READERS))
    name = f"NOVA_BF_RUST_FETCH_{env}"
    monkeypatch.setenv(name, raw)
    with pytest.raises(ValueError, match=name):
        nio.configure_rust_fetch(io_workers=2, decode_threads=9, backlog_mib=11)
    assert (nio._NATIVE_CFG, nio._NATIVE_READERS) == before


def test_bad_decode_env_outside_a_configured_run_falls_back(fresh_rust_fetch_cfg, monkeypatch):
    """with no configure_rust_fetch call (fresh defaults, no io_workers), a bad value is
    ignored with a warning and never reaches a Client"""
    assert nio._NATIVE_READERS["io_workers"] is None
    monkeypatch.setitem(nio._NATIVE, "warned", set())
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DECODE_THREADS", "1025")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_BACKLOG_MIB", "0")
    got = nio.rust_fetch_settings()
    assert 1 <= got["decode_threads"] <= 1024 and got["backlog_mib"] == 1024
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DECODE_THREADS", "1024")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_BACKLOG_MIB", "3")
    nio.configure_rust_fetch(io_workers=2)
    got = nio.rust_fetch_settings()
    assert (got["decode_threads"], got["backlog_mib"]) == (1024, 3)


def test_decode_stats_count_the_reads(tmp_path, fresh_rust_fetch_cfg):
    """the process's client decode counters, summed (peaks: the largest); empty before
    any client exists"""
    monkeypatch_clients = dict(nio._NATIVE["clients"])
    nio._NATIVE["clients"].clear()
    try:
        assert nio.rust_fetch_decode_stats() == {}
        p, _ = _row_group_file(tmp_path)
        c = _read(tmp_path, p)
        st = nio.rust_fetch_decode_stats()
        assert st == c.decode_stats()
        pages = st["pages_in_place"] + st["pages_via_scratch"] + st["pages_uncompressed"]
        assert pages >= pq.read_metadata(str(p)).num_row_groups
        assert st["peak_decodes"] >= 1
        assert st["dict_pages"] <= pages
    finally:
        nio._NATIVE["clients"].clear()
        nio._NATIVE["clients"].update(monkeypatch_clients)


@pytest.mark.parametrize("kw", [{"rust_fetch_staging_mib": -1}, {"rust_fetch_threads": 0},
                                {"rust_fetch_threads": 1025}, {"rust_fetch_staging_mib": "8"},
                                {"rust_fetch_decode_threads": 0}, {"rust_fetch_decode_threads": 1025},
                                {"rust_fetch_backlog_mib": 0}])
def test_bad_staging_and_thread_params_are_refused(kw):
    with pytest.raises(ValueError):
        ParamsConfig(**kw)
    assert ParamsConfig(rust_fetch_staging_mib=0).rust_fetch_staging_mib == 0
    assert ParamsConfig().rust_fetch_staging_mib is None and ParamsConfig().rust_fetch_threads is None


def test_explicit_zero_never_reuses_an_auto_client(tmp_path, fresh_rust_fetch_cfg, client_spy):
    """an auto client's cap grows as it reads, so an explicit-cap run (0 included) in the
    same process gets a client of its own, and keeps no buffers"""
    p, biggest = _row_group_file(tmp_path)
    nio.configure_rust_fetch(io_workers=3)
    auto = _read(tmp_path, p)
    assert auto.staging_pool_bytes == 15 * biggest
    nio.configure_rust_fetch(io_workers=3, staging_mib=0)
    zero = _read(tmp_path, p)
    assert zero is not auto and zero.staging_pool_bytes == 0 and zero.staging_retained() == (0, 0)
    nio.configure_rust_fetch(io_workers=3)
    assert _read(tmp_path, p) is auto


def test_run_compute_sizes_the_auto_cap_by_its_io_workers_argument(tmp_path, fresh_rust_fetch_cfg):
    """the io_workers argument (the CLI override) wins over params.io_workers, as in the scan"""
    cdir, qpath = _corpus(tmp_path, np.float32)
    out = tmp_path / "o"
    out.mkdir()
    run_compute(BruteForceConfig(
        corpus=CorpusConfig(path=str(cdir), id_column="sid"),
        queries=QueriesConfig(path=str(qpath), id_column="qid", payload_fields=["want"]),
        output=OutputConfig(path=str(out)),
        params=ParamsConfig(io_workers=2, dense_batch_size=16),
        searches=SEARCHES["dense_only"],
    ), io_workers=5)
    assert nio._NATIVE_READERS["io_workers"] == 5
    # the manifest records the decode counters next to the resolved settings
    doc = json.loads(next(out.glob("*manifest*.json")).read_text())
    rf = doc["params"]["rust_fetch"]
    assert rf["decode_threads"] >= 1 and rf["decode_stats"]["peak_decodes"] >= 1
    assert sum(rf["decode_stats"][k] for k in
               ("pages_in_place", "pages_via_scratch", "pages_uncompressed")) > 0


# --- the columns' fetch beside the dense read (params.rust_fetch_overlap) ----


class _ClientProxy:
    """The process's rust_fetch Client with hooks around `read_dense_into`
    (`before(plan)` / `after(plan)`); everything else passes through."""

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


def _hook_client(monkeypatch, **hooks):
    real = nio._native_client

    def get(region, s3=None):
        c = real(region, s3)
        return None if c is None else _ClientProxy(c, **hooks)

    monkeypatch.setattr(nio, "_native_client", get)


def _spy_columns(monkeypatch, before=None, log=None):
    """Store.read_columns_fetched with `before(read_path)` run first and each
    call's (read_path, thread name, result is None) appended to `log`."""
    import threading

    real = Store.read_columns_fetched

    def spy(self, read_path, columns, etag=None, on_landed=None):
        if before:
            before(read_path)
        r = real(self, read_path, columns, etag=etag, on_landed=on_landed)
        if log is not None:
            log.append((read_path, threading.current_thread().name, r is None))
        return r

    monkeypatch.setattr(Store, "read_columns_fetched", spy)


@pytest.mark.parametrize("np_type", [np.float32, np.float16])
@pytest.mark.parametrize("which", ["dense_filtered", "dense_only"])
@pytest.mark.parametrize("id_column", ["sid", None])
def test_overlap_outputs_identical_to_serial_and_pyarrow(tmp_path, monkeypatch, np_type, which,
                                                         id_column):
    cdir, qpath = _corpus(tmp_path, np_type)
    log = []
    _spy_columns(monkeypatch, log=log)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "0")
    ref = _run(cdir, qpath, tmp_path / "pyarrow", SEARCHES[which], id_column)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "1")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_OVERLAP", "0")
    log.clear()
    serial = _run(cdir, qpath, tmp_path / "serial", SEARCHES[which], id_column)
    assert all(not t.startswith("bf-read-cols") for _, t, _ in log)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_OVERLAP", "1")
    log.clear()
    overlap = _run(cdir, qpath, tmp_path / "overlap", SEARCHES[which], id_column)
    if which == "dense_filtered" or id_column:
        # every file's columns came from the background fetch, natively
        assert len(log) == 4 and all(t == "bf-read-cols" and not none for _, t, none in log)
    assert ref and ref == serial == overlap


def test_columns_fetch_runs_beside_the_dense_read(tmp_path, monkeypatch):
    """Each file's dense chunk download waits until that file's columns have
    been fully fetched and decoded: it can only finish if the two overlap."""
    import threading

    cdir, qpath = _corpus(tmp_path, np.float32)
    done: dict = {}
    lock = threading.Lock()

    def event(path):
        with lock:
            return done.setdefault(os.path.realpath(path), threading.Event())

    def before_dense(plan):
        assert event(plan.url).wait(30), "the columns were not fetched beside the dense read"

    _hook_client(monkeypatch, before=before_dense)
    real = Store.read_columns_fetched

    def cols(self, read_path, columns, etag=None, on_landed=None):
        r = real(self, read_path, columns, etag=etag, on_landed=on_landed)
        assert r is not None and r[1] == etag  # pinned to the dense read's version
        event(read_path).set()
        return r

    monkeypatch.setattr(Store, "read_columns_fetched", cols)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "1")
    got = _run(cdir, qpath, tmp_path / "on", SEARCHES["dense_filtered"])
    monkeypatch.setattr(Store, "read_columns_fetched", real)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "0")
    assert got == _run(cdir, qpath, tmp_path / "off", SEARCHES["dense_filtered"])


def test_overlapped_columns_refuse_a_file_rewritten_after_the_dense_plan(tmp_path, monkeypatch):
    """The background fetch is pinned to the dense read's ETag: a file
    rewritten after the dense read finished, before the columns' HEAD, is
    refused there and the whole file is re-read, never paired across versions."""
    import threading

    cdir, qpath = _corpus(tmp_path, np.float32)
    files = sorted(cdir.glob("*.parquet"))
    target = files[0]
    t = pq.read_table(str(target))
    vb = np.random.default_rng(123).standard_normal((len(t), 12)).astype(np.float32)
    tb = t.set_column(t.schema.get_field_index("dense_embedding"), "dense_embedding",
                      _dense_col(vb))
    ec = tmp_path / "expect" / "c"
    ec.mkdir(parents=True)
    for p in files:
        pq.write_table(tb if p == target else pq.read_table(str(p)), str(ec / p.name),
                       row_group_size=16)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "0")
    expected = _run(ec, qpath, tmp_path / "off", SEARCHES["dense_filtered"])

    dense_done = threading.Event()
    _hook_client(monkeypatch, after=lambda plan: plan.url.endswith(target.name)
                 and dense_done.set())

    def rewrite_first(read_path):
        if read_path.endswith(target.name):
            assert dense_done.wait(30)
            pq.write_table(tb, str(target), row_group_size=16)

    log = []
    _spy_columns(monkeypatch, before=rewrite_first, log=log)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "1")
    got = _run(cdir, qpath, tmp_path / "on", SEARCHES["dense_filtered"])
    assert [none for p, _, none in log if p.endswith(target.name)] == [True]  # refused
    assert got == expected


@pytest.mark.parametrize("overlap", ["0", "1"])
@pytest.mark.parametrize("half", ["dense", "columns"])
def test_error_in_either_half_is_raised_as_when_serial(tmp_path, monkeypatch, overlap, half):
    import threading

    cdir, qpath = _corpus(tmp_path, np.float32)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "1")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_OVERLAP", overlap)

    def boom(what):
        def f(x):
            if str(x).endswith("f2.parquet"):
                raise RuntimeError(f"boom in the {what} read")
        return f

    # the threads that fetched f2's columns
    f2_threads = []

    def note(read_path):
        if read_path.endswith("f2.parquet"):
            f2_threads.append(threading.current_thread())

    if half == "dense":
        _hook_client(monkeypatch, before=lambda plan: boom("dense")(plan.url))
        _spy_columns(monkeypatch, before=note)
    else:
        _spy_columns(monkeypatch, before=lambda p: (note(p), boom("columns")(p)))
    with pytest.raises(RuntimeError, match=f"boom in the {half} read"):
        _run(cdir, qpath, tmp_path / "o", SEARCHES["dense_filtered"])
    # the failed file's column fetch did not outlive its read (the other
    # reader may still be busy with another file)
    if overlap == "0":
        # serial: the columns are read on the reader thread, after a dense read
        # that succeeded
        assert [t.name for t in f2_threads] == ([] if half == "dense" else ["bf-read"])
    else:
        assert len(f2_threads) == 1 and f2_threads[0].name == "bf-read-cols"
        assert not f2_threads[0].is_alive()


def test_both_halves_failing_raise_the_dense_error(tmp_path, monkeypatch):
    cdir, qpath = _corpus(tmp_path, np.float32)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "1")

    def dense(plan):
        raise RuntimeError("boom in the dense read")

    def cols(read_path):
        raise RuntimeError("boom in the columns read")

    _hook_client(monkeypatch, before=dense)
    _spy_columns(monkeypatch, before=cols)
    with pytest.raises(RuntimeError, match="boom in the dense read"):
        _run(cdir, qpath, tmp_path / "o", SEARCHES["dense_filtered"])


def test_dense_fallback_after_the_columns_started_reads_with_pyarrow(tmp_path, monkeypatch):
    """A dense read that declines after `on_pinned` (here a corrupt-chunk
    refusal) drops the overlapped columns and reads the file as before."""
    cdir, qpath = _corpus(tmp_path, np.float32)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "0")
    ref = _run(cdir, qpath, tmp_path / "off", SEARCHES["dense_filtered"])

    def refuse(plan):
        if plan.url.endswith("f2.parquet"):
            raise rust_fetch.CorruptParquet("simulated corrupt chunk")

    log = []
    _hook_client(monkeypatch, before=refuse)
    _spy_columns(monkeypatch, log=log)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "1")
    got = _run(cdir, qpath, tmp_path / "on", SEARCHES["dense_filtered"])
    assert got == ref
    # f2: the discarded background fetch, then the fallback's own (all columns)
    assert [t for p, t, _ in log if p.endswith("f2.parquet")] == ["bf-read-cols", "bf-read"]
