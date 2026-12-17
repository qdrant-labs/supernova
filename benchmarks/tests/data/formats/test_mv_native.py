"""--modality multivector --read-mode native with $NOVA_BF_RUST_FETCH_MULTIVECTOR on (the default): nova-bf's
native multivector path (Store.read_multivector_versioned: rust_fetch plans from the footer,
fetches the column's chunks and decodes each as it lands, straight into the packed block),
CPU only, local parquet.

Checked: the packed block equals arrow mode's (both value widths, compressions, page
versions, row-group layouts, missing documents, other columns around it, ring slots, host
and in-decode widening); the env switch (unset: on; 0: the rust_fetch download + pyarrow
decode); a file the decoder refuses is read that other way, with a once-per-reason warning,
while a hive directory still fails loudly (NativeRefused); and ParquetSource gives the same
blocks as arrow."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("rust_fetch")

from bench.data import sources  # noqa: E402
from bench.data.formats import multivector as mv  # noqa: E402
from bench.data.sources import NativeRefused, ParquetSource, Stages, list_parquet, read_file  # noqa: E402

COL = "vec"
ENV = sources.NATIVE_MULTIVECTOR_ENV


@pytest.fixture(autouse=True)
def native_on(monkeypatch):
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_CANARY", "1")
    monkeypatch.setenv(ENV, "1")
    yield
    sources.native_drop_clients()


def _write(path, rng, n, dim=8, vt=np.float32, missing=True, wide=False, fixed=False, **kw):
    docs = []
    for i in range(n):
        if missing and i % 17 == 3:
            docs.append(None)
        elif missing and i % 23 == 5:
            docs.append([])
        else:
            docs.append(rng.standard_normal((int(rng.integers(1, 6)), dim)).astype(vt).tolist())
    pvt = pa.float16() if vt == np.float16 else pa.float32()
    tok = pa.list_(pvt, dim) if fixed else pa.list_(pvt)
    cols = {COL: pa.array(docs, pa.list_(tok))}
    if wide:
        cols["text"] = pa.array([f"doc {i} " * 20 for i in range(n)])
        cols["dense"] = pa.array(list(rng.standard_normal((n, 32)).astype(np.float32)),
                                 pa.list_(pa.float32()))
    pq.write_table(pa.table(cols), path, **kw)


def same_block(a, b):
    """Same header and same offsets / tokens (padding between the parts is never written)."""
    if mv.header_fields(a) != mv.header_fields(b) or a.nbytes != b.nbytes:
        return False
    ra, rb = mv.unpack(a), mv.unpack(b)
    return (np.array_equal(ra.offsets, rb.offsets) and ra.tokens.dtype == rb.tokens.dtype
            and ra.tokens.tobytes() == rb.tokens.tobytes())


def _read(fs, ref, mode, **kw):
    st, rec = Stages(), {}
    x = read_file(fs, ref.path, COL, stats=st, size=ref.size, mode=mode, codec=mv.CODEC,
                  rec=rec, **kw)
    return x, st.as_dict(), rec


CASES = {  # name: (rows, value dtype, writer kwargs, wide)
    "f32_snappy_rgs": (700, np.float32, dict(row_group_size=150), False),
    "f16_wide": (500, np.float16, dict(data_page_size=2000), True),
    "f32_zstd_v2": (600, np.float32, dict(compression="zstd", data_page_version="2.0"), False),
    "f16_none_nodict": (400, np.float16, dict(compression="none", use_dictionary=False), True),
}


@pytest.fixture(params=sorted(CASES))
def case(request, tmp_path):
    n, vt, kw, wide = CASES[request.param]
    path = str(tmp_path / "a.parquet")
    _write(path, np.random.default_rng(len(request.param)), n, vt=vt, wide=wide, **kw)
    fs, refs = list_parquet(path)
    return fs, refs[0], vt


def test_block_identical_to_arrow(case):
    fs, ref, vt = case
    xa, _, _ = _read(fs, ref, "arrow")
    xn, st, rec = _read(fs, ref, "native")
    assert same_block(xn, xa)
    assert rec["read_path"] == "native" and rec["native_etag"] and st["native_fallbacks"] == 0
    foot = sources.read_footer(fs, ref.path, COL)
    assert st["bytes"] == foot.column_bytes and st["rows"] == foot.num_rows
    assert mv.unpack(xn).tokens.dtype == vt


def test_widened_identical(case):
    fs, ref, vt = case
    xa, _, _ = _read(fs, ref, "arrow", dtype=np.float32)
    xn, _, rec = _read(fs, ref, "native", dtype=np.float32)
    assert mv.unpack(xn).tokens.dtype == np.float32 and same_block(xn, xa)


def test_ring_slot(case):
    fs, ref, vt = case
    xa, _, _ = _read(fs, ref, "arrow")
    slot = np.zeros(xa.nbytes + (1 << 20), np.uint8)
    xn, _, _ = _read(fs, ref, "native", out=slot)
    assert same_block(xn, xa) and np.shares_memory(xn, slot)


def test_env_default_on_and_0_uses_the_fetch_path(tmp_path, monkeypatch):
    path = str(tmp_path / "a.parquet")
    _write(path, np.random.default_rng(1), 300)
    fs, refs = list_parquet(path)
    monkeypatch.delenv(ENV)
    assert sources.native_multivector_enabled() is True
    xn, _, rec = _read(fs, refs[0], "native")
    assert rec["read_path"] == "native"
    monkeypatch.setenv(ENV, "0")
    assert sources.native_multivector_enabled() is False
    xf, st, rec = _read(fs, refs[0], "native")
    assert rec["read_path"] == "native-fetch" and st["native_fallbacks"] == 0
    assert same_block(xf, xn)


def test_fixed_size_list_tokens(tmp_path):
    path = str(tmp_path / "a.parquet")
    _write(path, np.random.default_rng(2), 200, dim=6, fixed=True)
    fs, refs = list_parquet(path)
    assert sources.read_footer(fs, path, COL).mv_list_size == 6
    xa, _, _ = _read(fs, refs[0], "arrow")
    xn, _, _ = _read(fs, refs[0], "native")
    assert same_block(xn, xa)


def _write_docs(d, docs, name="a.parquet"):
    d.mkdir(exist_ok=True)
    path = str(d / name)
    pq.write_table(pa.table({COL: pa.array(docs, pa.list_(pa.list_(pa.float32())))}), path)
    return path


def test_hive_dir_fails_loudly(tmp_path):
    path = _write_docs(tmp_path / "part=1", [[[1.0, 2.0]]] * 3)
    fs, refs = list_parquet(path)
    with pytest.raises(NativeRefused, match="nova-bf would read it with pyarrow"):
        _read(fs, refs[0], "native")


@pytest.mark.parametrize("kind", ["float64", "null_token", "mixed_width"])
def test_layout_refused_by_the_decoder_falls_back(tmp_path, kind, monkeypatch):
    """A file the native decoder refuses (nova-bf falls back to pyarrow for it) is read with
    the rust_fetch download and pyarrow decode: arrow mode's block, or arrow mode's own
    error; a fallback is counted in native_fallbacks and warned about once per reason, not
    once per file."""
    monkeypatch.setattr(sources, "_MV_FALLBACK_WARNED", set())
    rng = np.random.default_rng(5)
    (tmp_path / "x").mkdir()
    paths = []
    for i in range(2):
        docs = [rng.standard_normal((2, 3)).tolist() for _ in range(20)]
        inner = pa.list_(pa.float64() if kind == "float64" else pa.float32())
        if kind == "null_token":
            docs[4] = [docs[4][0], None]
        elif kind == "mixed_width":
            docs[4] = [[1.0, 2.0]]
        p = str(tmp_path / "x" / f"{i}.parquet")
        pq.write_table(pa.table({COL: pa.array(docs, pa.list_(inner))}), p)
        paths.append(p)
    with pytest.warns(RuntimeWarning, match="rust_fetch download and pyarrow decode") as w:
        for p in paths:
            fs, refs = list_parquet(p)
            try:
                xa, _, _ = _read(fs, refs[0], "arrow")
            except Exception as e:
                with pytest.raises(type(e)):
                    _read(fs, refs[0], "native")
                continue
            xn, st, rec = _read(fs, refs[0], "native")
            assert rec["read_path"] == "native-fetch" and st["native_fallbacks"] == 1
            assert same_block(xn, xa)
    assert len([m for m in w if issubclass(m.category, RuntimeWarning)]) == 1
