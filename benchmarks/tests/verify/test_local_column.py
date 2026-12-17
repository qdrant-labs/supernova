"""local_column: a large single-row-group column read through a sparse local copy gives the
same values as reading the file in place; only that column's chunks and the footer are copied."""
import numpy as np
import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import pytest

from bench.verify import exact as X


def _mv_file(path, rows=40, groups=1, seed=0):
    rng = np.random.default_rng(seed)
    toks = [rng.standard_normal((int(rng.integers(1, 9)), 8)).astype(np.float32) for _ in range(rows)]
    mv = pa.array([t.tolist() for t in toks], pa.list_(pa.list_(pa.float32())))
    t = pa.table({"id": np.arange(rows), "text": [f"doc {i} " * 50 for i in range(rows)],
                  "dense": pa.array([rng.standard_normal(16).tolist() for _ in range(rows)],
                                    pa.list_(pa.float32())),
                  "mv": mv})
    pq.write_table(t, path, row_group_size=max(1, rows // groups), use_dictionary=["text"])
    return t


@pytest.mark.parametrize("groups", [1, 3])
@pytest.mark.parametrize("part", [7, 1 << 20])
def test_the_copy_reads_the_same_column(tmp_path, monkeypatch, groups, part):
    p = str(tmp_path / "f.parquet")
    t = _mv_file(p, groups=groups)
    monkeypatch.setattr(X, "COPY_PART_BYTES", part)    # 7 bytes: many parts, unaligned ends
    fs = pafs.LocalFileSystem()
    with X.local_column(p, fs, "mv", force=True) as (lp, lfs):
        assert lp != p
        got = pq.read_table(lp, filesystem=lfs, columns=["mv"]).column("mv")
        assert got.equals(t.column("mv"))
        # the other columns were not copied: their bytes are holes (zeros)
        md = pq.read_metadata(p)
        raw, cp = open(p, "rb").read(), open(lp, "rb").read()
        assert len(raw) == len(cp)
        for off, n in X._column_ranges(md, range(md.num_row_groups), "text"):
            assert cp[off:off + n] == b"\0" * n and raw[off:off + n] != b"\0" * n
    import os
    assert not os.path.exists(lp)                     # deleted on exit


def test_only_the_needed_row_groups_are_copied(tmp_path):
    p = str(tmp_path / "f.parquet")
    t = _mv_file(p, rows=30, groups=3)
    fs = pafs.LocalFileSystem()
    with X.local_column(p, fs, "mv", groups=[1], force=True) as (lp, lfs):
        pf = pq.ParquetFile(lp, filesystem=lfs)
        assert pf.read_row_group(1, columns=["mv"]).column(0).equals(
            pq.ParquetFile(p).read_row_group(1, columns=["mv"]).column(0))
        md = pq.read_metadata(p)
        off, n = X._column_ranges(md, [0], "mv")[0]
        assert open(lp, "rb").read()[off:off + n] == b"\0" * n


def test_local_and_small_columns_are_read_in_place(tmp_path):
    p = str(tmp_path / "f.parquet")
    _mv_file(p)
    with X.local_column(p, pafs.LocalFileSystem(), "mv") as (lp, _):
        assert lp == p


def test_a_short_read_fails_and_removes_the_copy(tmp_path, monkeypatch):
    p = str(tmp_path / "f.parquet")
    _mv_file(p)
    made = []
    real = X.tempfile.mkstemp

    def mk(*a, **k):
        fd, q = real(*a, **k)
        made.append(q)
        return fd, q
    monkeypatch.setattr(X.tempfile, "mkstemp", mk)
    monkeypatch.setattr(X, "_read_at", lambda fs, path, o, n: b"\0" * max(0, n - 1) if n > 8 else
                        open(path, "rb").read()[o:o + n])
    with pytest.raises(OSError, match="bytes at"):
        with X.local_column(p, pafs.LocalFileSystem(), "mv", force=True):
            pass
    import os
    assert made and not any(os.path.exists(q) for q in made)


@pytest.mark.parametrize("case", ["mv", "sparse"])
def test_the_reference_and_pairs_are_unchanged_through_a_copy(tmp_path, monkeypatch, case):
    """build_reference and score_pairs give identical results read in place and through a
    forced local copy of every file"""
    from verify.test_checks_ragged import mv_case, sparse_case
    sc, corpus, _, _ = (mv_case if case == "mv" else sparse_case)(tmp_path, "ip")
    monkeypatch.setenv(X.DEVICE_ENV, "cpu")
    rng = np.random.default_rng(3)
    qi = rng.integers(0, sc.n, 60)
    gids = rng.integers(0, corpus.rows, 60)
    a = X.build_reference(sc, corpus, 7)
    ea, na = X.score_pairs(sc, corpus, qi, gids)
    real, copies = X.local_column, []

    @__import__("contextlib").contextmanager
    def forced(path, fs, vcol, groups=None, force=False):
        with real(path, fs, vcol, groups, force=True) as got:
            copies.append(got[0])
            yield got
    monkeypatch.setattr(X, "local_column", forced)
    b = X.build_reference(sc, corpus, 7)
    eb, nb = X.score_pairs(sc, corpus, qi, gids)
    assert copies and all(c not in corpus.paths for c in copies)
    for k in ("D", "I", "N", "P", "PI"):
        assert np.array_equal(a[k], b[k], equal_nan=True), k
    assert np.array_equal(ea, eb, equal_nan=True) and np.array_equal(na, nb, equal_nan=True)


def test_a_short_write_is_completed(tmp_path, monkeypatch):
    """os.pwrite may store fewer bytes than asked (a nearly full disk): the copy keeps writing
    until every byte is stored, so it still decodes to the same values"""
    p = str(tmp_path / "f.parquet")
    t = _mv_file(p)
    real = X.os.pwrite

    def short(fd, data, off):
        return real(fd, bytes(data[:max(1, len(data) // 3)]), off)
    monkeypatch.setattr(X.os, "pwrite", short)
    with X.local_column(p, pafs.LocalFileSystem(), "mv", force=True) as (lp, lfs):
        assert pq.read_table(lp, filesystem=lfs, columns=["mv"]).column("mv").equals(t.column("mv"))


def test_the_copy_goes_to_the_configured_dir(tmp_path, monkeypatch):
    p = str(tmp_path / "f.parquet")
    _mv_file(p)
    d = tmp_path / "copies"
    d.mkdir()
    monkeypatch.setenv(X.COPY_DIR_ENV, str(d))
    with X.local_column(p, pafs.LocalFileSystem(), "mv", force=True) as (lp, _):
        assert lp.startswith(str(d) + "/")
