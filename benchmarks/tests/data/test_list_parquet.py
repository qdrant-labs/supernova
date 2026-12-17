"""list_parquet: a trailing "/" lists the prefix without looking up the bare key."""
import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import pytest

from bench.data import sources


class _PrefixOnlyFS:
    """Local files, but looking up a single path is refused (an S3 role allowed only under
    "prefix/" gets AccessDenied for HeadObject on the bare key)."""

    def __init__(self):
        self.fs = pafs.LocalFileSystem()

    def get_file_info(self, x):
        if isinstance(x, pafs.FileSelector):
            return self.fs.get_file_info(x)
        raise OSError("AWS Error ACCESS_DENIED during HeadObject operation")


def _write(d, name):
    pq.write_table(pa.table({"x": [1, 2]}), d / name)


def test_trailing_slash_lists_without_a_bare_key_lookup(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    _write(tmp_path / "a", "1.parquet")
    _write(tmp_path, "0.parquet")
    fake = _PrefixOnlyFS()
    import types
    fake_pafs = types.SimpleNamespace(
        FileSystem=types.SimpleNamespace(from_uri=lambda uri: (fake, uri.split("://", 1)[1].split("?")[0].rstrip("/"))),
        FileSelector=pafs.FileSelector, FileType=pafs.FileType)
    monkeypatch.setattr(sources, "pafs", fake_pafs)
    for uri in (f"file://{tmp_path}/", f"file://{tmp_path}/?region=us-east-1"):
        _, refs = sources.list_parquet(uri, recursive=True)
        assert [r.path for r in refs] == [f"{tmp_path}/0.parquet", f"{tmp_path}/a/1.parquet"]
    with pytest.raises(OSError, match="ACCESS_DENIED"):   # no slash: the path is looked up
        sources.list_parquet(f"file://{tmp_path}", recursive=True)


def test_a_file_and_a_directory_without_slash_still_work(tmp_path):
    _write(tmp_path, "0.parquet")
    _, refs = sources.list_parquet(str(tmp_path / "0.parquet"))
    assert len(refs) == 1 and refs[0].path.endswith("0.parquet")
    _, refs = sources.list_parquet(str(tmp_path))
    assert len(refs) == 1
    with pytest.raises(FileNotFoundError):
        sources.list_parquet(str(tmp_path / "missing"))
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        sources.list_parquet(str(tmp_path / "empty") + "/")
