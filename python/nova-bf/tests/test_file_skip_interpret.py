"""The file-level dead-query skip on the packed per-query mask path, with the
Triton top-k running on CPU in the interpreter.

`test_file_skip.py` covers the `nosync` mask path (the CPU default). Here the
packed path reads compacted, narrowed mask bits in the top-k kernel; results
with the skip on must equal the skip-off run on the same path, and the skip-off
`nosync` run.

`TRITON_INTERPRET` must be set before `triton` is imported, so the tests run
in a SUBPROCESS (see tests/interpret_child.py).
"""

from __future__ import annotations

import os
import re

import pytest

_CHILD = os.environ.get("NOVA_BF_FILE_SKIP_INTERPRET_CHILD") == "1"
_ENV_KEYS = ("NOVA_BF_NO_TOPK_KERNEL", "NOVA_BF_NO_TOPK_SELECT", "NOVA_BF_PQ_MASK",
             "NOVA_BF_FUSE_CNORM", "NOVA_BF_NO_PRUNE", "NOVA_BF_FILE_SKIP",
             "NOVA_BF_FILE_SKIP_CUTOFF", "NOVA_BF_NO_TEXT_BITS_KERNEL",
             "NOVA_BF_NO_GPU_COMBO")
_MIN_CHILD_TESTS = 7


def test_the_interpreted_suite_passes():
    if _CHILD:
        pytest.skip("this process IS the interpreted child")
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    import interpret_child

    proc = interpret_child.run(__file__, "NOVA_BF_FILE_SKIP_INTERPRET_CHILD",
                               env_drop=_ENV_KEYS)
    assert proc.returncode == 0, (
        f"the interpreted file-skip suite failed:\n{proc.stdout}\n{proc.stderr}")
    m = re.search(r"(\d+) passed", proc.stdout)
    assert m and int(m.group(1)) >= _MIN_CHILD_TESTS, proc.stdout


if _CHILD:
    assert os.environ.get("TRITON_INTERPRET") == "1"

    import triton.runtime.jit as _jit

    _orig_normalize = _jit._normalize_ty

    def _normalize(ty):
        out = _orig_normalize(ty)
        if isinstance(out, str) and out.rsplit(".", 1)[-1] == "constexpr":
            return "constexpr"
        return out

    _jit._normalize_ty = _normalize

    import numpy as np  # noqa: E402
    import torch  # noqa: E402

    from nova_bf import compute as C  # noqa: E402
    from nova_bf import file_skip as FS  # noqa: E402
    from nova_bf import pq_mask  # noqa: E402
    from nova_bf import topk_triton as tt  # noqa: E402
    from nova_bf.config import SearchSpec  # noqa: E402

    import test_file_skip as T  # noqa: E402

    def _cpu_topk(monkeypatch):
        """Let the Triton top-k run on CPU (interpreted), as in
        test_pq_mask_interpret.py."""
        def avail(scores, ordinal, k, scale=None, thr=None, enc=None, cscale=None):
            n_q, n_cols = scores.shape
            return bool(scores.ndim == 2 and ordinal.ndim == 1
                        and scores.dtype is torch.float32 and scores.is_contiguous()
                        and ordinal.dtype is torch.int64 and ordinal.numel() == n_cols
                        and n_q > 0 and 0 < k <= n_cols <= tt.MAX_BLOCK
                        and (thr is None or thr.is_contiguous())
                        and (scale is None or scale.is_contiguous())
                        and (cscale is None or cscale.is_contiguous())
                        and (enc is None or tt._enc_ok(enc, n_cols, scores.device)))
        monkeypatch.setattr(tt, "_available", avail)

    @pytest.fixture(autouse=True)
    def _fresh(monkeypatch):
        for k in _ENV_KEYS:
            monkeypatch.delenv(k, raising=False)
        monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
        _cpu_topk(monkeypatch)

    @pytest.mark.parametrize("metric", ["dot", "cosine"])
    @pytest.mark.parametrize("fname", ["must", "should", "any_not"])
    def test_packed_on_equals_off(tmp_path, monkeypatch, metric, fname):
        cdir = T._corpus(tmp_path, n_files=4, dead_file=True)
        qpath = T._queries(tmp_path, n_q=24, n_files=4)
        searches = [SearchSpec(name="s", vector_type="dense", metric=metric, k=12,
                               filter=T.FILTERS[fname])]
        out = {}
        for mode, on in (("packed", False), ("packed", True), ("nosync", False)):
            monkeypatch.setenv("NOVA_BF_PQ_MASK", mode)
            tt.reset_usage()
            cfg = T._cfg(cdir, qpath, tmp_path / f"{mode}_{on}", searches, io_workers=1)
            res, st = T._run(monkeypatch, cfg, on)
            if mode == "packed":
                assert tt.usage()["bitmask_launches"] > 0
            if on:
                assert st["groups_compacted"] > 0, st
            out[(mode, on)] = res
        T._compare(cdir, qpath, out[("packed", True)], out[("packed", False)],
                   f"{fname}_{metric}_packed", metric)
        T._compare(cdir, qpath, out[("packed", True)], out[("nosync", False)],
                   f"{fname}_{metric}_vs_nosync", metric)

    def test_structured_and_text_members_with_text_bits_kernel(tmp_path, monkeypatch):
        """One dense group holding a structured per-query search, a per-query
        text search and a mixed (structured + text) search, on the packed path
        with the text bits kernel building the text masks. Compaction keeps a
        text filter's mask at its full query height and has its members
        gather their live mask rows from it, while the structured filter's
        mask is narrowed to its live rows: results with the skip on must equal
        the skip-off run, with the kernel on and with the torch chain."""
        import pyarrow as pa
        from nova_bf import text_bits_triton as tb
        from nova_bf.config import Filter, FilterCondition

        monkeypatch.setenv("NOVA_BF_PQ_MASK", "packed")
        cdir = T._corpus(tmp_path)
        n_q = 48
        rng = np.random.default_rng(11)
        lo = [float(100 * (i % 6) + int(rng.integers(0, 30))) for i in range(n_q)]
        qpath = tmp_path / "q_text.parquet"
        T._write(qpath, rng.standard_normal((n_q, T.DIM)).astype(np.float32),
                 qid=pa.array([f"q{i}" for i in range(n_q)]),
                 # few text-only queries, so the group's live union fits a bucket
                 owner=pa.array(["y" if i % 6 == 0 else "x" for i in range(n_q)]),
                 q_cat=pa.array([T.CATS[(i % 6) % 4] for i in range(n_q)], pa.string()),
                 lo=pa.array(lo), hi=pa.array([v + 80 for v in lo]),
                 # "gamma" is in no corpus row: those text queries match nothing
                 kw=pa.array(["gamma" if i % 12 == 0 else "alpha" if i % 4 else "beta"
                              for i in range(n_q)]))
        text = FilterCondition(field="txt", match_text_from_query="kw")
        searches = [
            SearchSpec(name="struct", vector_type="dense", metric="dot", k=20,
                       filter=T.FILTERS["must"], rows={"column": "owner", "isin": ["x"]}),
            SearchSpec(name="mixed", vector_type="dense", metric="dot", k=20,
                       filter=T.FILTERS["mixed"], rows={"column": "owner", "isin": ["x"]}),
            SearchSpec(name="text", vector_type="dense", metric="dot", k=20,
                       filter=Filter(must=[text]), rows={"column": "owner", "isin": ["y"]}),
        ]
        compacted = []
        real = C._compact_group

        def spy(*a, **k):
            cp = real(*a, **k)
            if isinstance(cp, C._Compaction):
                compacted.append({searches[m].name for m in cp.members})
            return cp
        monkeypatch.setattr(C, "_compact_group", spy)

        out = {}
        for kernel, on in ((True, False), (True, True), (False, True)):
            if kernel:
                monkeypatch.delenv(tb.ENV, raising=False)
            else:
                monkeypatch.setenv(tb.ENV, "1")
            compacted.clear()
            cfg = T._cfg(cdir, qpath, tmp_path / f"k{kernel}_s{on}", searches, io_workers=1)
            res, st = T._run(monkeypatch, cfg, on)
            u = tb.usage()
            if kernel:
                assert u["slices"] > 0 and u["launches"] > 0, u
                assert u["declines"] == {}, u
            else:
                assert u["slices"] == 0, u
            if on:
                assert st["groups_compacted"] > 0, st
                # a compacted file scored the text member beside a structured one
                assert any({"text", "struct"} <= c or {"text", "mixed"} <= c
                           for c in compacted), compacted
                assert any("mixed" in c for c in compacted), compacted
            else:
                assert not compacted
            out[(kernel, on)] = res
        for name in ("struct", "mixed", "text"):
            hits = out[(True, False)][name].column("hit_ids").to_pylist()
            assert any(len(h) < 20 for h in hits), name     # the filters bite
        T._compare(cdir, qpath, out[(True, True)], out[(True, False)], "text_kernel", "dot")
        T._compare(cdir, qpath, out[(False, True)], out[(True, False)], "text_torch", "dot")
