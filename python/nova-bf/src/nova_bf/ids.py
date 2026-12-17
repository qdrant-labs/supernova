"""
Point-id derivation, kept byte-identical to nova-load's `vf_point_id` macro.

The loader builds ids in DuckDB as:
    vf_uuid_from_hex(md5(filename || ':' || row))
i.e. md5 of "filename:row" as hex, formatted as a UUID. We replicate it here so
brute-force hit ids equal the Qdrant point ids the loader produced — letting you
evaluate recall by comparing id sets directly.
"""

from __future__ import annotations

import hashlib
import os
from typing import Sequence

import numpy as np
import pyarrow as pa


def make_point_id(filename: str, row: int) -> str:
    """
    UUID derived from md5('{filename}:{row}'), matching `vf_point_id`.
    """
    h = hashlib.md5(f"{filename}:{row}".encode()).hexdigest()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


# Width of every id `make_point_id` produces: 32 hex digits and 4 dashes.
POINT_ID_LEN = 36

# The native extension's bulk entry point, looked up once per process: the
# function, None when the extension is not installed or is an older build
# without it, or _UNSET before the first lookup.
_UNSET = object()
_NATIVE_POINT_IDS = _UNSET


def _native_point_ids_fn():
    """`rust_fetch.point_ids_into`, or None when unavailable or disabled with
    NOVA_BF_NO_NATIVE_POINT_IDS."""
    global _NATIVE_POINT_IDS
    if os.environ.get("NOVA_BF_NO_NATIVE_POINT_IDS"):
        return None
    if _NATIVE_POINT_IDS is _UNSET:
        # A race here only repeats the same lookup and stores the same result.
        try:
            import rust_fetch
            fn = getattr(rust_fetch, "point_ids_into", None)
        except Exception:  # noqa: BLE001 - the extension is optional
            fn = None
        _NATIVE_POINT_IDS = fn
    return _NATIVE_POINT_IDS


def point_ids_array(keys: Sequence[str], enc, max_rows: int) -> pa.LargeStringArray:
    """
    `make_point_id(keys[e // max_rows], e % max_rows)` for every encoded hit
    `e` in `enc`, as one `large_string` array (large because a big result
    can pass 2 GiB of id text).

    Uses the native extension when it is installed: it hashes on all cores
    with the GIL released, into one buffer the array wraps without a copy.
    Otherwise falls back to calling `make_point_id` per hit. Both give the
    same bytes.
    """
    enc = np.ascontiguousarray(enc, dtype=np.int64)
    n = len(enc)
    fn = _native_point_ids_fn()
    if fn is None:
        # Same checks the native path makes, so both reject a bad hit the same
        # way instead of the fallback picking a wrong key by negative indexing.
        if max_rows <= 0:
            raise ValueError(f"max_rows must be positive, got {max_rows}")
        if n and (int(enc.min()) < 0 or int(enc.max()) // max_rows >= len(keys)):
            raise ValueError(
                f"encoded hits must lie in [0, {len(keys)} * {max_rows}); "
                f"got min {int(enc.min())}, max {int(enc.max())}"
            )
        return pa.array(
            [make_point_id(keys[e // max_rows], e % max_rows) for e in enc.tolist()],
            type=pa.large_string(),
        )
    data = np.empty(n * POINT_ID_LEN, dtype=np.uint8)
    fn(list(keys), enc, int(max_rows), data)
    offsets = np.arange(0, (n + 1) * POINT_ID_LEN, POINT_ID_LEN, dtype=np.int64)
    return pa.LargeStringArray.from_buffers(n, pa.py_buffer(offsets), pa.py_buffer(data))
