"""Skip queries that cannot match any row of a corpus file.

Summarizes existing structured filter arrays using the set of matching
value codes or the minimum and maximum non-null values. No additional
corpus reads are required.

Combines condition summaries according to the filter's AND/OR structure.
Conditions that cannot be evaluated conservatively, including text and
must_not conditions, are treated as potentially matching.

The resulting live-query mask is conservative: it may retain queries
with no matches but never excludes a query with an eligible row.
Live queries are compacted before scoring.

Environment:
  NOVA_BF_FILE_SKIP: enable file-level skipping (default 1).
  NOVA_BF_FILE_SKIP_CUTOFF: maximum live-query fraction for compaction
                            (default 1.0).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

ENV = "NOVA_BF_FILE_SKIP"
CUTOFF_ENV = "NOVA_BF_FILE_SKIP_CUTOFF"
DEFAULT_CUTOFF = 1.0
# Live heights are rounded up to multiples of 1/BUCKETS of the full height
# (then to a multiple of ROW_ALIGN), so a run only ever sees a few query
# heights: few kernel versions to precompile and few two-pass certifications.
BUCKETS = 8
ROW_ALIGN = 16


def enabled() -> bool:
    raw = os.environ.get(ENV)
    if raw is None:
        return True
    v = raw.strip().lower()
    if v in ("", "1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{ENV} must be a boolean (1/0, true/false), got {raw!r}")


def cutoff() -> float:
    raw = os.environ.get(CUTOFF_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_CUTOFF
    try:
        v = float(raw)
    except ValueError as exc:
        raise ValueError(f"{CUTOFF_ENV} must be a number in (0, 1], got {raw!r}") from exc
    if not (0.0 < v <= 1.0):
        raise ValueError(f"{CUTOFF_ENV} must be a number in (0, 1], got {raw!r}")
    return v


# ---------------------------------------------------------------------------
# Bucketed heights
# ---------------------------------------------------------------------------

def bucket_heights(n_full: int) -> list[int]:
    """The compacted query heights a group of `n_full` query rows can take:
    multiples of `n_full / BUCKETS` rounded up to `ROW_ALIGN`, strictly below
    `n_full` (a height of `n_full` or more saves nothing)."""
    n_full = int(n_full)
    out = set()
    for j in range(1, BUCKETS):
        h = -(-j * n_full // BUCKETS)
        h = -(-h // ROW_ALIGN) * ROW_ALIGN
        if h < n_full:
            out.add(h)
    return sorted(out)


def bucket_for(n_live: int, n_full: int, cut: float) -> int | None:
    """The padded height to score `n_live` live rows of `n_full` at, or None
    when compaction does not apply: nothing to drop, more than `cut * n_full`
    live rows, or no bucket below the full height holds them."""
    if n_live >= n_full or n_live > cut * n_full:
        return None
    for h in bucket_heights(n_full):
        if h >= n_live:
            return h
    return None


def usable_heights(n_full: int, cut: float) -> list[int]:
    """The bucket heights `bucket_for` can return under `cut`: a bucket holds
    the live counts above the bucket below it, so it is reachable only when
    the smallest of those counts passes the cutoff."""
    out, prev = [], 0
    for h in bucket_heights(n_full):
        if prev + 1 <= cut * n_full:
            out.append(h)
        prev = h
    return out


# ---------------------------------------------------------------------------
# Per-file summaries of corpus leaf arrays
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CodeSummary:
    """The vocabulary codes present in a file (null and unknown excluded)."""
    present: np.ndarray        # (vocab_size,) bool


@dataclass(frozen=True)
class RangeSummary:
    """Min and max of a file's non-null values; both None if every value is null."""
    lo: float | None
    hi: float | None


@dataclass(frozen=True)
class StaticSummary:
    """Whether any row of the file passes a static (query-independent) leaf."""
    any: bool


def summarize(cond, arr: np.ndarray, vocab_size: int | None):
    """Summary of one condition's corpus leaf array for a file."""
    if cond.match_from_query is not None:
        codes = np.asarray(arr)
        present = np.zeros(int(vocab_size or 0), dtype=bool)
        if present.size:
            valid = codes[codes >= 0]
            if valid.size:
                present[valid] = True
        return CodeSummary(present)
    if cond.range_from_query is not None:
        vals = np.asarray(arr, dtype=np.float64)
        ok = ~np.isnan(vals)
        if not ok.any():
            return RangeSummary(None, None)
        v = vals[ok] if not ok.all() else vals
        return RangeSummary(float(v.min()), float(v.max()))
    return StaticSummary(bool(np.asarray(arr).any()))


# ---------------------------------------------------------------------------
# Per-query state, on the host
# ---------------------------------------------------------------------------

class HostLeafState:
    """Host copy of one condition's per-query state as the device mask path
    holds it (`compute._build_gpu_leaf_state`, narrowed to the filter's
    rows): ("scalar", codes) with -2 for a null query value, ("list",
    membership), or ("range", {bound: float64 values})."""

    __slots__ = ("kind", "codes", "memb", "bounds")

    def __init__(self, state):
        self.codes = self.memb = self.bounds = None
        if isinstance(state, tuple):
            kind, q = state
            arr = q.detach().cpu().numpy() if hasattr(q, "detach") else np.asarray(q)
            if kind == "scalar":
                self.kind, self.codes = "scalar", arr.astype(np.int64, copy=False)
            else:
                self.kind, self.memb = "list", arr.astype(bool, copy=False)
        else:
            self.kind = "range"
            self.bounds = {
                name: (b.detach().cpu().numpy() if hasattr(b, "detach")
                       else np.asarray(b)).astype(np.float64, copy=False)
                for name, b in state.items()}

    @property
    def vocab_size(self) -> int | None:
        if self.kind == "list":
            return int(self.memb.shape[1])
        return None

    def n_queries(self) -> int:
        if self.kind == "scalar":
            return int(self.codes.shape[0])
        if self.kind == "list":
            return int(self.memb.shape[0])
        return int(next(iter(self.bounds.values())).shape[0])


def cond_live(summary, state: HostLeafState | None, n_q: int):
    """Per-query "some row of the file may pass this condition": a (n_q,)
    bool array, a Python bool (same for every query), or None (unknown)."""
    if isinstance(summary, StaticSummary):
        return summary.any
    if state is None:
        return None
    if isinstance(summary, CodeSummary):
        present = summary.present
        if state.kind == "scalar":
            codes = state.codes
            ok = (codes >= 0) & (codes < present.size)
            out = np.zeros(codes.shape[0], dtype=bool)
            out[ok] = present[codes[ok]]
            return out
        if state.kind == "list":
            memb = state.memb
            if memb.shape[1] != present.size:
                return None
            if not present.any():
                return np.zeros(memb.shape[0], dtype=bool)
            return memb[:, present].any(axis=1)
        return None
    if isinstance(summary, RangeSummary):
        if state.kind != "range":
            return None
        if summary.lo is None:
            return np.zeros(n_q, dtype=bool)        # every value is null
        lo, hi = summary.lo, summary.hi
        out = np.ones(n_q, dtype=bool)
        # A row passes only if its value satisfies every bound. The file's max
        # is the best witness for a lower bound, its min for an upper bound;
        # requiring each separately is necessary, not sufficient (superset).
        # A NaN query bound compares False, as on the device.
        with np.errstate(invalid="ignore"):
            for name, b in state.bounds.items():
                if name == "gt":
                    out &= hi > b
                elif name == "gte":
                    out &= hi >= b
                elif name == "lt":
                    out &= lo < b
                elif name == "lte":
                    out &= lo <= b
        return out
    return None


def _and(acc, x):
    if x is None:
        return acc
    if acc is None:
        return x
    return acc & x


def filter_live(must, should, summaries: dict, states: dict, n_q: int):
    """Superset of the queries with a passing row in the file, as an
    (n_q,) bool array, or None when nothing narrows it.

    `must` and `should` are the conditions to judge; `should=None` means the
    should group is absent or cannot be judged. A condition missing from
    `summaries` is unknown ("maybe")."""
    acc = None
    for c in must:
        s = summaries.get(c)
        if s is None:
            continue
        acc = _and(acc, cond_live(s, states.get(c), n_q))
    if should:
        any_ = None
        for c in should:
            s = summaries.get(c)
            x = None if s is None else cond_live(s, states.get(c), n_q)
            if x is None:
                any_ = None          # one unknown member makes the OR unknown
                break
            any_ = x if any_ is None else (any_ | x)
        acc = _and(acc, any_)
    if acc is None:
        return None
    if isinstance(acc, (bool, np.bool_)):
        return np.full(n_q, bool(acc), dtype=bool)
    return np.asarray(acc, dtype=bool)


# ---------------------------------------------------------------------------
# Run counters (manifest)
# ---------------------------------------------------------------------------

_STATS: dict = {}


def reset(on: bool = False, cut: float | None = None) -> None:
    """Start a run's counters; `on` and `cut` are the run's resolved knobs."""
    _STATS.clear()
    _STATS.update({
        "enabled": bool(on), "cutoff": cut,
        # (query, file) pairs over every member of every group that got a
        # verdict (dense, non-coalesced groups with a per-query filter): all
        # of them, those that could match, and those actually left unscored
        # (dead pairs of compacted or all-dead groups; a group left whole
        # scores its dead pairs too).
        "pairs_total": 0, "pairs_live": 0, "pairs_skipped": 0,
        # padding rows added to compacted query matrices (scored, never read)
        "rows_padded": 0,
        # vector-type groups (one per file and vector type) by outcome:
        # left whole because compacting would turn off a two-pass the full
        # group runs (`two_pass_kept`) or because a member is euclidean
        # (whose scores depend on the query matrix's shape)
        "groups_checked": 0, "groups_compacted": 0, "groups_all_dead": 0,
        "groups_all_live": 0, "groups_above_cutoff": 0,
        "groups_two_pass_kept": 0, "groups_euclidean": 0,
        # compacted groups by padded query height
        "bucket_usage": {},
    })


def counters() -> dict:
    """A copy of this run's counters, for per-file logging."""
    return dict(_STATS)


def note_pairs(total: int, live: int) -> None:
    _STATS["pairs_total"] += int(total)
    _STATS["pairs_live"] += int(live)


def note_group(outcome: str, height: int | None = None, skipped: int = 0,
               padded: int = 0) -> None:
    """Count one group's outcome; `skipped` is its (query, file) pairs left
    unscored and `padded` its padding rows."""
    _STATS["groups_checked"] += 1
    _STATS[f"groups_{outcome}"] += 1
    _STATS["pairs_skipped"] += int(skipped)
    _STATS["rows_padded"] += int(padded)
    if height is not None:
        b = _STATS["bucket_usage"]
        b[str(int(height))] = b.get(str(int(height)), 0) + 1


def usage() -> dict:
    out = dict(_STATS)
    out["bucket_usage"] = dict(sorted(out.get("bucket_usage", {}).items(),
                                      key=lambda kv: int(kv[0])))
    return out


reset()
