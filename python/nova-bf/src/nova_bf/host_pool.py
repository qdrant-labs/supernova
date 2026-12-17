"""Reusable host buffers for decoded dense corpus vectors.

Files are decoded and compacted directly into pooled buffers. On CUDA
runs with overlapped transfers, buffers are page-locked to allow direct
GPU transfers without separate pinned staging buffers.

Buffer lifetime:
- acquire checks out a buffer; release returns it to the pool.
- Each GPU transfer records a CUDA event through record_read.
- Released buffers are reused only after all recorded transfers complete.
- Released buffers reject further use.

NOVA_BF_HOST_POOL_POISON=1 fills reusable buffers with NaNs to detect
premature reuse.

The pool can serve multiple scans. quiesce ensures all buffers are
released and transfers complete; begin_scan resets usage counters.

Pool capacity is determined by the maximum number of files in flight,
including the file being scored. Buffers are allocated lazily,
pre-faulted, and grown as needed. Allocation fails if the pool would
exceed available host memory.
"""

from __future__ import annotations

import logging
import mmap
import os
import threading
import time
from collections import deque

import numpy as np

logger = logging.getLogger(__name__)

# Buffers are rounded up to whole 2 MiB, and get 1/16 headroom above the file
# that sizes them, so files a little larger than the first do not each force
# a new buffer.
_ALIGN = 2 << 20
# Share of the host memory available when the pool is sized that the whole
# pool may take; the rest is left for the reader, filter and query working
# sets.
_MAX_FRACTION = 0.8
# cudaHostRegister flag value of cudaHostRegisterPortable.
_CUDA_HOST_REGISTER_PORTABLE = 1


class HostPoolError(RuntimeError):
    """The pool cannot provide a buffer (too large for the host's memory, or
    the allocation failed). A RuntimeError, so the native reader's per-file
    fallback to pyarrow never swallows it: the run stops and says why."""


def poison_enabled() -> bool:
    raw = os.environ.get("NOVA_BF_HOST_POOL_POISON", "")
    return raw.strip().lower() in ("1", "true", "yes", "on")


def host_memory_available(proc_root: str = "/proc",
                          cgroup_root: str = "/sys/fs/cgroup") -> int | None:
    """Bytes of host memory this process can still take: /proc/meminfo's
    MemAvailable, lowered to the smallest cgroup (v2) headroom (memory.max -
    memory.current) over this process's own cgroup and each of its ancestors
    that sets a limit. None when nothing can be read. The roots are
    parameters for tests."""
    avail = None
    try:
        with open(os.path.join(proc_root, "meminfo")) as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    room = _cgroup_headroom(proc_root, cgroup_root)
    if room is not None:
        avail = room if avail is None else min(avail, room)
    return avail


def _inactive_file(cgroup_dir: str) -> int:
    """`inactive_file` bytes of a cgroup's memory.stat, 0 when unreadable."""
    try:
        with open(os.path.join(cgroup_dir, "memory.stat")) as fh:
            for line in fh:
                key, _, val = line.partition(" ")
                if key == "inactive_file":
                    return max(0, int(val))
    except (OSError, ValueError):
        pass
    return 0


def _cgroup_headroom(proc_root: str, cgroup_root: str) -> int | None:
    """The smallest memory.max - (memory.current - inactive_file), at least 0,
    over this process's cgroup v2
    (the `0::<path>` line of /proc/self/cgroup) and its ancestors, skipping
    unlimited ("max") and unreadable levels. None when no level has one."""
    path = "/"
    try:
        with open(os.path.join(proc_root, "self", "cgroup")) as fh:
            for line in fh:
                if line.startswith("0::"):
                    path = line[3:].strip() or "/"
                    break
    except OSError:
        pass
    # Each level from the process's own cgroup up to the root of the mount (a
    # limit set on any ancestor bounds this process too).
    parts = [p for p in path.split("/") if p and p not in (".", "..")]
    best = None
    for depth in range(len(parts), -1, -1):
        d = os.path.join(cgroup_root, *parts[:depth])
        try:
            with open(os.path.join(d, "memory.max")) as fh:
                limit = fh.read().strip()
            if limit == "max":
                continue
            with open(os.path.join(d, "memory.current")) as fh:
                used = int(fh.read().strip())
        except (OSError, ValueError):
            continue
        # Inactive file pages are reclaimable page cache the kernel drops
        # before the limit bites, so they do not count as used (the same
        # working-set rule the kubelet applies). Without memory.stat, all of
        # memory.current counts.
        used -= min(used, _inactive_file(d))
        # Usage above the limit (possible briefly) leaves no room, not less.
        room = max(0, int(limit) - used)
        best = room if best is None else min(best, room)
    return best


def _buffer_bytes(need: int) -> int:
    n = need + need // 16
    return max(_ALIGN, -(-n // _ALIGN) * _ALIGN)


def _gib(n: int) -> str:
    return f"{n / 2**30:.2f} GiB"


class _Slot:
    """One allocation of the pool: an anonymous, pre-faulted mapping and,
    when pinned, its registration."""

    def __init__(self, nbytes: int, cudart):
        self.map = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        # Ask for transparent huge pages before any page exists (as numpy does
        # for its large arrays): faulting in and page-locking 2 MiB pages costs
        # far less than the same memory in 4 KiB pages. A kernel without THP
        # ignores the advice.
        huge = getattr(mmap, "MADV_HUGEPAGE", None)
        if huge is not None:
            try:
                self.map.madvise(huge)
            except OSError:
                pass
        self.bytes = np.frombuffer(self.map, dtype=np.uint8)
        # Touch one byte per page so the pages exist before the first file.
        self.bytes[:: mmap.PAGESIZE] = 0
        self.nbytes = nbytes
        self.cudart = cudart
        self.registered = False
        # A forked child inherits the mapping but must never unregister the
        # parent's registration.
        self.pid = os.getpid()
        if cudart is not None:
            addr = self.bytes.ctypes.data
            # cudaHostRegisterPortable: the memory counts as page-locked in every
            # CUDA context, not only the context current when it was registered.
            rc = cudart.cudaHostRegister(addr, nbytes, _CUDA_HOST_REGISTER_PORTABLE)
            if int(rc) != 0:
                raise HostPoolError(
                    f"cudaHostRegister of a {_gib(nbytes)} dense host buffer failed "
                    f"({rc}); set NOVA_BF_PINNED=0 to copy from pageable memory instead")
            self.registered = True

    def drop(self) -> None:
        """Unregister (the caller has made sure no copy still reads it) and
        let the mapping go once nothing references its memory."""
        if self.registered:
            self.registered = False
            if os.getpid() != self.pid:
                self.bytes = None
                self.map = None
                return
            try:
                rc = self.cudart.cudaHostUnregister(self.bytes.ctypes.data)
                if int(rc) != 0:
                    logger.warning("cudaHostUnregister of a dense host buffer failed: %s", rc)
            except Exception as exc:  # noqa: BLE001 - cleanup path
                logger.warning("cudaHostUnregister of a dense host buffer raised: %r", exc)
        # The mapping is unmapped when the last view of it is gone (a stale
        # array still pointing into it keeps it mapped, never dangling).
        self.bytes = None
        self.map = None

    def __del__(self):
        # Last resort for a slot that escaped `close`: unregister before the
        # mapping can go, never leave registered memory unmapped.
        try:
            if self.registered:
                self.drop()
        except Exception:  # noqa: BLE001 - finalizer, possibly at shutdown
            pass


class HostBuffer:
    """One checked-out buffer of a `DenseHostPool` (see the module doc)."""

    __slots__ = ("_pool", "_slot", "_events", "_released")

    def __init__(self, pool: "DenseHostPool", slot: _Slot):
        self._pool = pool
        self._slot = slot
        self._events: list = []
        self._released = False

    @property
    def pinned(self) -> bool:
        return self._slot.registered

    @property
    def released(self) -> bool:
        return self._released

    @property
    def capacity(self) -> int:
        return self._slot.nbytes

    def array(self, shape: tuple, dtype) -> np.ndarray:
        """A C-contiguous `shape`/`dtype` view of the buffer's first bytes."""
        self._check("array")
        dtype = np.dtype(dtype)
        n = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        if n > self._slot.nbytes:
            raise ValueError(f"{n} bytes do not fit a {self._slot.nbytes}-byte host buffer")
        return self._slot.bytes[:n].view(dtype).reshape(shape)

    def record_read(self, event) -> None:
        """Note a CUDA event recorded right after enqueueing a copy that reads
        this buffer: the buffer is reused only once it has completed."""
        self._check("record_read")
        self._events.append(event)

    def record_latest_read(self, event) -> None:
        """As `record_read`, for a copy enqueued on the same stream as, and
        after, every read recorded so far: on one stream work completes in
        order, so this event alone covers them and replaces them."""
        self._check("record_latest_read")
        self._events = [event]

    def release(self) -> None:
        """Give the buffer back. It becomes reusable once every recorded read
        has completed; until then nobody else gets it."""
        self._check("release")
        self._released = True
        self._pool._retire(self._slot, self._events)
        self._events = []

    def _check(self, what: str) -> None:
        if self._released:
            raise RuntimeError(f"dense host buffer: {what} after release")


class DenseHostPool:
    """Manage count reusable host buffers for decoded dense files.

    cudart: CUDA runtime for page-locking buffers; None uses pageable memory.
    available: Available host memory in bytes or a callable; None reads /proc.
    yield_to: Optional higher-priority pool. Reserve its projected memory
        requirements before allowing this pool to allocate.
    """
    def __init__(self, count: int, cudart=None, poison: bool | None = None,
                 available=None, yield_to: "DenseHostPool | None" = None):
        if count < 1:
            raise ValueError(f"a dense host pool needs at least one buffer, got {count}")
        self.count = count
        self.cudart = cudart
        self.poison = poison_enabled() if poison is None else poison
        self._available = available
        self._yield_to = yield_to
        self._cond = threading.Condition()
        self._free: list[_Slot] = []
        # Released slots and the events they wait for, oldest first.
        self._retiring: deque = deque()
        self._all: set[_Slot] = set()  # every slot that exists: free, out or retiring
        self._creating = 0         # slots being allocated outside the lock
        self._bytes = 0            # bytes of all existing slots
        self._largest = 0          # largest file asked for so far
        self._closed = False
        self._carried_over = False
        # `regrown`: free buffers brought up to the largest file between
        # scans (`prepare_next_scan`), apart from the per-file counters.
        self.counters = {"wait_s": 0.0, "created": 0, "grown": 0, "reused": 0,
                         "regrown": 0}

    @property
    def pinned(self) -> bool:
        return self.cudart is not None

    def nbytes(self) -> int:
        return self._bytes

    def projected_bytes(self) -> int:
        """Bytes of the whole pool once every buffer exists at the size of the
        largest request so far (0 before any request)."""
        return self.count * _buffer_bytes(self._largest) if self._largest else 0

    def acquire(self, need: int) -> HostBuffer:
        """A buffer of at least `need` bytes, blocking while every buffer is
        out or still being read by the GPU."""
        t0 = time.perf_counter()
        waited = False
        while True:
            replacing = wait_for = None
            grew = False
            with self._cond:
                if self._closed:
                    raise RuntimeError("dense host pool is closed")
                self._reap()
                self._largest = max(self._largest, need)
                slot = self._take_free(need)
                if slot is not None and slot.nbytes >= need:
                    self.counters["reused"] += 1
                    break
                if slot is not None:
                    # Too small: replace it with one sized for the largest
                    # file so far.
                    replacing, grew = slot, True
                    self._forget(slot)
                elif len(self._all) + self._creating < self.count:
                    pass  # room for one more
                elif self._retiring:
                    wait_for = self._retiring[0][1]
                else:
                    waited = True
                    self._cond.wait()
                    continue
                if wait_for is None:
                    self._creating += 1
            if wait_for is not None:
                # Every buffer is out or retiring: wait (without the lock)
                # for the oldest retiring one's copies to finish.
                waited = True
                for ev in wait_for:
                    ev.synchronize()
                continue
            try:
                nbytes = _buffer_bytes(max(need, self._largest))
                # The buffer being replaced counts as the pool's own memory.
                self._check_fits(nbytes, self._bytes + (replacing.nbytes if replacing else 0))
                if replacing is not None:
                    replacing.drop()
                    replacing = None
                slot = self._create(nbytes)
            except BaseException:
                if replacing is not None:
                    replacing.drop()
                with self._cond:
                    self._creating -= 1
                    self._cond.notify_all()
                raise
            with self._cond:
                self._creating -= 1
                self._all.add(slot)
                self._bytes += slot.nbytes
                self.counters["grown" if grew else "created"] += 1
            break
        if waited:
            with self._cond:
                self.counters["wait_s"] += time.perf_counter() - t0
        return HostBuffer(self, slot)

    def counters_snapshot(self) -> dict:
        """Running counters: seconds readers waited for a buffer, buffers
        created, grown (replaced by a larger one), reused, and regrown for
        the next scan."""
        with self._cond:
            return dict(self.counters)

    def usage(self) -> dict:
        """The pool for the run record: its size and what it did."""
        with self._cond:
            return {"buffers_max": self.count, "pinned": self.pinned,
                    "buffers": len(self._all), "bytes": self._bytes,
                    "poison": self.poison, "carried_over": self._carried_over,
                    "regrow_pending": sum(1 for s in self._free if s.nbytes < self._largest),
                    **self.counters}

    @property
    def closed(self) -> bool:
        return self._closed

    def begin_scan(self, count: int) -> None:
        """Start a later scan on a quiescent pool (see `quiesce`) that needs
        `count` buffers: the pool takes that count (closing surplus buffers,
        smallest first, so it never holds more than this scan allows), the
        counters restart at zero and `usage` reports the pool as carried over
        when it still holds buffers."""
        if count < 1:
            raise ValueError(f"a dense host pool needs at least one buffer, got {count}")
        with self._cond:
            if self._closed:
                raise RuntimeError("dense host pool is closed")
            self.count = count
            surplus = sorted(self._free, key=lambda s: s.nbytes)[:max(0, len(self._all) - count)]
            for slot in surplus:
                self._free.remove(slot)
                self._forget(slot)
            self._carried_over = bool(self._all)
            self.counters = {k: type(v)() for k, v in self.counters.items()}
        # Quiescent: no copy reads a free buffer, so no sync before dropping.
        for slot in surplus:
            slot.drop()

    def quiesce(self) -> bool:
        """End a scan's use of the pool. True when every buffer is released
        and, after waiting for each recorded read, back on the free list, so
        a later scan can use the pool (see `prepare_next_scan`). False (the
        pool is left as it is, for the caller to close) when a buffer is
        still checked out, one is being created, or the pool is closed."""
        with self._cond:
            if self._closed or self._creating:
                return False
            if len(self._all) != len(self._free) + len(self._retiring):
                return False
            pending = [ev for _, events in self._retiring for ev in events]
        for ev in pending:
            ev.synchronize()
        with self._cond:
            if self._closed or self._creating:
                return False
            self._reap()
            return not self._retiring and len(self._all) == len(self._free)

    def regrow_pending(self) -> int:
        """Free buffers smaller than the largest file seen so far: the ones
        `prepare_next_scan` would regrow."""
        with self._cond:
            return sum(1 for s in self._free if s.nbytes < self._largest)

    def prepare_next_scan(self) -> None:
        """Bring every free buffer up to the largest file seen, so the next
        scan's files never grow a buffer inside that scan. Call on a
        quiescent pool nothing else touches, outside any timed section. A
        buffer that cannot be regrown (memory) is dropped instead; the next
        scan creates it."""
        # Limitation: `_largest` is never reset, so buffers stay sized for the
        # largest file this process has seen, even from another corpus.
        with self._cond:
            if self._closed:
                raise RuntimeError("dense host pool is closed")
            small = [s for s in self._free if s.nbytes < self._largest]
            for slot in small:
                self._free.remove(slot)
                self._forget(slot)
        for slot in small:
            slot.drop()
        for _ in small:
            nbytes = _buffer_bytes(self._largest)
            try:
                self._check_fits(nbytes, self._bytes)
                new = self._create(nbytes)
            except HostPoolError as exc:
                logger.warning("dense host pool: could not regrow a buffer for the next scan: %s", exc)
                continue
            with self._cond:
                self._all.add(new)
                self._free.append(new)
                self._bytes += new.nbytes
                self.counters["regrown"] += 1

    def _forget(self, slot: _Slot) -> None:
        self._all.discard(slot)
        self._bytes -= slot.nbytes

    def _create(self, nbytes: int) -> _Slot:
        try:
            slot = _Slot(nbytes, self.cudart)
        except (OSError, MemoryError) as exc:
            raise HostPoolError(
                f"could not allocate a {_gib(nbytes)} dense host buffer: {exc}") from exc
        if self.poison:
            slot.bytes.fill(0xFF)
        return slot

    def _check_fits(self, nbytes: int, held: int) -> None:
        """Refuse a buffer size whose full pool would not fit in the host
        memory available now, counting the `held` bytes the pool already has
        as its own."""
        avail = self._available
        if avail is None:
            avail = host_memory_available()
        elif callable(avail):
            avail = avail()
        if avail is None:
            return
        full = self.count * nbytes
        room = int(_MAX_FRACTION * (avail + held))
        other = self._yield_to
        if other is not None:
            # The other pool's held bytes are not in `avail` either; its full
            # projected size is set aside before this pool gets any room.
            room = int(_MAX_FRACTION * (avail + held + other.nbytes())) - other.projected_bytes()
        if full > room:
            kind = "page-locked " if self.pinned else ""
            raise HostPoolError(
                f"the dense host buffer pool needs {self.count} buffers x {_gib(nbytes)} = "
                f"{_gib(full)} of {kind}host memory (one per decoded corpus file that "
                f"can be in flight: 2 x params.io_workers + 1), but only {_gib(avail)} is "
                f"available and the pool may take {int(_MAX_FRACTION * 100)}% of it. Lower "
                "params.io_workers, or use a node with more memory.")
        if not self._all:
            logger.info("dense host pool: up to %d %sbuffers of %s (%s in all, %s available)",
                        self.count, "page-locked " if self.pinned else "", _gib(nbytes),
                        _gib(full), _gib(avail))

    def _take_free(self, need: int) -> _Slot | None:
        """The smallest free slot that fits `need`, else the largest free one
        (to be replaced), else None."""
        if not self._free:
            return None
        fits = [s for s in self._free if s.nbytes >= need]
        slot = min(fits, key=lambda s: s.nbytes) if fits else max(self._free, key=lambda s: s.nbytes)
        self._free.remove(slot)
        return slot

    def _retire(self, slot: _Slot, events: list) -> None:
        with self._cond:
            if self._closed:
                return
            self._retiring.append((slot, list(events)))
            self._reap()
            self._cond.notify_all()

    def _reap(self) -> None:
        """Move every retiring slot whose reads have all completed to the
        free list (poisoning it first in poison mode). Holds the lock."""
        still = deque()
        for slot, events in self._retiring:
            if all(ev.query() for ev in events):
                if self.poison:
                    slot.bytes.fill(0xFF)
                self._free.append(slot)
            else:
                still.append((slot, events))
        self._retiring = still

    def close(self, sync=None) -> None:
        """Wake every waiting reader with an error and drop the buffers.
        `sync` (e.g. `torch.cuda.synchronize`) runs first when buffers are
        page-locked, so no copy still reads one when it is unregistered."""
        with self._cond:
            if self._closed:
                return
            self._closed = True
            slots = list(self._all)
            self._all.clear()
            self._free, self._retiring = [], deque()
            self._cond.notify_all()
        if self.pinned and sync is not None:
            try:
                sync()
            except Exception as exc:  # noqa: BLE001 - cleanup path
                logger.warning("dense host pool: device sync before unregistering failed: %r", exc)
        # A buffer still checked out (a failed run's) is unregistered too; its
        # memory stays mapped while an array still views it.
        for s in slots:
            s.drop()
