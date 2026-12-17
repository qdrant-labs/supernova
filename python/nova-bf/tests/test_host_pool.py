"""The dense host buffer pool (`nova_bf.host_pool`) and in-place compaction.

Unit tests drive `DenseHostPool` with fake CUDA events: a released buffer is
given out again only once every copy recorded on it has completed, never
earlier, and a full pool makes a reader wait rather than over-allocate. The
run tests push many uneven files through a pool of three buffers (one reader)
and require results bit-identical to the same run with a fresh array per file
(the code before the pool) and to a pyarrow-decoded run, with and without
poison mode (every buffer filled with NaN the moment it becomes reusable).
GPU twins of the run tests are at the end; they run only with CUDA.
"""

from __future__ import annotations

import os
import threading
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nova_bf import host_pool
from nova_bf.host_pool import DenseHostPool

MiB = 1 << 20


class FakeEvent:
    """A CUDA event stand-in: done once `finish` (or `synchronize`) ran."""

    def __init__(self, done=False):
        self.done = done
        self.synced = 0

    def query(self):
        return self.done

    def synchronize(self):
        self.synced += 1
        self.done = True

    def finish(self):
        self.done = True


def _pool(count, **kw):
    kw.setdefault("available", 1 << 40)
    kw.setdefault("poison", False)
    return DenseHostPool(count, **kw)


# --------------------------------------------------------------- pool unit


def test_released_buffer_is_reused_and_views_its_memory():
    p = _pool(2)
    a = p.acquire(3 * MiB)
    arr = a.array((3, MiB // 4), np.float32)
    arr[:] = 1.5
    addr = arr.ctypes.data
    a.release()
    b = p.acquire(2 * MiB)
    assert b.array((2, MiB // 4), np.float32).ctypes.data == addr
    assert p.counters_snapshot()["reused"] == 1 and p.counters_snapshot()["created"] == 1
    assert b.capacity >= 3 * MiB


def test_a_larger_file_grows_a_buffer():
    p = _pool(1)
    a = p.acquire(1 * MiB)
    small = a.capacity
    a.release()
    b = p.acquire(small + 1)
    assert b.capacity > small
    arr = b.array((small + 1,), np.uint8)
    arr[:] = 7                      # the whole file fits
    c = p.counters_snapshot()
    assert c["grown"] == 1 and c["created"] == 1 and p.usage()["buffers"] == 1



class FakeCudart:
    """`cudaHostRegister`/`cudaHostUnregister` stand-in recording addresses."""

    def __init__(self):
        self.registered = set()
        self.unregistered = []

    def cudaHostRegister(self, addr, nbytes, flags):
        self.registered.add(addr)
        return 0

    def cudaHostUnregister(self, addr):
        self.unregistered.append(addr)
        return 0


def test_quiesce_waits_for_pending_reads_and_frees_every_buffer():
    """A scan ends with buffers released but their copies pending: quiesce
    waits for each copy, poisons and frees every buffer, and the next scan
    starts with fresh counters on the same buffers."""
    p = _pool(2, poison=True)
    a, b = p.acquire(MiB), p.acquire(MiB)
    a.array((MiB // 4,), np.float32)[:] = 1.0
    evs = [FakeEvent(), FakeEvent()]
    a.record_read(evs[0])
    b.record_read(evs[1])
    a.release()
    b.release()
    assert p.quiesce()
    assert all(ev.synced == 1 for ev in evs)
    assert p.usage()["carried_over"] is False
    p.begin_scan(2)
    u = p.usage()
    assert u["carried_over"] is True and u["buffers"] == 2
    assert (u["created"], u["grown"], u["reused"], u["wait_s"]) == (0, 0, 0, 0.0)
    c = p.acquire(MiB)
    assert np.isnan(c.array((MiB // 4,), np.float32)).all()
    assert p.counters_snapshot()["reused"] == 1 and p.counters_snapshot()["created"] == 0


def test_quiesce_refuses_a_pool_with_a_buffer_still_out():
    p = _pool(2)
    a = p.acquire(MiB)
    p.acquire(MiB).release()
    assert not p.quiesce()
    a.release()
    assert p.quiesce()
    p.close()
    assert not p.quiesce()


def test_process_pool_close_unregisters_every_buffer():
    """The idle process pool (what atexit closes) is unregistered and
    unmapped in full by `close_dense_host_pool`."""
    from nova_bf import compute as cp

    rt = FakeCudart()
    p = DenseHostPool(3, cudart=rt, available=1 << 40, poison=False)
    bufs = [p.acquire(MiB) for _ in range(3)]
    for b in bufs:
        b.release()
    cp._finish_dense_host_pool(p, (True, "cuda", False), True, "cpu")
    assert cp._IDLE_DENSE_POOL == [((True, "cuda", False), p)] and not p.closed
    assert not rt.unregistered
    cp.close_dense_host_pool()
    assert p.closed and cp._IDLE_DENSE_POOL == []
    assert len(rt.registered) == 3 and sorted(rt.unregistered) == sorted(rt.registered)
    cp.close_dense_host_pool()          # nothing left: a no-op
    assert len(rt.unregistered) == 3


def test_a_scan_that_does_not_end_normally_closes_its_pool():
    """A failed scan (or one that left a buffer out) never hands its pool on."""
    from nova_bf import compute as cp

    rt = FakeCudart()
    p = DenseHostPool(2, cudart=rt, available=1 << 40, poison=False)
    p.acquire(MiB).release()
    cp._finish_dense_host_pool(p, (True, "cuda", False), False, "cpu")
    assert p.closed and cp._IDLE_DENSE_POOL == [] and len(rt.unregistered) == 1
    q = DenseHostPool(2, cudart=rt, available=1 << 40, poison=False)
    q.acquire(MiB)                      # still checked out
    cp._finish_dense_host_pool(q, (True, "cuda", False), True, "cpu")
    assert q.closed and cp._IDLE_DENSE_POOL == [] and len(rt.unregistered) == 2



def test_prepare_regrows_buffers_smaller_than_the_largest_file():
    """A scan can end with a free buffer smaller than its largest file (the
    pool replaces only the buffer it hands out): quiesce only reports it,
    `prepare_next_scan` regrows it, so the next scan never grows one."""
    p = _pool(2)
    a, b = p.acquire(MiB), p.acquire(4 * MiB)
    a.release()
    b.release()
    assert p.quiesce()
    assert p.regrow_pending() == 1 and p.usage()["regrow_pending"] == 1
    assert p.usage()["regrown"] == 0
    p.prepare_next_scan()
    assert all(s.nbytes >= 4 * MiB for s in p._all) and len(p._all) == 2
    assert p.usage()["regrown"] == 1 and p.usage()["grown"] == 0
    assert p.regrow_pending() == 0
    p.begin_scan(2)
    for _ in range(3):
        bufs = [p.acquire(4 * MiB), p.acquire(4 * MiB)]
        for x in bufs:
            x.release()
    assert p.counters_snapshot() == {"wait_s": 0.0, "created": 0, "grown": 0, "reused": 6,
                                     "regrown": 0}


def test_begin_scan_takes_the_new_count_and_drops_surplus_buffers():
    rt = FakeCudart()
    p = DenseHostPool(5, cudart=rt, available=1 << 40, poison=False)
    bufs = [p.acquire(MiB) for _ in range(5)]
    for x in bufs:
        x.release()
    assert p.quiesce()
    p.begin_scan(3)
    u = p.usage()
    assert u["buffers_max"] == 3 and u["buffers"] == 3 and u["carried_over"] is True
    assert len(rt.unregistered) == 2
    p.begin_scan(7)
    assert p.usage()["buffers_max"] == 7 and p.usage()["buffers"] == 3
    p.close()
    assert sorted(rt.unregistered) == sorted(rt.registered)


def test_a_pool_without_buffers_is_not_carried_over():
    p = _pool(2)
    assert p.quiesce()
    p.begin_scan(2)
    assert p.usage()["carried_over"] is False


def test_an_escaped_registered_slot_is_unregistered_when_collected():
    """Last resort: a page-locked slot that never went through `close` is
    unregistered when it is garbage collected, before its mapping can go."""
    import gc

    rt = FakeCudart()
    p = DenseHostPool(2, cudart=rt, available=1 << 40, poison=False)
    p.acquire(MiB).release()
    assert len(rt.registered) == 1 and not rt.unregistered
    del p
    gc.collect()
    assert rt.unregistered == list(rt.registered)


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded")
def test_forked_child_collecting_an_unclosed_pool_unregisters_nothing():
    """A forked child dropping the last reference to the parent's unclosed
    pool must not unregister the parent's memory (the slots' pid guard)."""
    import gc

    rt = FakeCudart()
    p = DenseHostPool(2, cudart=rt, available=1 << 40, poison=False)
    p.acquire(MiB).release()
    pid = os.fork()
    if pid == 0:  # child
        code = 1
        try:
            del p
            gc.collect()
            code = 0 if not rt.unregistered else 2
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert not rt.unregistered
    p.close()
    assert len(rt.unregistered) == 1


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded")
def test_forked_child_neither_sees_nor_unregisters_the_parents_pool():
    from nova_bf import compute as cp

    rt = FakeCudart()
    p = DenseHostPool(2, cudart=rt, available=1 << 40, poison=False)
    p.acquire(MiB).release()
    cp._finish_dense_host_pool(p, (True, "cuda", False), True, "cpu")
    assert cp._IDLE_DENSE_POOL
    pid = os.fork()
    if pid == 0:  # child
        code = 1
        try:
            if not cp._IDLE_DENSE_POOL:
                p.close()               # the inherited object, as a stray close would
                code = 0 if not rt.unregistered else 2
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert cp._IDLE_DENSE_POOL and not rt.unregistered and not p.closed


def test_buffer_waits_for_its_recorded_copies_before_reuse():
    """count=1: the second acquire must wait for the first buffer's copy
    event, and gets it only after the event completed."""
    p = _pool(1)
    a = p.acquire(MiB)
    ev = FakeEvent()
    a.record_read(ev)
    a.release()
    got = p.acquire(MiB)            # waits on the event (synchronize), then reuses
    assert ev.synced == 1 and ev.done
    assert p.counters_snapshot()["reused"] == 1


def test_retiring_buffer_is_not_handed_out_while_a_new_one_fits():
    p = _pool(2)
    a = p.acquire(MiB)
    addr = a.array((MiB,), np.uint8).ctypes.data
    ev = FakeEvent()
    a.record_read(ev)
    a.release()
    b = p.acquire(MiB)              # room for a second buffer: no waiting
    assert ev.synced == 0
    assert b.array((MiB,), np.uint8).ctypes.data != addr
    ev.finish()
    b.release()
    c = p.acquire(MiB)              # now the first is reusable
    assert p.counters_snapshot()["reused"] == 1
    c.release()


def test_full_pool_blocks_until_release():
    p = _pool(1)
    a = p.acquire(MiB)
    out = {}

    def reader():
        out["buf"] = p.acquire(MiB)

    t = threading.Thread(target=reader)
    t.start()
    time.sleep(0.1)
    assert t.is_alive(), "acquired a buffer that was still checked out"
    a.release()
    t.join(5)
    assert not t.is_alive() and out["buf"] is not None
    assert p.counters_snapshot()["wait_s"] > 0


def test_close_wakes_a_waiting_reader_with_an_error():
    p = _pool(1)
    p.acquire(MiB)
    err = {}

    def reader():
        try:
            p.acquire(MiB)
        except RuntimeError as e:
            err["e"] = e

    t = threading.Thread(target=reader)
    t.start()
    time.sleep(0.05)
    p.close()
    t.join(5)
    assert "closed" in str(err["e"])


def test_poison_fills_a_buffer_when_it_becomes_reusable():
    p = _pool(1, poison=True)
    a = p.acquire(MiB)
    v = a.array((MiB // 4,), np.float32)
    v[:] = 1.0
    ev = FakeEvent()
    a.record_read(ev)
    a.release()
    # Not yet reusable: still the data the copy may be reading.
    assert np.all(v == 1.0)
    ev.finish()
    b = p.acquire(MiB)
    w = b.array((MiB // 4,), np.float32)
    assert np.isnan(w).all()
    assert np.isnan(b.array((MiB // 2,), np.float16)).all()


def test_poison_env_switch(monkeypatch):
    monkeypatch.setenv("NOVA_BF_HOST_POOL_POISON", "1")
    assert DenseHostPool(1, available=1 << 40).poison is True
    monkeypatch.setenv("NOVA_BF_HOST_POOL_POISON", "0")
    assert DenseHostPool(1, available=1 << 40).poison is False


def test_released_buffer_refuses_further_use():
    p = _pool(1)
    a = p.acquire(MiB)
    a.release()
    for call in (lambda: a.array((1,), np.uint8), lambda: a.record_read(FakeEvent()),
                 a.release):
        with pytest.raises(RuntimeError, match="after release"):
            call()


def test_array_larger_than_the_buffer_is_refused():
    p = _pool(1)
    a = p.acquire(MiB)
    with pytest.raises(ValueError, match="do not fit"):
        a.array((a.capacity + 1,), np.uint8)


def test_pool_that_does_not_fit_in_memory_is_refused():
    p = DenseHostPool(9, available=10 * MiB, poison=False)
    with pytest.raises(host_pool.HostPoolError, match=r"9 buffers .*params\.io_workers"):
        p.acquire(4 * MiB)
    # Nothing was created; a pool that fits works.
    assert p.usage()["buffers"] == 0
    assert DenseHostPool(2, available=64 * MiB, poison=False).acquire(4 * MiB)


def test_size_check_counts_the_pools_own_buffers_as_available():
    """Growing replaces a buffer: memory the pool already holds is its own."""
    avail = {"n": 64 * MiB}
    p = DenseHostPool(2, available=lambda: avail["n"], poison=False)
    a = p.acquire(10 * MiB)
    a.release()
    avail["n"] -= p.nbytes()        # what MemAvailable would now say
    b = p.acquire(20 * MiB)         # 2 x ~22 MiB <= 0.8 x (avail + held)
    assert b.capacity >= 20 * MiB


def test_concurrent_readers_never_share_a_buffer():
    p = _pool(3)
    owners: dict[int, int] = {}
    lock = threading.Lock()
    errors = []

    def reader(i):
        for _ in range(50):
            buf = p.acquire(MiB)
            addr = buf.array((1,), np.uint8).ctypes.data
            with lock:
                if addr in owners:
                    errors.append((i, addr))
                owners[addr] = i
            time.sleep(0.0005)
            with lock:
                del owners[addr]
            buf.release()

    ts = [threading.Thread(target=reader, args=(i,)) for i in range(5)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    assert not errors and p.usage()["buffers"] <= 3


# --------------------------------------------------------------- compaction


def _patterns(n):
    rng = np.random.default_rng(n)
    return {
        "all": np.ones(n, bool),
        "none": np.zeros(n, bool),
        "alternating": np.arange(n) % 2 == 0,
        "odd": np.arange(n) % 2 == 1,
        "first_only": np.arange(n) == 0,
        "last_only": np.arange(n) == n - 1,
        "first_and_last": (np.arange(n) == 0) | (np.arange(n) == n - 1),
        "drop_first": np.arange(n) > 0,
        "drop_last": np.arange(n) < n - 1,
        "random": rng.random(n) < 0.3,
        "long_runs": (np.arange(n) // 7) % 3 != 1,
    }


@pytest.mark.parametrize("n", [1, 2, 9, 257])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("block_rows", [1, 3, 64, None])
def test_in_place_compaction_matches_the_gather(monkeypatch, n, dtype, block_rows):
    from nova_bf import compute as cp

    dim = 5
    if block_rows is not None:
        # Small scratch blocks: many blocks, sources overlapping destinations.
        monkeypatch.setattr(cp, "_COMPACT_BLOCK_BYTES", block_rows * dim * np.dtype(dtype).itemsize)
        monkeypatch.setattr(cp._COMPACT_SCRATCH, "buf", None, raising=False)
    for name, keep in _patterns(n).items():
        a = np.random.default_rng(1).standard_normal((n, dim)).astype(dtype)
        want_rows = np.flatnonzero(keep)
        want = a[want_rows].copy()            # the gather the old compaction did
        b, orig = cp.DenseCorpusBatch(a).compact(keep)
        np.testing.assert_array_equal(orig, want_rows)
        assert b.arr.tobytes() == want.tobytes(), name
        assert b.arr.shape == (len(want_rows), dim)
        # in the same memory, at its front
        assert b.arr.size == 0 or b.arr.ctypes.data == a.ctypes.data


@pytest.mark.parametrize("rows", [[0, 2, 6], [1, 5, 9], [-1, 2]])
def test_in_place_compaction_refuses_rows_out_of_range(rows):
    """The gather clamps; the compaction must raise instead, as `arr[rows]` did."""
    from nova_bf import compute as cp

    a = np.arange(12, dtype=np.float32).reshape(6, 2)
    before = a.copy()
    with pytest.raises(IndexError, match="6 rows"):
        cp.compact_rows_in_place(a, np.array(rows, dtype=np.int64))
    np.testing.assert_array_equal(a, before)  # nothing moved


# --- host memory available: cgroup v2 limits ----------------------------------


def _fake_host(tmp_path, cgroup_line, levels, mem_available_kib=32 << 20):
    """A fake /proc (meminfo + self/cgroup) and cgroup v2 mount; `levels` maps a
    cgroup path ("" for the root) to (memory.max, memory.current[, memory.stat])
    strings, None to leave that file out."""
    proc, cg = tmp_path / "proc", tmp_path / "cgroup"
    (proc / "self").mkdir(parents=True)
    (proc / "meminfo").write_text(f"MemTotal: 99999999 kB\nMemAvailable: {mem_available_kib} kB\n")
    if cgroup_line is not None:
        (proc / "self" / "cgroup").write_text(cgroup_line)
    cg.mkdir()
    for path, (mx, cur, *stat) in levels.items():
        d = cg / path if path else cg
        d.mkdir(parents=True, exist_ok=True)
        if stat and stat[0] is not None:
            (d / "memory.stat").write_text(stat[0])
        if mx is not None:
            (d / "memory.max").write_text(mx + "\n")
        if cur is not None:
            (d / "memory.current").write_text(cur + "\n")
    return str(proc), str(cg)


GiB = 1 << 30


def test_memory_available_uses_the_process_cgroup_limit(tmp_path):
    """A limit on the process's own (nested) cgroup bounds the answer even
    though the mount root has no limit file."""
    path = "user.slice/user-1000.slice/user@1000.service/app.slice/run-x.scope"
    proc, cg = _fake_host(tmp_path, f"0::/{path}\n", {
        "": (None, None),
        "user.slice": ("max", str(5 * GiB)),
        path: (str(1 * GiB), str(GiB // 4)),
    })
    assert host_pool.host_memory_available(proc, cg) == GiB - GiB // 4


def test_memory_available_takes_the_tightest_ancestor(tmp_path):
    proc, cg = _fake_host(tmp_path, "0::/a/b/c\n", {
        "a": (str(4 * GiB), str(1 * GiB)),        # 3 GiB room
        "a/b": (str(10 * GiB), str(9 * GiB)),     # 1 GiB room: the tightest
        "a/b/c": ("max", str(GiB)),
    })
    assert host_pool.host_memory_available(proc, cg) == GiB


def test_memory_available_never_exceeds_mem_available(tmp_path):
    proc, cg = _fake_host(tmp_path, "0::/a\n", {"a": (str(64 * GiB), "0")},
                          mem_available_kib=2 << 20)
    assert host_pool.host_memory_available(proc, cg) == 2 * GiB


def test_memory_available_root_limit_still_read(tmp_path):
    """No cgroup line (or `0::/`, as inside a container): the mount root's own
    files, as before."""
    for line in (None, "0::/\n"):
        sub = tmp_path / ("none" if line is None else "root")
        sub.mkdir()
        proc, cg = _fake_host(sub, line, {"": (str(3 * GiB), str(GiB))})
        assert host_pool.host_memory_available(proc, cg) == 2 * GiB


def test_memory_available_does_not_count_reclaimable_page_cache(tmp_path):
    """inactive_file (reclaimable page cache) is not used memory; without
    memory.stat, or without the field, all of memory.current counts."""
    stat = f"anon 1000\nfile {GiB}\nactive_file 5\ninactive_file {GiB // 2}\n"
    for name, st, want in (("stat", stat, 2 * GiB - (GiB + GiB // 4 - GiB // 2)),
                           ("nostat", None, 2 * GiB - (GiB + GiB // 4)),
                           ("nofield", "anon 1000\nactive_file 5\n",
                            2 * GiB - (GiB + GiB // 4))):
        sub = tmp_path / name
        sub.mkdir()
        proc, cg = _fake_host(sub, "0::/a\n", {"a": (str(2 * GiB), str(GiB + GiB // 4), st)})
        assert host_pool.host_memory_available(proc, cg) == want, name


def test_memory_available_is_never_negative(tmp_path):
    """Usage above the limit leaves zero room, not a negative amount."""
    proc, cg = _fake_host(tmp_path, "0::/a\n", {"a": (str(GiB), str(GiB + 4096))})
    assert host_pool.host_memory_available(proc, cg) == 0


def test_memory_available_without_any_cgroup_limit(tmp_path):
    proc, cg = _fake_host(tmp_path, "0::/a\n", {"": (None, None), "a": ("max", "123")})
    assert host_pool.host_memory_available(proc, cg) == 32 * GiB
    # Nothing readable at all: None (the size check is then skipped).
    assert host_pool.host_memory_available(str(tmp_path / "nope"), str(tmp_path / "nope")) is None


def test_memory_available_inside_a_real_systemd_scope():
    """Optional: a real `systemd-run --user --scope -p MemoryMax=1G` scope must
    report at most 1 GiB, whatever the host has free, and page cache from a
    file written inside the scope must not count against it."""
    import os
    import shutil
    import subprocess
    import sys
    import tempfile

    if shutil.which("systemd-run") is None:
        pytest.skip("no systemd-run")
    # On a disk-backed filesystem: tmpfs pages (often /tmp) are shared memory,
    # not reclaimable page cache.
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    os.makedirs(cache, exist_ok=True)
    work = tempfile.mkdtemp(prefix="nova_bf_host_pool_", dir=cache)
    big = os.path.join(work, "cache.bin")
    code = ("import os\n"
            f"with open({str(big)!r}, 'wb') as fh:\n"
            "    for _ in range(600):\n"
            "        fh.write(os.urandom(1 << 20))\n"
            "from nova_bf import host_pool; print(host_pool.host_memory_available())")
    try:
        r = subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=1G",
                            sys.executable, "-c", code], capture_output=True, text=True,
                           timeout=60)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if r.returncode != 0:
        pytest.skip(f"systemd-run --user --scope unavailable: {r.stderr.strip()[:200]}")
    got = int(r.stdout.strip().splitlines()[-1])
    # 600 MiB of fresh page cache in a 1 GiB scope: still most of the limit.
    assert 0.6 * GiB < got <= GiB


def test_pinned_buffers_are_registered_portable():
    """cudaHostRegisterPortable (1): the registration holds in every CUDA
    context, not only the registering thread's."""

    class FakeCudart:
        def __init__(self):
            self.calls = []

        def cudaHostRegister(self, addr, nbytes, flags):
            self.calls.append(("register", nbytes, flags))
            return 0

        def cudaHostUnregister(self, addr):
            self.calls.append(("unregister",))
            return 0

    rt = FakeCudart()
    p = DenseHostPool(1, cudart=rt, available=1 << 40)
    buf = p.acquire(MiB)
    assert buf.pinned
    assert rt.calls == [("register", buf.capacity, 1)]
    buf.release()
    p.close()
    assert rt.calls[-1] == ("unregister",)


def test_compacted_away_batch_refuses_to_transfer():
    torch = pytest.importorskip("torch")
    from nova_bf import compute as cp

    a = np.arange(12, dtype=np.float32).reshape(6, 2)
    old = cp.DenseCorpusBatch(a)
    new, _ = old.compact(np.array([0, 1, 0, 1, 0, 1], bool))
    assert torch.equal(new.transfer(0, 3, "cpu").Cb, torch.tensor([[2., 3.], [6., 7.], [10., 11.]]))
    with pytest.raises(RuntimeError, match="compacted in place"):
        old.transfer(0, 2, "cpu")


def test_batch_refuses_to_transfer_after_its_buffer_is_released():
    pytest.importorskip("torch")
    from nova_bf import compute as cp

    p = _pool(1)
    buf = p.acquire(MiB)
    arr = buf.array((4, 2), np.float32)
    arr[:] = 1
    b = cp.DenseCorpusBatch(arr, buf)
    b.transfer(0, 4, "cpu")
    buf.release()
    with pytest.raises(RuntimeError, match="released"):
        b.transfer(0, 4, "cpu")


def test_cpu_slices_never_alias_the_pool_buffer():
    """On the CPU `.to` would hand back the pool's own memory; the slice
    scored must be a copy, so the buffer's reuse cannot reach it."""
    torch = pytest.importorskip("torch")
    from nova_bf import compute as cp

    p = _pool(1)
    buf = p.acquire(MiB)
    arr = buf.array((4, 2), np.float32)
    arr[:] = 3
    sl = cp.DenseCorpusBatch(arr, buf).transfer(0, 4, "cpu")
    arr[:] = np.nan
    assert torch.equal(sl.Cb, torch.full((4, 2), 3.0))


# --------------------------------------------------------------- runs

DIM = 8
N_Q = 6
# Uneven files; c05 is larger than every file before it, so a buffer grows.
# c08 is empty: it is read without a buffer.
ROWS = [40, 13, 1, 57, 22, 140, 9, 33, 0, 64, 5, 71]
NONEMPTY = sum(1 for n in ROWS if n)


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    rng = np.random.default_rng(23)
    tmp = tmp_path_factory.mktemp("host_pool")
    cdir = tmp / "corpus"
    cdir.mkdir()
    g = 0
    for fi, n in enumerate(ROWS):
        dtype = np.float16 if fi % 3 == 1 else np.float32
        v = rng.standard_normal((n, DIM)).astype(dtype)
        vt = pa.float16() if dtype == np.float16 else pa.float32()
        pq.write_table(pa.table({
            "emb": pa.FixedSizeListArray.from_arrays(pa.array(v.reshape(-1), type=vt), DIM),
            "id": pa.array([str(g + r) for r in range(n)], pa.string()),
            "lang": pa.array(["eng" if (g + r) % 3 else "fra" for r in range(n)], pa.string()),
        }), str(cdir / f"c{fi:02d}.parquet"), row_group_size=16)
        g += n
    qpath = tmp / "q.parquet"
    q = rng.standard_normal((N_Q, DIM)).astype(np.float32)
    pq.write_table(pa.table({
        "emb": pa.array(q.tolist(), pa.list_(pa.float32(), DIM)),
        "qid": pa.array([str(i) for i in range(N_Q)]),
        "qlang": pa.array(["eng", "fra"] * (N_Q // 2)),
    }), str(qpath))
    return dict(tmp=tmp, cdir=cdir, qpath=qpath)


SEARCHES = {
    # no filter: whole files, coalesced (batch size set)
    "plain": "  - {name: s, vector_type: dense, metric: cosine, k: 7}\n",
    # a uniform filter: compacted in place, then coalesced across files
    "static": ("  - name: s\n    vector_type: dense\n    metric: dot\n    k: 7\n"
               "    filter: {must: [{field: lang, match: eng}]}\n"),
    # a per-query filter: compacted in place, scored file by file
    "per_query": ("  - name: s\n    vector_type: dense\n    metric: euclidean\n    k: 7\n"
                  "    filter: {must: [{field: lang, match_from_query: qlang}]}\n"),
}


def _run(ds, tag, searches, *, device=None, dense_native=True, batch=24, io_workers=1):
    from nova_bf.compute import run_compute
    from nova_bf.config import load_config

    out = ds["tmp"] / tag
    out.mkdir(exist_ok=True)
    p = ds["tmp"] / f"{tag}.yaml"
    p.write_text(f"""
corpus: {{path: {ds["cdir"]}, dense_column: emb, id_column: id}}
queries: {{path: {ds["qpath"]}, dense_column: emb, id_column: qid}}
output: {{path: {out}}}
params: {{io_workers: {io_workers}, dense_batch_size: {batch}, rust_fetch_dense: {str(dense_native).lower()}}}
searches:
{searches}""")
    # run_compute picks its device itself; NOVA_BF_DEVICE pins it for this run.
    old = os.environ.get("NOVA_BF_DEVICE")
    if device is not None:
        os.environ["NOVA_BF_DEVICE"] = device
    try:
        paths = run_compute(load_config(str(p)))
    finally:
        if device is not None:
            if old is None:
                os.environ.pop("NOVA_BF_DEVICE", None)
            else:
                os.environ["NOVA_BF_DEVICE"] = old
    return {n: pq.read_table(x).to_pydict() for n, x in paths.items()}


def _identical(got, want):
    assert got.keys() == want.keys()
    for name in want:
        g, w = got[name], want[name]
        assert g["query_id"] == w["query_id"]
        assert g["hit_ids"] == w["hit_ids"], name
        for gs, ws in zip(g["hit_scores"], w["hit_scores"]):
            gs = np.asarray(gs, np.float32)
            assert not np.isnan(gs).any(), "a NaN leaked into the results"
            np.testing.assert_array_equal(gs.view(np.uint32), np.asarray(ws, np.float32).view(np.uint32))


@pytest.fixture
def pool_spy(monkeypatch):
    """Records each run's pool usage and every buffer acquired."""
    from nova_bf import compute as cp

    seen = {"usage": [], "acquired": 0}
    real = cp._dense_host_pool

    def spy(*a, **kw):
        pool, key = real(*a, **kw)
        if pool is not None and "acquire" not in vars(pool):
            acq = pool.acquire

            def counted(n):
                seen["acquired"] += 1
                return acq(n)
            pool.acquire = counted
        return pool, key

    monkeypatch.setattr(cp, "_dense_host_pool", spy)
    return seen


@pytest.mark.parametrize("kind", sorted(SEARCHES))
@pytest.mark.parametrize("poison", [False, True])
def test_pooled_run_is_identical_to_fresh_arrays_and_pyarrow(ds, monkeypatch, pool_spy, kind, poison):
    """One reader (pool of 3 buffers) through 12 uneven files: every buffer is
    reused many times, one grows, and the answer is bit-for-bit the one a
    fresh array per file (the code before the pool) and a pyarrow decode
    give. Poison mode shows any early reuse as NaN."""
    from nova_bf import compute as cp

    monkeypatch.setenv("NOVA_BF_HOST_POOL_POISON", "1" if poison else "0")
    # Buffers sized to these tiny files, so a larger file has to grow one.
    monkeypatch.setattr(host_pool, "_ALIGN", 256)
    got = _run(ds, f"pool_{kind}_{poison}", SEARCHES[kind])
    usage = cp._DENSE_POOL_USAGE
    assert usage["buffers_max"] == 3 and usage["buffers"] <= 3 and usage["poison"] is poison
    assert usage["grown"] >= 1, "no file outgrew a buffer: the growth path was not run"
    assert usage["created"] + usage["grown"] + usage["reused"] == pool_spy["acquired"] == NONEMPTY
    assert usage["reused"] >= NONEMPTY - 3 - usage["grown"]

    # The code before the pool: a fresh array per file.
    with monkeypatch.context() as m:
        m.setattr(cp, "_dense_host_pool", lambda *a, **k: (None, None))
        fresh = _run(ds, f"fresh_{kind}_{poison}", SEARCHES[kind])
    arrow = _run(ds, f"arrow_{kind}_{poison}", SEARCHES[kind], dense_native=False)
    _identical(got, fresh)
    _identical(got, arrow)


def test_nonfinite_value_in_a_filtered_out_row_still_fails_the_run(ds, tmp_path):
    """The reader checks every decoded value, before any filter: a NaN in a
    row the filter drops fails the run as the pyarrow path does, with the
    same message."""
    from nova_bf.compute import run_compute
    from nova_bf.config import load_config

    cdir = tmp_path / "corpus"
    cdir.mkdir()
    v = np.random.default_rng(5).standard_normal((20, DIM)).astype(np.float32)
    v[13, 2] = np.nan                         # row 13 is "fra": filtered out
    pq.write_table(pa.table({
        "emb": pa.FixedSizeListArray.from_arrays(pa.array(v.reshape(-1)), DIM),
        "id": pa.array([str(i) for i in range(20)]),
        "lang": pa.array(["fra" if i == 13 else "eng" for i in range(20)]),
    }), str(cdir / "c.parquet"))
    msgs = {}
    for native in (True, False):
        out = tmp_path / f"out_{native}"
        out.mkdir()
        p = tmp_path / f"c_{native}.yaml"
        p.write_text(f"""
corpus: {{path: {cdir}, dense_column: emb, id_column: id}}
queries: {{path: {ds["qpath"]}, dense_column: emb, id_column: qid}}
output: {{path: {out}}}
params: {{io_workers: 1, rust_fetch_dense: {str(native).lower()}}}
searches:
{SEARCHES["static"]}""")
        with pytest.raises(RuntimeError, match=r"NaN/inf vector values \(rows 13;") as ei:
            run_compute(load_config(str(p)))
        msgs[native] = str(ei.value)
    assert msgs[True] == msgs[False]


def test_a_pool_too_large_for_the_host_stops_the_run(ds, monkeypatch):
    """Not a silent per-file fallback to pyarrow: the run fails, naming the
    pool's size and the memory available."""
    monkeypatch.setattr(host_pool, "host_memory_available", lambda: 4096)
    with pytest.raises(RuntimeError, match=r"dense host buffer pool needs 3 buffers"):
        _run(ds, "too_large", SEARCHES["plain"])


def test_native_dense_skips_the_python_finite_pass(ds, monkeypatch):
    """With the reader checking, the dense vectors never go through
    `check_finite` again (it still runs for the queries)."""
    from nova_bf import compute as cp

    seen = []
    real = cp.check_finite

    def spy(arr, source, column, row_offsets=None):
        seen.append(source)
        return real(arr, source, column, row_offsets)

    monkeypatch.setattr(cp, "check_finite", spy)
    _run(ds, "no_py_check", SEARCHES["plain"])
    assert not [s for s in seen if s.startswith("corpus file")]
    seen.clear()
    _run(ds, "py_check", SEARCHES["plain"], dense_native=False)
    assert len([s for s in seen if s.startswith("corpus file")]) == len(ROWS)


def test_pool_buffers_are_released_after_each_file(ds, monkeypatch):
    """Every buffer a run takes is released (none leaks), each after its
    file was handed to the consumer."""
    from nova_bf import compute as cp

    events = []
    real_release = host_pool.HostBuffer.release

    def release(self):
        events.append(("release", id(self)))
        return real_release(self)

    monkeypatch.setattr(host_pool.HostBuffer, "release", release)
    real_acquire = DenseHostPool.acquire

    def acquire(self, n):
        b = real_acquire(self, n)
        events.append(("acquire", id(b)))
        return b

    monkeypatch.setattr(DenseHostPool, "acquire", acquire)
    _run(ds, "released", SEARCHES["per_query"])
    acq = [i for k, i in events if k == "acquire"]
    rel = [i for k, i in events if k == "release"]
    assert len(acq) == NONEMPTY and sorted(acq) == sorted(rel)
    assert cp._DENSE_POOL_USAGE["buffers"] <= 3



def _idle_pool():
    from nova_bf import compute as cp

    return cp._IDLE_DENSE_POOL[0][1] if cp._IDLE_DENSE_POOL else None


@pytest.mark.parametrize("poison", [False, True])
def test_a_second_scan_reuses_the_pool(ds, monkeypatch, pool_spy, poison):
    """Two scans in one process: the second takes the first's buffers (none
    created or grown), reports them as carried over with its own counters, and
    its results are bit-for-bit those of fresh arrays per file, poison on or
    off."""
    _second_scan_reuses_the_pool(ds, monkeypatch, pool_spy, poison)


def _second_scan_reuses_the_pool(ds, monkeypatch, pool_spy, poison, device=None):
    from nova_bf import compute as cp

    monkeypatch.setenv("NOVA_BF_HOST_POOL_POISON", "1" if poison else "0")
    monkeypatch.setattr(host_pool, "_ALIGN", 256)
    first = _run(ds, f"reuse1_{poison}_{device}", SEARCHES["static"], device=device)
    u1 = dict(cp._DENSE_POOL_USAGE)
    pool = _idle_pool()
    assert pool is not None and u1["carried_over"] is False and u1["created"] >= 1
    assert u1["kept_for_next_scan"] is True and u1["regrown"] == 0
    # The end of run_compute (after the clock's `done`) regrew what was pending.
    assert pool.regrow_pending() == 0
    assert pool.counters_snapshot()["regrown"] == u1["regrow_pending"]
    addrs = {s.bytes.ctypes.data for s in pool._all}
    pool_spy["acquired"] = 0
    second = _run(ds, f"reuse2_{poison}_{device}", SEARCHES["static"], device=device)
    u2 = dict(cp._DENSE_POOL_USAGE)
    assert _idle_pool() is pool and not pool.closed
    assert u2["carried_over"] is True and u2["poison"] is poison
    assert u2["kept_for_next_scan"] is True
    # Every buffer the first scan kept is at least the largest file, so the
    # second grows none; it may still create the ones the first never needed.
    assert u2["grown"] == 0 and u2["created"] <= 3 - len(addrs)
    assert u2["created"] + u2["reused"] == pool_spy["acquired"] == NONEMPTY
    assert addrs <= {s.bytes.ctypes.data for s in pool._all}
    with monkeypatch.context() as m:
        m.setattr(cp, "_dense_host_pool", lambda *a, **k: (None, None))
        fresh = _run(ds, f"reuse_fresh_{poison}_{device}", SEARCHES["static"], device=device)
    _identical(first, fresh)
    _identical(second, fresh)


def test_an_incompatible_scan_replaces_the_pool(ds, monkeypatch):
    """A different poison mode: the idle pool is closed and the scan builds
    its own."""
    from nova_bf import compute as cp

    monkeypatch.setenv("NOVA_BF_HOST_POOL_POISON", "0")
    _run(ds, "replace1", SEARCHES["plain"])
    old = _idle_pool()
    assert old is not None
    monkeypatch.setenv("NOVA_BF_HOST_POOL_POISON", "1")
    _run(ds, "replace2", SEARCHES["plain"])
    new = _idle_pool()
    assert old.closed and new is not None and new is not old
    u = cp._DENSE_POOL_USAGE
    assert u["carried_over"] is False and u["created"] >= 1 and u["poison"] is True


def test_a_reused_pool_takes_each_scans_buffer_count(ds, monkeypatch):
    """io_workers 2 -> 1 -> 2: the same pool serves all three scans, holding
    no more buffers than the current scan allows."""
    monkeypatch.setenv("NOVA_BF_HOST_POOL_POISON", "0")
    _reused_pool_takes_each_scans_buffer_count(ds)


def _reused_pool_takes_each_scans_buffer_count(ds, device=None):
    from nova_bf import compute as cp

    want = _run(ds, f"count_fresh_{device}", SEARCHES["plain"], io_workers=2, device=device)
    pool = _idle_pool()
    _run(ds, f"count_fresh_again_{device}", SEARCHES["plain"], io_workers=2, device=device)
    for tag, workers, cap in (("count_down", 1, 3), ("count_up", 2, 5)):
        got = _run(ds, f"{tag}_{device}", SEARCHES["plain"], io_workers=workers, device=device)
        u = cp._DENSE_POOL_USAGE
        assert _idle_pool() is pool and u["carried_over"] is True
        assert u["buffers_max"] == pool.count == cap and u["buffers"] <= cap
        _identical(got, want)


def test_a_failed_scan_closes_the_pool_and_the_next_scan_works(ds, tmp_path, monkeypatch):
    """A scan that fails with a buffer checked out (a NaN in a file) closes
    the pool it took over; the next scan builds a new one and is correct."""
    from nova_bf import compute as cp
    from nova_bf.compute import run_compute
    from nova_bf.config import load_config

    monkeypatch.setenv("NOVA_BF_HOST_POOL_POISON", "1")
    first = _run(ds, "fail_before", SEARCHES["plain"])
    pool = _idle_pool()
    assert pool is not None
    cdir = tmp_path / "corpus"
    cdir.mkdir()
    v = np.random.default_rng(9).standard_normal((20, DIM)).astype(np.float32)
    v[4, 1] = np.nan
    pq.write_table(pa.table({
        "emb": pa.FixedSizeListArray.from_arrays(pa.array(v.reshape(-1)), DIM),
        "id": pa.array([str(i) for i in range(20)]),
    }), str(cdir / "c.parquet"))
    out = tmp_path / "out"
    out.mkdir()
    p = tmp_path / "c.yaml"
    p.write_text(f"""
corpus: {{path: {cdir}, dense_column: emb, id_column: id}}
queries: {{path: {ds["qpath"]}, dense_column: emb, id_column: qid}}
output: {{path: {out}}}
params: {{io_workers: 1, rust_fetch_dense: true}}
searches:
{SEARCHES["plain"]}""")
    with pytest.raises(RuntimeError, match=r"NaN/inf vector values"):
        run_compute(load_config(str(p)))
    assert pool.closed and _idle_pool() is None
    assert cp._DENSE_POOL_USAGE["carried_over"] is True
    after = _run(ds, "fail_after", SEARCHES["plain"])
    assert cp._DENSE_POOL_USAGE["carried_over"] is False and cp._DENSE_POOL_USAGE["created"] >= 1
    assert _idle_pool() is not None and _idle_pool() is not pool
    _identical(after, first)



AROUND = ["pool_fetch", "file_stats", "quiesce", "cleanup"]


@pytest.mark.parametrize("where", AROUND)
def test_a_scan_failing_around_the_pool_closes_it(ds, monkeypatch, where):
    """An exception while the scan takes over the kept pool (before the
    clock), from building the per-file stats, from quiesce itself, or from a
    cleanup step before the pool's turn: the run fails, the pool is closed
    (never left registered and unowned), the scan's precompile accounting is
    still finished, and the next scan works."""
    monkeypatch.setenv("NOVA_BF_HOST_POOL_POISON", "1")
    _scan_failing_around_the_pool_closes_it(ds, monkeypatch, where)


def _scan_failing_around_the_pool_closes_it(ds, monkeypatch, where, device=None):
    from nova_bf import compute as cp

    want = _run(ds, f"around_ok_{where}_{device}", SEARCHES["plain"], device=device)
    pool = _idle_pool()
    assert pool is not None

    def boom(*a, **k):
        raise RuntimeError(f"injected {where}")

    finished = []
    from nova_bf import precompile as _pc

    real_finish = _pc.finish

    def finish(*a, **k):
        finished.append(1)
        return real_finish(*a, **k)

    with monkeypatch.context() as m:
        m.setattr(_pc, "finish", finish)
        if where == "pool_fetch":
            m.setattr(DenseHostPool, "begin_scan", boom)
        elif where == "quiesce":
            m.setattr(DenseHostPool, "quiesce", boom)
        elif where == "file_stats":
            m.setattr(cp.file_stats, "FileStats", boom)
        else:
            m.setattr(cp.twopass, "release", boom)
        with pytest.raises(RuntimeError, match=f"injected {where}"):
            _run(ds, f"around_fail_{where}_{device}", SEARCHES["plain"], device=device)
    assert finished, "the failed scan never finished its precompile accounting"
    assert pool.closed and _idle_pool() is None
    assert cp._DENSE_POOL_USAGE.get("kept_for_next_scan", False) is False
    got = _run(ds, f"around_after_{where}_{device}", SEARCHES["plain"], device=device)
    assert _idle_pool() is not None and _idle_pool() is not pool
    _identical(got, want)


def test_a_failed_regrow_after_the_run_keeps_the_results(ds, monkeypatch, caplog):
    """The end-of-run regrow (after outputs and manifest) failing: a warning,
    the pool closed, the run's results returned as usual."""
    from nova_bf import compute as cp

    monkeypatch.setenv("NOVA_BF_HOST_POOL_POISON", "0")
    want = _run(ds, "regrow_ok", SEARCHES["plain"])
    seen = []

    def boom(self):
        seen.append(self)
        raise RuntimeError("injected regrow")

    monkeypatch.setattr(DenseHostPool, "regrow_pending", lambda self: 1)
    monkeypatch.setattr(DenseHostPool, "prepare_next_scan", boom)
    with caplog.at_level("WARNING", logger="nova_bf.compute"):
        got = _run(ds, "regrow_fail", SEARCHES["plain"])
    _identical(got, want)
    assert seen and seen[-1].closed and _idle_pool() is None
    assert any("could not ready it for the next scan" in r.getMessage() for r in caplog.records)


def test_a_regrow_interrupted_closes_the_pool_and_propagates(ds, monkeypatch):
    monkeypatch.setenv("NOVA_BF_HOST_POOL_POISON", "0")
    _run(ds, "regrow_int_ok", SEARCHES["plain"])
    pool = _idle_pool()

    def interrupt(self):
        raise KeyboardInterrupt

    from nova_bf import compute as cp

    monkeypatch.setattr(DenseHostPool, "regrow_pending", lambda self: 1)
    monkeypatch.setattr(DenseHostPool, "prepare_next_scan", interrupt)
    with pytest.raises(KeyboardInterrupt):
        cp._prepare_idle_dense_host_pool()
    assert pool.closed and _idle_pool() is None


# --------------------------------------------------------------- GPU (node)

def _has_cuda() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


cuda = pytest.mark.skipif(not _has_cuda(), reason="requires CUDA")


@cuda
@pytest.mark.parametrize("kind", sorted(SEARCHES))
@pytest.mark.parametrize("pinned", ["2", "0"])
def test_gpu_pooled_run_is_identical_with_poison(ds, monkeypatch, kind, pinned):
    """On the GPU with page-locked buffers (NOVA_BF_PINNED=2: copies straight
    from the pool, asynchronously) or pageable ones (0), with poison mode on:
    identical to a fresh-array run, no NaN, every buffer reused."""
    from nova_bf import compute as cp

    monkeypatch.setenv("NOVA_BF_PINNED", pinned)
    monkeypatch.setenv("NOVA_BF_HOST_POOL_POISON", "1")
    monkeypatch.setattr(host_pool, "_ALIGN", 256)
    # Small slices: many copies per file, so reuse races have room to show.
    got = _run(ds, f"gpu_pool_{kind}_{pinned}", SEARCHES[kind], device="cuda", batch=8)
    usage = cp._DENSE_POOL_USAGE
    assert usage["pinned"] is (pinned == "2") and usage["buffers"] <= 3
    if pinned == "2":
        assert cp.dense_transfer_usage()["pinned_slices"] > 0
    with monkeypatch.context() as m:
        m.setattr(cp, "_dense_host_pool", lambda *a, **k: (None, None))
        m.setenv("NOVA_BF_HOST_POOL_POISON", "0")
        fresh = _run(ds, f"gpu_fresh_{kind}_{pinned}", SEARCHES[kind], device="cuda", batch=8)
    _identical(got, fresh)


@cuda
def test_gpu_reuse_waits_for_the_copy_from_the_buffer():
    """A real page-locked buffer: a large async H2D is recorded on it, the
    buffer is released at once, and the pool (count 1) hands it out again
    only after the copy finished, so the device holds the original bytes
    even though poison overwrote the buffer on reuse."""
    import torch

    torch.cuda.init()
    p = DenseHostPool(1, cudart=torch.cuda.cudart(), poison=True)
    n = 64 * MiB // 4
    a = p.acquire(n * 4)
    host = a.array((n,), np.float32)
    host[:] = np.arange(n, dtype=np.float32)
    t = torch.from_numpy(host)
    dev = torch.empty(n, dtype=torch.float32, device="cuda")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(50_000_000)          # hold the stream so the copy is late
        dev.copy_(t, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(stream)
    a.record_read(ev)
    a.release()
    b = p.acquire(n * 4)                       # must wait for ev, then poisons
    assert ev.query()
    assert np.isnan(b.array((n,), np.float32)).all()
    torch.cuda.synchronize()
    assert torch.equal(dev.cpu(), torch.arange(n, dtype=torch.float32))
    b.release()
    p.close(sync=torch.cuda.synchronize)


@cuda
def test_gpu_a_second_scan_reuses_the_pool(ds, monkeypatch, pool_spy):
    """`test_a_second_scan_reuses_the_pool` with page-locked buffers on the
    GPU, poison on."""
    monkeypatch.setenv("NOVA_BF_PINNED", "2")
    _second_scan_reuses_the_pool(ds, monkeypatch, pool_spy, True, device="cuda")
    from nova_bf import compute as cp

    assert cp._DENSE_POOL_USAGE["pinned"] is True


@cuda
def test_gpu_a_reused_pool_takes_each_scans_buffer_count(ds, monkeypatch):
    monkeypatch.setenv("NOVA_BF_PINNED", "2")
    monkeypatch.setenv("NOVA_BF_HOST_POOL_POISON", "1")
    _reused_pool_takes_each_scans_buffer_count(ds, device="cuda")
    from nova_bf import compute as cp

    assert cp._DENSE_POOL_USAGE["pinned"] is True


@cuda
@pytest.mark.parametrize("where", AROUND)
def test_gpu_a_scan_failing_around_the_pool_closes_it(ds, monkeypatch, where):
    monkeypatch.setenv("NOVA_BF_PINNED", "2")
    monkeypatch.setenv("NOVA_BF_HOST_POOL_POISON", "1")
    _scan_failing_around_the_pool_closes_it(ds, monkeypatch, where, device="cuda")


# ------------------------------------------- two dense groups (compacted copy)

# An unfiltered search beside a filtered one: the filtered group's compacted
# rows are a copy (the unfiltered group scores the whole file).
SPLIT = SEARCHES["plain"] + SEARCHES["static"].replace("name: s\n", "name: f\n")


def _compact_copies(monkeypatch):
    """Each `compact_copy` result that moved rows: whether it is in a pool
    buffer, and each such buffer's release."""
    from nova_bf import compute as cp

    seen = {"pooled": 0, "pinned": 0, "pageable": 0, "released": 0}
    pooled = set()
    real = cp.DenseCorpusBatch.compact_copy
    real_release = host_pool.HostBuffer.release

    def compact_copy(self, keep, pool=None):
        out, rows = real(self, keep, pool)
        if out.arr is not self.arr:
            if out.buffer is None:
                seen["pageable"] += 1
            else:
                seen["pooled"] += 1
                seen["pinned"] += out.pinned
                pooled.add(id(out.buffer))
        return out, rows

    def release(self):
        if id(self) in pooled:
            pooled.discard(id(self))
            seen["released"] += 1
        return real_release(self)

    monkeypatch.setattr(host_pool.HostBuffer, "release", release)
    monkeypatch.setattr(cp.DenseCorpusBatch, "compact_copy", compact_copy)
    return seen


@pytest.mark.parametrize("poison", [False, True])
def test_compacted_copy_of_a_split_run_uses_pool_buffers(ds, monkeypatch, poison):
    """The filtered group's compacted rows are gathered into pool buffers,
    each released with its file; the results are bit-for-bit those of fresh
    arrays and of a pyarrow decode."""
    from nova_bf import compute as cp

    monkeypatch.setenv("NOVA_BF_HOST_POOL_POISON", "1" if poison else "0")
    monkeypatch.setattr(host_pool, "_ALIGN", 256)
    seen = _compact_copies(monkeypatch)
    got = _run(ds, f"split_pool_{poison}", SPLIT)
    assert seen["pooled"] > 0 and seen["pageable"] == 0
    assert seen["released"] == seen["pooled"]
    with monkeypatch.context() as m:
        m.setattr(cp, "_dense_host_pool", lambda *a, **k: (None, None))
        fresh = _run(ds, f"split_fresh_{poison}", SPLIT)
    arrow = _run(ds, f"split_arrow_{poison}", SPLIT, dense_native=False)
    _identical(got, fresh)
    _identical(got, arrow)


@cuda
def test_gpu_compacted_copy_of_a_split_run_uses_pinned_buffers(ds, monkeypatch):
    """As above with page-locked buffers on the GPU, poison on: the compacted
    copies take the pinned copy-stream path and are reused only after their
    copies ran."""
    from nova_bf import compute as cp

    monkeypatch.setenv("NOVA_BF_PINNED", "2")
    monkeypatch.setenv("NOVA_BF_HOST_POOL_POISON", "1")
    monkeypatch.setattr(host_pool, "_ALIGN", 256)
    seen = _compact_copies(monkeypatch)
    got = _run(ds, "gpu_split_pool", SPLIT, device="cuda", batch=8)
    assert seen["pooled"] > 0 and seen["pageable"] == 0
    assert seen["pinned"] == seen["released"] == seen["pooled"]
    with monkeypatch.context() as m:
        m.setattr(cp, "_dense_host_pool", lambda *a, **k: (None, None))
        fresh = _run(ds, "gpu_split_fresh", SPLIT, device="cuda", batch=8)
    _identical(got, fresh)


def test_compacted_copy_falls_back_to_pageable_memory():
    """A pool that cannot provide a buffer leaves the copy in pageable memory."""
    from nova_bf import compute as cp

    class Full:
        def acquire(self, n):
            raise host_pool.HostPoolError("no room")

    arr = np.arange(24, dtype=np.float32).reshape(6, 4)
    keep = np.array([True, False, True, True, False, True])
    got, rows = cp.DenseCorpusBatch(arr).compact_copy(keep, Full())
    assert got.buffer is None and np.array_equal(got.arr, arr[rows])
    pool = DenseHostPool(1, poison=True)
    got, rows = cp.DenseCorpusBatch(arr).compact_copy(keep, pool)
    assert got.buffer is not None and np.array_equal(got.arr, arr[rows])
    got.buffer.release()
    pool.close()


def test_a_yielding_pool_never_crowds_out_the_pool_it_yields_to(monkeypatch):
    """The file pool and the compact pool share one host: the compact pool
    leaves room for the file pool's full projected size, so on a tight host
    it is the one refused (its rows fall back to pageable memory) and the
    file pool, whose refusal stops a run, always gets its buffers."""
    monkeypatch.setattr(host_pool, "_ALIGN", 1)
    total, count, file_n, compact_n = 1000, 5, 140, 120
    pools = []

    def avail():
        return total - sum(p.nbytes() for p in pools)

    file_pool = DenseHostPool(count, available=avail, poison=False)
    compact_pool = DenseHostPool(count, available=avail, poison=False,
                                 yield_to=file_pool)
    pools += [file_pool, compact_pool]
    held, refused = [], 0
    for _ in range(count):
        held.append(file_pool.acquire(file_n))
        try:
            held.append(compact_pool.acquire(compact_n))
        except host_pool.HostPoolError:
            refused += 1
    assert refused == count and compact_pool.nbytes() == 0
    for b in held:
        b.release()
    # A larger file still grows the file pool.
    file_pool.acquire(file_n + 30).release()
    # With room for both, the compact pool does get buffers.
    total = 10_000
    compact_pool.acquire(compact_n).release()
    assert compact_pool.nbytes() > 0
    file_pool.close()
    compact_pool.close()
