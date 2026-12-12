"""Dense pinned H2D overlap and its observable transfer contract."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nova_bf import compute
from nova_bf.compute import DenseCorpusBatch


def test_dense_transfer_mode_defaults_to_overlap_and_validates(monkeypatch):
    monkeypatch.delenv("NOVA_BF_PINNED", raising=False)
    assert compute._dense_transfer_mode() == 2
    for value, expected in (("0", 0), ("2", 2)):
        monkeypatch.setenv("NOVA_BF_PINNED", value)
        assert compute._dense_transfer_mode() == expected
    for value in ("on", "-1", "1", "3"):
        monkeypatch.setenv("NOVA_BF_PINNED", value)
        with pytest.raises(ValueError, match="must be 0 .* or 2"):
            compute._dense_transfer_mode()


def test_dense_prefetch_keeps_transfer_seam_and_issues_next_first(monkeypatch):
    """Every slice crosses `transfer`, and i+1 is issued before i is scored,
    all on the calling (GPU-feeding) thread."""
    main = threading.get_ident()
    calls = []
    stream = object()

    class Event:
        def record(self, got_stream):
            assert got_stream is stream

        def synchronize(self):
            pass

    class Slice:
        def __init__(self, index):
            self.index = index

        def wait_on(self, got_stream):
            assert got_stream is stream
            calls.append(("wait", self.index))

    class Batch:
        def prefetch(self, r0, r1, device):
            assert device == "cuda:7"
            assert threading.get_ident() == main, "a copy was enqueued off the thread"
            calls.append(("prefetch", r0 // 4, r0, r1))

        def transfer(self, r0, r1, device):
            assert device == "cuda:7"
            index = r0 // 4
            calls.append(("transfer", index, r0, r1))
            return Slice(index)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    ranges = [(0, 4), (4, 8), (8, 10)]
    compute._run_dense_prefetch(
        Batch(), ranges, "cuda:7",
        lambda r0, r1, sl: calls.append(("score", sl.index, r0, r1)),
    )
    assert calls == [
        ("prefetch", 0, 0, 4),
        ("prefetch", 1, 4, 8),
        ("transfer", 0, 0, 4),
        ("wait", 0),
        ("score", 0, 0, 4),
        ("prefetch", 2, 8, 10),
        ("transfer", 1, 4, 8),
        ("wait", 1),
        ("score", 1, 4, 8),
        ("transfer", 2, 8, 10),
        ("wait", 2),
        ("score", 2, 8, 10),
    ]


@pytest.fixture(autouse=True)
def _fresh_device_streams(monkeypatch):
    """The copy stream is cached per device for the process (see
    `compute._device_streams`); tests that fake `torch.cuda.Stream` must not
    leave their fakes in that cache."""
    monkeypatch.setattr(compute, "_DEVICE_STREAMS", {})


def test_dense_prefetch_bounds_delayed_compute_across_batches(monkeypatch):
    """Fast DMA cannot leave an entire batch's device tensors awaiting compute.

    Model a GPU that makes no compute progress until the host waits on a
    recorded event. DMA is instant, so waiting on DMA alone cannot pass.
    Device allocation happens in `prefetch` on the feeding thread, so the
    lookahead peak is deterministic.
    """
    submitted = completed = allocated = peak = 0
    stream = object()
    main = threading.get_ident()

    class Event:
        def record(self, got_stream):
            assert got_stream is stream
            self.through = submitted

        def synchronize(self):
            nonlocal completed
            completed = max(completed, self.through)

    class Slice:
        def wait_on(self, got_stream):
            assert got_stream is stream  # device-side wait makes no host progress

    class Batch:
        def prefetch(self, r0, r1, device):
            nonlocal allocated, peak
            assert threading.get_ident() == main, "device allocation left the thread"
            allocated += 1
            peak = max(peak, allocated - completed)
            assert allocated - completed <= 3, "unbounded device allocation backlog"

        def transfer(self, r0, r1, device):
            return Slice()

    def score(*args):
        nonlocal submitted
        submitted += 1
        assert submitted - completed <= 2, "compute submission is not throttled"

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    # Repeated batches also catch a final event left undrained on each return.
    for count in (128, 1, 37):
        compute._run_dense_prefetch(
            Batch(), [(i, i + 1) for i in range(count)], "cuda", score,
        )
        assert submitted == completed == allocated
    assert peak == 3, "the test must exercise concurrent compute and lookahead"


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_copies_go_straight_from_the_pool_buffer_and_are_recorded_on_it(
    monkeypatch, dtype
):
    """Real `DenseCorpusBatch` prefetching from a pool buffer, CUDA faked on CPU.

    Every slice's H2D reads the batch's own (pool) memory, no staging copy in
    between; its ready event is recorded on the buffer, so the pool cannot
    reuse the buffer before that copy ran. Device allocations (H2D target and
    fp32 widen target) happen on the feeding thread before the previous slice
    is scored, and each scored slice holds its own rows, widened to float32.
    """
    import contextlib

    from nova_bf.host_pool import DenseHostPool

    compute_stream = object()
    main = threading.get_ident()
    events = []

    class Event:
        def __init__(self):
            events.append(self)

        def record(self, got_stream):
            pass

        def synchronize(self):
            pass

        def query(self):
            return True

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: compute_stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: "copy-stream")
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    devices = []
    monkeypatch.setattr(
        torch.cuda, "device",
        lambda d: devices.append(d) or contextlib.nullcontext(),
    )
    # CPU stand-in for `slice.wait_on`: real record_stream needs a CUDA stream.
    monkeypatch.setattr(compute.DenseBatchSlice, "wait_on", lambda self, s: None)

    log = []
    real_empty = torch.empty

    def empty(*args, **kwargs):
        if "device" in kwargs:
            log.append(("alloc", threading.get_ident() == main))
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)
    sources = []
    real_copy = torch.Tensor.copy_

    def copy_(self, src, non_blocking=False):
        if src.device.type == "cpu" and src.dtype == self.dtype and non_blocking:
            sources.append(src.data_ptr())
        return real_copy(self, src, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", copy_)

    pool = DenseHostPool(1, available=1 << 40, poison=False)
    buf = pool.acquire(11 * 3 * np.dtype(dtype).itemsize)
    arr = buf.array((11, 3), dtype)
    arr[:] = (np.arange(11 * 3).reshape(11, 3) / 4).astype(dtype)
    want = arr.copy()

    class Batch(DenseCorpusBatch):
        def prepare_prefetch(self, r0, r1, device):
            log.append(("prepare", r0))
            return super().prepare_prefetch(r0, r1, device)

    batch = Batch(arr, buf)
    batch.configure_transfer(2)
    ranges = [(i, min(i + 2, 11)) for i in range(0, 11, 2)]
    seen = []

    def score(r0, r1, sl):
        log.append(("score", r0))
        assert sl.Cb.dtype is torch.float32
        np.testing.assert_array_equal(sl.Cb.numpy(), want[r0:r1].astype(np.float32))
        seen.append((r0, r1))

    before = compute.dense_transfer_usage()
    compute._run_dense_prefetch(batch, ranges, "cpu", score)
    assert seen == ranges
    assert batch._prefetched == {}
    # Each copy read the pool buffer itself, at its slice's rows.
    row = 3 * np.dtype(dtype).itemsize
    assert sources == [arr.ctypes.data + r0 * row for r0, _ in ranges]
    # One ready event per slice, every one recorded on the buffer.
    ready = buf._events
    assert len(ready) == len(ranges) and all(isinstance(e, Event) for e in ready)
    after = compute.dense_transfer_usage()
    assert after["copy_stream_slices"] - before["copy_stream_slices"] == len(ranges)
    # A pageable pool buffer is not page-locked memory.
    assert after["pinned_slices"] == before["pinned_slices"]
    allocs = [on_main for kind, on_main in (e for e in log if e[0] == "alloc")]
    per_slice = 1 if dtype == np.float32 else 2
    assert len(allocs) == per_slice * len(ranges)
    assert all(allocs), "device memory was allocated off the feeding thread"
    order = [e for e in log if e[0] in ("prepare", "score")]
    for i in range(len(ranges) - 1):
        assert order.index(("prepare", ranges[i + 1][0])) < order.index(
            ("score", ranges[i][0]))
    assert all(isinstance(d, torch.device) for d in devices)
    buf.release()
    with pytest.raises(RuntimeError, match="released"):
        batch.transfer(0, 2, "cpu")


def test_prepare_resolves_an_unindexed_cuda_device_on_the_calling_thread(
    monkeypatch,
):
    """`cuda` resolves to the calling thread's current device, explicitly
    indexed, before any device memory is allocated."""
    import contextlib

    seen = []
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: seen.append(device))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(
        torch.cuda, "device", lambda d: seen.append(d) or contextlib.nullcontext()
    )
    real_empty = torch.empty
    monkeypatch.setattr(
        torch, "empty",
        lambda *a, **k: real_empty(*a, **{x: y for x, y in k.items()
                                          if x not in ("device", "pin_memory")}),
    )
    batch = DenseCorpusBatch(np.zeros((4, 2), dtype=np.float32))
    batch.configure_transfer(2)
    plan = batch.prepare_prefetch(0, 4, "cuda")
    assert plan.device == torch.device("cuda", 3)
    assert seen and all(d == torch.device("cuda", 3) for d in seen)


def test_every_batch_stages_on_the_one_per_device_copy_stream(monkeypatch):
    """Not a fresh pooled stream per batch (per file): round-robin pooling
    would sooner or later hand one out that aliases the pass-one side stream
    (see `compute._device_streams`)."""
    import contextlib

    class Stream:
        n = 0

        def __init__(self, device=None):
            Stream.n += 1
            self.cuda_stream = Stream.n

    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    real_empty = torch.empty
    monkeypatch.setattr(
        torch, "empty",
        lambda *a, **k: real_empty(*a, **{x: y for x, y in k.items()
                                          if x not in ("device", "pin_memory")}),
    )
    got = []
    for _ in range(5):
        batch = DenseCorpusBatch(np.zeros((4, 2), dtype=np.float32))
        batch.configure_transfer(2)
        batch.prepare_prefetch(0, 4, "cuda:0")
        got.append(batch._copy_stream)
    assert all(s is compute._dense_copy_stream("cuda:0") for s in got)
    assert got[0] is not compute._pass_one_stream("cuda:0")


def test_transfer_configuration_sets_the_mode():
    batch = DenseCorpusBatch(np.zeros((3, 5), dtype=np.float16))
    batch.configure_transfer(2)
    assert batch._transfer_mode == 2


def test_copy_stream_slice_waits_before_recording_compute_ownership():
    calls = []

    class Ready:
        pass

    class Tensor:
        shape = (4, 3)

        def record_stream(self, stream):
            calls.append(("record", stream))

    class Stream:
        def wait_event(self, ready):
            calls.append(("wait", ready))

    ready, stream = Ready(), Stream()
    sl = compute.DenseBatchSlice(Tensor(), ready=ready)
    sl.wait_on(stream)
    assert calls == [("wait", ready), ("record", stream)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_pinned_pool_overlap_is_bitwise_identical(monkeypatch, dtype):
    """A ragged tail and many slices copied straight from a page-locked pool
    buffer on real CUDA streams, against the pageable path (NOVA_BF_PINNED=0)
    from the same rows in plain memory."""
    from nova_bf.config import SearchSpec
    from nova_bf.host_pool import DenseHostPool
    from nova_bf.tiebreak import sentinel_key

    rng = np.random.default_rng(7)
    corpus = np.ascontiguousarray(rng.standard_normal((35, 12)).astype(dtype))
    queries = np.ascontiguousarray(rng.standard_normal((7, 12)).astype(np.float32))
    spec = SearchSpec(name="dense", vector_type="dense", metric="cosine", k=5)

    # Keep this test about transfer correctness. Kernel and two-pass parity have
    # their own suites, and allowing either here would make a failure ambiguous.
    monkeypatch.setenv("NOVA_BF_NO_TOPK_KERNEL", "1")
    monkeypatch.setenv("NOVA_BF_NO_FOLD_KERNEL", "1")
    torch.cuda.init()
    pool = DenseHostPool(1, cudart=torch.cuda.cudart(), poison=True)

    def run(mode):
        monkeypatch.setenv("NOVA_BF_PINNED", str(mode))
        q = torch.tensor(queries, dtype=torch.float32, device="cuda")
        qn = q.norm(dim=1).clamp_min(1e-12)
        top_key = [sentinel_key((len(queries), spec.k), "cuda")]
        top_enc = [torch.zeros(
            (len(queries), spec.k), dtype=torch.int64, device="cuda"
        )]
        threshold = [sentinel_key((len(queries),), "cuda")]
        if mode == 2:
            buf = pool.acquire(corpus.nbytes)
            arr = buf.array(corpus.shape, corpus.dtype)
            arr[:] = corpus
            batch = DenseCorpusBatch(arr, buf)
        else:
            buf, batch = None, DenseCorpusBatch(corpus.copy())
        before = compute.dense_transfer_usage()["pinned_slices"]
        compute._process_batch_group(
            batch, [0], [spec], [q], [qn], top_key, top_enc, threshold,
            4, 0, "cuda", None,
            lambda _m, rows, _true_rows, _cache: (rows, None, None),
            [None], [None], [qn.contiguous()], two_pass=False,
        )
        pinned = compute.dense_transfer_usage()["pinned_slices"] - before
        if buf is not None:
            # Released before the results are read: the pool poisons the
            # buffer once the recorded copies are done, which must not
            # change anything scored.
            buf.release()
            pool.acquire(corpus.nbytes).release()
        torch.cuda.synchronize()
        return top_key[0].cpu().numpy().copy(), top_enc[0].cpu().numpy().copy(), pinned

    ref_key, ref_enc, ref_pinned = run(0)
    got_key, got_enc, pinned = run(2)
    np.testing.assert_array_equal(got_key, ref_key)
    np.testing.assert_array_equal(got_enc, ref_enc)
    assert ref_pinned == 0 and pinned == 9   # ceil(35 / 4) slices, all from page-locked memory
    pool.close(sync=torch.cuda.synchronize)
