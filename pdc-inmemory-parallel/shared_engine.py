"""
shared_engine.py - Zero-copy shared memory engine + multiprocessing.Pool engine.

Task 2: SharedArray / ParallelEngine.prepare()  -> data lives in multiprocessing.shared_memory
Task 3: ParallelEngine.run()                    -> Pool.map_async over contiguous chunks

The only thing that ever crosses a process boundary is a *descriptor*
(block name, shape, dtype) and a (start, end) index pair. Workers attach to the
same physical RAM pages by name and build a NumPy view on top of them.
"""
import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

GB = 1024 ** 3
MB = 1024 ** 2

RESOLUTIONS = {
    "1920 x 1080 (Full HD)": (1080, 1920),
    "1280 x 720 (HD)": (720, 1280),
    "2560 x 1440 (2K)": (1440, 2560),
    "3840 x 2160 (4K)": (2160, 3840),
    "640 x 360 (Quick test)": (360, 640),
}
THUMB_H, THUMB_W = 270, 480
FEATURES = 256
MATRIX_PASSES = 4
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# --------------------------------------------------------------------- shared memory
@dataclass(frozen=True)
class Descriptor:
    """Everything a worker needs to find an array in RAM. ~100 bytes when pickled."""
    name: str
    shape: tuple
    dtype: str


class SharedArray:
    """A NumPy array whose storage is a multiprocessing.shared_memory block."""

    def __init__(self, shape, dtype):
        self.nbytes = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
        self.shm = shared_memory.SharedMemory(create=True, size=self.nbytes)
        self.array = np.ndarray(shape, dtype=dtype, buffer=self.shm.buf)
        self.desc = Descriptor(self.shm.name, tuple(shape), np.dtype(dtype).str)

    def release(self):
        if self.shm is None:
            return
        self.array = None
        try:
            self.shm.close()
        except BufferError:
            pass
        try:
            self.shm.unlink()
        except FileNotFoundError:
            pass
        self.shm = None


# --------------------------------------------------------------------- worker side
# These globals exist separately inside every worker process.
_lock = None
_counter = None
_cancel = None
_attached = {}


def _init_worker(lock, counter, cancel):
    global _lock, _counter, _cancel
    _lock, _counter, _cancel = lock, counter, cancel


def _attach(desc):
    """Map an existing shared block into this process (no data is copied)."""
    if desc.name not in _attached:
        shm = shared_memory.SharedMemory(name=desc.name)
        view = np.ndarray(desc.shape, dtype=np.dtype(desc.dtype), buffer=shm.buf)
        _attached[desc.name] = (shm, view)
    return _attached[desc.name][1]


def _tick(n):
    # Read-modify-write on a value shared by all processes => critical section.
    with _lock:
        _counter.value += n


def _fill_images(job):
    desc, start, end, files = job
    data = _attach(desc)
    h, w = desc.shape[1:3]
    for i in range(start, end):
        if _cancel.is_set():
            break
        if files:
            with Image.open(files[i % len(files)]) as im:
                data[i] = np.asarray(ImageOps.fit(im.convert("RGB"), (w, h)))
        else:
            y = np.linspace(0, 255, h, dtype=np.float32)[:, None]
            x = np.linspace(0, 255, w, dtype=np.float32)[None, :]
            data[i, :, :, 0] = (x + i * 7) % 256
            data[i, :, :, 1] = (y + i * 13) % 256
            data[i, :, :, 2] = ((x + y) / 2 + i * 3) % 256
            s = max(20, h // 5)
            top, left = (i * 37) % (h - s), (i * 91) % (w - s)
            data[i, top:top + s, left:left + s] = 255
        _tick(1)
    return os.getpid()


def _process_images(job):
    src_desc, dst_desc, start, end = job
    src, dst = _attach(src_desc), _attach(dst_desc)
    for i in range(start, end):
        if _cancel.is_set():
            break
        img = Image.fromarray(src[i]).convert("L")
        img = img.filter(ImageFilter.GaussianBlur(2))
        edges = img.filter(ImageFilter.FIND_EDGES)
        mixed = Image.blend(img, ImageOps.autocontrast(edges), 0.65)
        dst[i] = np.asarray(ImageOps.autocontrast(mixed.resize((THUMB_W, THUMB_H), Image.BILINEAR)))
        _tick(1)
    return os.getpid()


def _fill_matrix(job):
    desc, start, end, _ = job
    data = _attach(desc)
    for a in range(start, end, 1000):
        if _cancel.is_set():
            break
        b = min(a + 1000, end)
        rng = np.random.default_rng(a)
        data[a:b] = rng.standard_normal((b - a, FEATURES), dtype=np.float32)
        _tick(b - a)
    return os.getpid()


def _process_matrix(job):
    src_desc, dst_desc, start, end = job
    src, dst = _attach(src_desc), _attach(dst_desc)
    weights = np.random.default_rng(42).standard_normal(
        (FEATURES, FEATURES), dtype=np.float32) / np.sqrt(FEATURES)
    for a in range(start, end, 1000):
        if _cancel.is_set():
            break
        b = min(a + 1000, end)
        z = src[a:b]
        for _ in range(MATRIX_PASSES):
            z = np.tanh(z @ weights)
            z = (z - z.mean(axis=1, keepdims=True)) / (z.std(axis=1, keepdims=True) + 1e-6)
        dst[a:b] = z
        _tick(b - a)
    return os.getpid()


def _warmup(_):
    time.sleep(0.15)
    return os.getpid()


def _commit_pages(job):
    desc, start, end = job
    data = _attach(desc)
    step = 16 * MB
    for a in range(start, end, step):
        if _cancel.is_set():
            break
        b = min(a + step, end)
        data[a:b] = 1
        _tick(b - a)
    return os.getpid()


def _sum_shared(desc):
    return int(_attach(desc).sum(dtype=np.uint64))


def _sum_pickled(arr):
    return int(arr.sum(dtype=np.uint64))


def _write_marker(job):
    desc, slot = job
    _attach(desc)[slot] = os.getpid()
    time.sleep(0.2)
    return os.getpid()


# --------------------------------------------------------------------- parent side
class Cancelled(Exception):
    pass


@dataclass
class RunResult:
    cores: int
    seconds: float
    items: int
    chunks: int
    pids: list = field(default_factory=list)
    checksum: int = 0


def even_chunks(n, parts, align=1):
    """Split range(n) into contiguous, near-equal [start, end) blocks."""
    units = -(-n // align)
    parts = max(1, min(parts, units))
    edges = np.linspace(0, units, parts + 1).astype(int) * align
    return [(int(a), int(min(b, n))) for a, b in zip(edges[:-1], edges[1:])]


class ParallelEngine:
    def __init__(self):
        # "spawn" behaves identically on Windows, macOS and Linux.
        self.ctx = mp.get_context("spawn")
        self.lock = self.ctx.Lock()
        self.counter = self.ctx.Value("q", 0, lock=False)
        self.cancel_event = self.ctx.Event()
        self.kind = None
        self.n = 0
        self.src = None
        self.dst = None
        self.reserved = None

    # ---- bookkeeping
    @property
    def shared_bytes(self):
        return sum(b.nbytes for b in (self.src, self.dst, self.reserved)
                   if b is not None and b.shm is not None)

    @staticmethod
    def required_bytes(kind, n, resolution):
        if kind == "images":
            h, w = RESOLUTIONS[resolution]
            return n * (h * w * 3 + THUMB_H * THUMB_W)
        return n * FEATURES * 4 * 2

    @staticmethod
    def check_capacity(need, budget):
        import psutil
        if need > budget:
            raise MemoryError(
                f"This needs {need / GB:.2f} GB but the RAM allocation slider is set to "
                f"{budget / GB:.0f} GB.\nRaise the slider, or reduce items / resolution.")
        free = psutil.virtual_memory().available
        if os.path.isdir("/dev/shm"):
            st = os.statvfs("/dev/shm")
            free = min(free, st.f_bavail * st.f_frsize)
        if need > free - 512 * MB:
            raise MemoryError(
                f"This needs {need / GB:.2f} GB but only {free / GB:.2f} GB is free right now "
                f"(512 MB is kept for the OS to avoid swapping).\n"
                f"Close other apps, or reduce items / resolution.")

    def _pool(self, cores):
        return self.ctx.Pool(cores, initializer=_init_worker,
                             initargs=(self.lock, self.counter, self.cancel_event))

    def _map(self, pool, fn, jobs, total, progress):
        """map_async + polling, so progress, cancel and dead workers are all handled."""
        self.counter.value = 0
        workers = list(pool._pool)
        res = pool.map_async(fn, jobs, chunksize=1)   # chunksize=1 => dynamic scheduling
        while not res.ready():
            res.wait(0.1)
            if progress:
                progress(self.counter.value, total)
            if any(p.exitcode not in (None, 0) for p in workers):
                raise RuntimeError("A worker process died (usually out of memory). "
                                   "Try fewer cores or a smaller dataset.")
        out = res.get()
        if self.cancel_event.is_set():
            raise Cancelled()
        if progress:
            progress(self.counter.value, total)
        return out

    # ---- Task 2: build the dataset directly inside shared memory
    def prepare(self, kind, n, resolution, budget, cores, folder=None, progress=None):
        self.release_dataset()
        self.cancel_event.clear()
        files = None
        if kind == "images" and folder:
            files = sorted(str(p) for p in Path(folder).iterdir()
                           if p.suffix.lower() in IMAGE_EXTS)
            if not files:
                raise ValueError(f"No image files found in:\n{folder}")
        self.check_capacity(self.required_bytes(kind, n, resolution),
                            budget - self.shared_bytes)
        try:
            if kind == "images":
                h, w = RESOLUTIONS[resolution]
                self.src = SharedArray((n, h, w, 3), np.uint8)
                self.dst = SharedArray((n, THUMB_H, THUMB_W), np.uint8)
                fn, align = _fill_images, 1
            else:
                self.src = SharedArray((n, FEATURES), np.float32)
                self.dst = SharedArray((n, FEATURES), np.float32)
                fn, align = _fill_matrix, 1000
            jobs = [(self.src.desc, a, b, files) for a, b in even_chunks(n, cores * 4, align)]
            with self._pool(cores) as pool:
                self._map(pool, fn, jobs, n, progress)
        except BaseException:
            self.release_dataset()
            raise
        self.kind, self.n = kind, n

    # ---- Task 3: CPU-bound work on a Pool
    def run(self, cores, progress=None):
        if self.src is None:
            raise ValueError("Load a dataset into shared memory first.")
        self.cancel_event.clear()
        fn, align = (_process_images, 1) if self.kind == "images" else (_process_matrix, 1000)
        chunks = even_chunks(self.n, cores * 4, align)
        jobs = [(self.src.desc, self.dst.desc, a, b) for a, b in chunks]
        self.dst.array[...] = 0
        with self._pool(cores) as pool:
            pool.map(_warmup, range(cores), chunksize=1)  # don't time process start-up
            t0 = time.perf_counter()
            pids = self._map(pool, fn, jobs, self.n, progress)
            dt = time.perf_counter() - t0
        if self.counter.value != self.n:
            raise RuntimeError(f"Shared counter is {self.counter.value}, expected {self.n}")
        if self.kind == "images":
            checksum = int(self.dst.array.sum(dtype=np.uint64))
        else:
            checksum = int(round(float(np.abs(self.dst.array).sum(dtype=np.float64))))
        return RunResult(cores, dt, self.n, len(chunks), sorted(set(pids)), checksum)

    def cancel(self):
        self.cancel_event.set()

    # ---- RAM allocation slider: really reserve the memory
    def reserve(self, nbytes, cores, progress=None):
        self.release_reserved()
        self.cancel_event.clear()
        self.check_capacity(nbytes, nbytes)
        self.reserved = SharedArray((nbytes,), np.uint8)
        try:
            jobs = [(self.reserved.desc, a, b) for a, b in even_chunks(nbytes, cores * 4, 4096)]
            with self._pool(cores) as pool:
                self._map(pool, _commit_pages, jobs, nbytes, progress)
        except BaseException:
            self.release_reserved()
            raise

    def release_reserved(self):
        if self.reserved:
            self.reserved.release()
        self.reserved = None

    def release_dataset(self):
        for b in (self.src, self.dst):
            if b:
                b.release()
        self.src = self.dst = self.kind = None
        self.n = 0

    def release_all(self):
        self.release_dataset()
        self.release_reserved()

    # ---- Proof that it is actually zero-copy
    def zero_copy_proof(self, size_mb=256, log=print):
        import pickle
        nbytes = size_mb * MB
        self.cancel_event.clear()
        self.check_capacity(nbytes * 4, nbytes * 4)
        block = SharedArray((nbytes,), np.uint8)
        marks = SharedArray((2,), np.int64)
        try:
            block.array[:] = 3
            expected = nbytes * 3
            log(f"Parent PID {os.getpid()} created a {size_mb} MB block: {block.desc.name}")
            d = len(pickle.dumps(block.desc))
            log("")
            log("[1] What has to travel to a worker?")
            log(f"    shared_memory : {d:>12,} bytes   (only name + shape + dtype)")
            log(f"    normal pickle : {nbytes:>12,} bytes   (the whole array)")
            log(f"    -> {nbytes / d:,.0f}x less data over IPC")
            with self._pool(2) as pool:
                pool.map(_warmup, range(2), chunksize=1)
                t0 = time.perf_counter()
                a = pool.apply(_sum_shared, (block.desc,))
                ts = time.perf_counter() - t0
                t0 = time.perf_counter()
                b = pool.apply(_sum_pickled, (block.array,))
                tp = time.perf_counter() - t0
                log("")
                log("[2] Same task (sum every byte in a worker), timed end to end")
                log(f"    shared_memory : {ts:7.3f} s   result correct: {a == expected}")
                log(f"    normal pickle : {tp:7.3f} s   result correct: {b == expected}")
                log(f"    -> shared memory was {tp / ts:.1f}x faster")
                marks.array[:] = 0
                pids = pool.map(_write_marker, [(marks.desc, 0), (marks.desc, 1)], chunksize=1)
            seen = [int(v) for v in marks.array]
            log("")
            log("[3] Is it really the same RAM? Workers write their PID into the block,")
            log("    nothing is sent back through the array, then the parent reads it.")
            for slot, pid in enumerate(pids):
                log(f"    slot {slot}: worker {pid} wrote -> parent reads {seen[slot]}   "
                    f"{'OK' if pid == seen[slot] else 'MISMATCH'}")
            log("")
            log("PASSED: one physical buffer, shared by parent and workers."
                if seen == pids and a == b == expected else "FAILED")
        finally:
            block.release()
            marks.release()
