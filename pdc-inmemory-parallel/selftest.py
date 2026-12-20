"""
selftest.py - quick automated checks (about 20 s). Run:  python selftest.py
Verifies: parallel result == single-core result, shared counter is exact (lock),
workers really write into the parent's buffer, and no shared memory is leaked.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
from shared_engine import GB, ParallelEngine, even_chunks


def leaked():
    return {f for f in os.listdir("/dev/shm") if f.startswith("psm_")} if os.path.isdir("/dev/shm") else set()


def check(name, ok):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    return ok


if __name__ == "__main__":
    before, ok = leaked(), True
    c = even_chunks(1003, 8)
    ok &= check("chunks are contiguous, cover everything, differ by at most 1",
                c[0][0] == 0 and c[-1][1] == 1003 and all(a[1] == b[0] for a, b in zip(c, c[1:]))
                and max(b - a for a, b in c) - min(b - a for a, b in c) <= 1)
    eng = ParallelEngine()
    try:
        for kind, n, res in (("images", 60, "640 x 360 (Quick test)"), ("matrix", 6000, "")):
            eng.prepare(kind, n, res, 2 * GB, 2)
            sums = [eng.run(p).checksum for p in (1, 2)]
            ok &= check(f"{kind}: 1-core and 2-core checksums identical ({sums[0]})", sums[0] == sums[1])
            ok &= check(f"{kind}: output written by workers is non-zero", bool(eng.dst.array.any()))
        ok &= check("shared Lock-protected counter reached exactly N", eng.counter.value == 6000)
    finally:
        eng.release_all()
    ok &= check("no shared-memory blocks leaked", leaked() == before)
    print("ALL PASSED" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)
