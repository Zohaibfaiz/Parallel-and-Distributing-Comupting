"""
main.py - Entry point.  Run:  python main.py

The `if __name__ == "__main__"` guard is mandatory: with the "spawn" start method
(Windows / macOS default) every worker process re-imports this file.
"""
import os

# One BLAS thread per process. Parallelism must come from our Pool only,
# otherwise NumPy would secretly use all cores and T1 would not be single-core.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from gui import App
    App().mainloop()
