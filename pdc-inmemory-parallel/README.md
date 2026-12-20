# MemCore: High-Performance In-Memory Parallel Processing

> **Load a dataset into RAM once. Let every CPU core work on the same bytes. Zero copies, zero pickling, zero disk I/O.**
> A desktop app that lets you *see* zero-copy shared memory and multi-core scaling happen live: RAM gauges, per-core CPU gauges and real speedup curves.

**CSC-334 Parallel and Distributed Computing, Assignment 05.** Python 3.9+, CustomTkinter, `multiprocessing.shared_memory`, `multiprocessing.Pool`.

| Dashboard during a run (both cores at 100%) | Live benchmark: T1 vs Tp, S, E |
|---|---|
| ![dashboard](docs/screenshots/06_dashboard.png) | ![benchmark](docs/screenshots/04_benchmark_graphs.png) |

![multi-core RAM utilization GIF](docs/demo_multicore_ram_utilization.gif)

---

## 1. Quick start

```bash
# Windows:        double-click run.bat   (or run it in a terminal)
# Linux / macOS:  ./run.sh
```
Manual:
```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```
Linux needs Tk once: `sudo apt install python3-tk` (macOS: `brew install python-tk`). Windows installers already include it.

Check everything works without the GUI: `python selftest.py` (about 20 s, all checks must say PASS).

**Using the app (30 seconds)**
1. Move the **RAM Allocation** slider (1 / 2 / 4 / 8 / 16 / 24 GB) and pick **CPU Cores** (1 / 2 / 4 / 8 / 16).
2. Click **1. Load into shared memory**: workers decode or generate 500 images straight into one shared RAM buffer.
3. Click **2. Run parallel processing**: watch the Dashboard tab while the cores light up.
4. **Benchmark** tab → tick the core counts → **Run benchmark** → graphs and table fill in live → **Export report**.
5. **Zero-Copy Proof** tab → one click shows the buffer is really shared.

## 2. Hardware setup guide

| Your machine | Recommended slider | Notes |
|---|---|---|
| 8 GB RAM | 2 to 4 GB | 500 Full-HD images need 2.96 GB, so use 4 GB or switch to HD (1.3 GB) |
| 16 GB RAM | 8 GB | 500 4K images need 11.7 GB, so use 16 GB or fewer images |
| 32 GB RAM | 16 to 24 GB | The assignment's target machine; everything fits |

* The slider is a **hard budget**. If the dataset needs more than the slider allows, or more than the OS has free, the app refuses with a clear message instead of freezing the PC (512 MB is always left for the OS).
* **Allocate now** really reserves that many GB as a shared-memory block, commits the pages in parallel across the selected cores, and the RAM gauge climbs by exactly that amount. **Release** frees it.
* Core dropdown values above your logical core count still run, but they are oversubscribed (a warning is shown).
* The dataset size is shown live under the inputs, before you press Load.

## 3. Architecture

```
                          ┌────────────────── main process ──────────────────┐
  GUI thread (Tk) ◄─queue─┤ worker thread: ParallelEngine.prepare()/run()    │
  gauges, graphs          │  creates SharedMemory blocks, owns the Pool      │
  (psutil every 700 ms)   └───────────┬──────────────────────────────────────┘
                                      │ only (name, shape, dtype) + (start, end)  ≈ 100 bytes
                    ┌─────────────────┼─────────────────┐
                    ▼                 ▼                 ▼
              worker 0           worker 1   …      worker p-1        (separate Python processes, no shared GIL)
                    │                 │                 │
                    └────── np.ndarray views on the SAME physical RAM pages ──────┘
                       ┌──────────────────────────────────────────────────┐
                       │ SharedMemory "psm_…"  INPUT   N × H × W × 3 uint8 │
                       │ SharedMemory "psm_…"  OUTPUT  N × 270 × 480 uint8 │
                       └──────────────────────────────────────────────────┘
```

### The four PDC principles and where they live

| Principle (assignment §2) | Implementation | File |
|---|---|---|
| **Bypass the GIL** | `multiprocessing.Pool(p)` starts *p* separate interpreter processes, each with its own GIL, so CPU-bound Python runs truly in parallel. The "spawn" start method is used so behaviour is identical on Windows, macOS and Linux. | `shared_engine.py` `ParallelEngine._pool` |
| **Zero-copy shared memory** | `SharedArray` allocates a `multiprocessing.shared_memory.SharedMemory` block and wraps it in a NumPy array. Workers attach **by name** and wrap their own NumPy view. Nothing is pickled or copied. | `SharedArray`, `_attach` |
| **In-memory workload chunking** | `even_chunks()` splits the N items into contiguous `[start, end)` blocks that differ by at most one item. There are `4 × p` chunks, handed out with `chunksize=1`, so a fast worker simply takes the next chunk (dynamic load balancing). | `even_chunks`, `ParallelEngine._map` |
| **Real-time telemetry and benchmarking** | `psutil.cpu_percent(percpu=True)` and `virtual_memory()` drive one gauge per core, a RAM gauge and a history graph. `BenchmarkSuite` measures T1 and Tp and draws S and E live. | `telemetry.py`, `gui.py`, `benchmark.py` |

### Why it is zero-copy (and how to prove it)

A normal `Pool.map(f, big_array)` pickles the array, pushes it through a pipe, and un-pickles a private copy in every worker: p copies, plus time. Here the parent creates the buffer **once**; each worker receives only this descriptor (102 bytes when pickled):

```python
Descriptor(name="psm_32658ac3", shape=(500, 1080, 1920, 3), dtype="|u1")
```

and calls `SharedMemory(name=...)`, which maps the *same physical pages* into its address space. The **Zero-Copy Proof** tab demonstrates it with a 256 MB block:

![proof](docs/screenshots/05_zero_copy_proof.png)

1. **Bytes over IPC:** 102 B (shared memory) vs 268,435,456 B (pickling), about 2.6 million times less.
2. **Time:** the same "sum every byte in a worker" task is ~10× faster via shared memory than by sending the array.
3. **Same RAM:** each worker writes its own PID into the block, sends nothing back, and the parent then reads the PIDs. Only possible if the memory is truly shared.

The result path is also zero-copy: workers write thumbnails directly into the OUTPUT block; the GUI reads image 0 from it for the preview.

### Thread-safe access

* **No data races by construction:** every chunk is a disjoint `[start, end)` slice, so two workers never write the same byte. Reads of the input are read-only.
* **Shared progress counter** (`multiprocessing.Value`) is updated inside `with lock:`. A bare `counter += 1` is a read-modify-write and would lose updates. After every run the app checks `counter == N` and reports it in the log ("Lock protected: 500 / 500 OK").
* **Cancel** uses a shared `multiprocessing.Event` that every worker checks between items.
* **GUI is single-threaded:** background threads never touch widgets; they post messages to a `queue.Queue` that the Tk loop drains every 100 ms.
* **Cleanup:** buffers are always `close()`d and `unlink()`ed (also on error, cancel and window close), so no RAM is leaked. `selftest.py` asserts this.

### Workloads (Task 3: heavy CPU-bound)

* **Image batch (default):** 500 Full-HD (1920×1080) images by default (HD, 2K, 4K selectable). Per image: grayscale → Gaussian blur → edge detection → blend → autocontrast → resize to 480×270. Data source: synthetic images, the bundled `sample_data/images`, or any folder of your own images (workers decode files directly into shared memory).
* **Matrix feature transformation:** N × 256 float32 matrix, 4 passes of `tanh(X·W)` plus row standardisation.

NumPy/BLAS threads are pinned to 1 (`main.py`, `benchmark.py`), otherwise "single-core" would secretly use every core and T1 would be wrong.

## 4. Benchmarking methodology (Task 4)

* T1 is always measured first (core count 1 is mandatory and locked in the UI).
* Timer covers **only the compute phase**: the pool is created and warmed up before `perf_counter()` starts, so process start-up is not counted.
* **S = T1 / Tp**, **E = S / p**; the *Repeats* option takes the median of 1/3/5 runs.
* Each row also stores a checksum of the output; the table shows "match" if every core count produced the identical result (correctness check).
* **Export report** writes `benchmark_results.csv`, `benchmark_graphs.png` and `BENCHMARK_REPORT.md` for your own machine.

## 5. Benchmark findings

Measured with the app itself: **500 Full-HD images**, 2.96 GB in shared memory, 2-core test machine (Linux, 7.8 GB RAM). Raw files are in [`docs/`](docs/).

| Cores (p) | Time Tp | Speedup S = T1/Tp | Efficiency E = S/p |
|---:|---:|---:|---:|
| 1 | 19.68 s | 1.00× | 100.0% |
| 2 | 10.63 s | **1.85×** | **92.6%** |
| 4 | 10.73 s | 1.83× | 45.9% |

![graphs](docs/benchmark_graphs.png)

**Analysis**
* **Near-linear scaling up to the physical core count.** 2 cores give 1.85× (92.6% efficient). The ~7% loss is the serial part (Amdahl's law), memory bandwidth shared by both cores and the start/finish imbalance of the last chunk.
* **No gain beyond the hardware.** This machine has 2 logical cores. p = 4 is oversubscribed: four processes time-share two cores, so time stays ~10.7 s and efficiency halves to 45.9%. The curve flattening is the expected result, not a bug.
* **Results are identical for every p** (same checksum 6544420418), so the parallel version is correct.
* **Zero-copy pays off:** there is no per-task data transfer, so scaling is limited by compute and memory bandwidth, not by IPC. On a many-core workstation (8 to 16 cores, 32 GB) the same code shows its full curve; run the benchmark on your machine and quote those numbers in your viva.
* Ideal speedup is S = p and E = 100%. The dashed lines in the graphs show that ideal.

## 6. Requirement checklist

| Assignment requirement | Status | Where |
|---|---|---|
| CustomTkinter modern GUI | ✅ | `gui.py` |
| RAM allocation slider (4 / 8 / 16 / 24 GB, plus 1 and 2) | ✅ real allocation + budget enforcement | `gui.py`, `ParallelEngine.reserve` |
| CPU core dropdown (1, 2, 4, 8, 16) | ✅ | `gui.py` |
| Live telemetry: active RAM + per-core CPU gauges | ✅ | `telemetry.py` |
| Shared-memory engine, no serialisation/copy, concurrent read/write | ✅ | `shared_engine.py` |
| Thread-safe access | ✅ disjoint slices + Lock + Event | `shared_engine.py` |
| `multiprocessing.Pool` with `map_async`, even chunking over selected cores | ✅ | `ParallelEngine._map` |
| 500+ high-resolution images or matrix analytics | ✅ both | `shared_engine.py` |
| T1 vs Tp, Speedup, Efficiency, live line graphs | ✅ | `benchmark.py`, Benchmark tab |
| Modular repo, documented code, sample dataset, screenshots/GIFs, README | ✅ | this repo |
| `main.py`, `gui.py`, `shared_engine.py`, `benchmark.py`, `requirements.txt` | ✅ | root |

## 7. Repository layout

```
main.py             entry point (spawn guard, BLAS pinned to 1 thread)
gui.py              CustomTkinter interface, background-job queue
shared_engine.py    SharedArray, worker functions, ParallelEngine (shared memory + Pool)
benchmark.py        BenchmarkSuite, graph drawing, CSV/PNG/report export  (also a CLI)
telemetry.py        circular gauges and history graph (psutil data)
selftest.py         automated correctness and leak checks
make_sample_data.py regenerates sample_data/images
sample_data/images  24 sample JPEG images (1280x720)
docs/               screenshots, GIFs, benchmark CSV, graphs, analysis report
VIVA_GUIDE.md       likely viva questions with answers
```

CLI benchmark without the GUI: `python benchmark.py --items 500 --cores 1 2 4 8 --out results`

## 8. Troubleshooting

* **"needs X GB but only Y GB is free"**: lower the number of images / resolution, or close other apps. This is the safety check working.
* **`ModuleNotFoundError: tkinter`** on Linux: `sudo apt install python3-tk`.
* **Linux `/dev/shm` too small (Docker)**: run with `--shm-size=8g`.
* **Window too big on a small screen**: it adapts to your screen size, minimum 1100×680.
