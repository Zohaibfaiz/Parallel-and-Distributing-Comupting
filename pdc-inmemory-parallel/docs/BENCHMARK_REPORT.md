# Benchmark Analysis Report

- Date: 2026-12-18 08:47
- Workload: 500 images at 1920 x 1080 (Full HD)
- OS: Linux 6.18.44-fc-v2836
- Python: 3.12.3
- CPU: 2 physical / 2 logical cores
- RAM: 7.8 GB

| Cores (p) | Time Tp (s) | Speedup S = T1/Tp | Efficiency E = S/p |
|---:|---:|---:|---:|
| 1 | 19.68 | 1.00x | 100.0% |
| 2 | 10.63 | 1.85x | 92.6% |
| 4 | 10.73 | 1.83x | 45.9% |

![Benchmark graphs](benchmark_graphs.png)

## Findings

- Best measured speedup: **1.85x at p = 2** (efficiency 92.6%).
- Output checksums across all core counts are identical, so the parallel result matches the single-core result.
- p = [4] is more than the 2 logical cores on this machine (oversubscribed). Processes time-share the same cores, so no further speedup is expected.
- Efficiency normally falls as p grows: serial work (Amdahl's law), shared memory bandwidth, hyper-threading, scheduling and load imbalance all take a share.
