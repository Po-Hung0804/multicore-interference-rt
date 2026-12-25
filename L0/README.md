# L0 microbenchmark → measurements.csv

## Files
- `microbench.cpp`: the microbenchmark (C++17, Windows API; also builds on Linux)
- `microbench.exe`: not in the repository; build it with the command below
- `run_grid.py`: sweeps the grid and writes `data/l0/measurements.csv`

## Steps (Windows)
1. Plug in the laptop, set power mode to **Best performance**, and close other apps.
2. Check the core layout: `microbench.exe --topo`
   Each entry in `physical_cores` lists the logical cores of one physical core, e.g. `[0, 1]`.
   The default `--cores 2,4,6,8,10,0,12,13,14,15` fits a 6 P-core + 4 E-core Intel laptop (logical 0–11 = 6 P-cores with hyper-threading, 12–15 = 4 E-cores). The victim runs on P-core 2; co-runners fill the other 5 P-cores first (one logical core each), then the 4 E-cores. If `--topo` shows a different layout, pass `--cores` yourself.
   This laptop's L3 is 20 MB. The grid's working sets (256 KB – 256 MB) reach well past it.
3. Smoke test, about 1 minute: `python run_grid.py --quick`
   Roughly expect, at 128 MB with 9 heavy co-runners: gather and chase K=16 clearly above 1.3, chase K=1 near 1.2; 1 MB rows near 1.0.
4. Full run, about 3–4 hours: `python run_grid.py`
   It can be stopped and restarted; finished rows are skipped. A folder holds one set of settings: restarting with other `--cores`, `--reps`, `--target-ms` or `--seed` is refused, so pass a new `--out` for those, and on another machine.

To build the exe: `g++ -O2 -std=c++17 microbench.cpp -o microbench.exe`, or MSVC `cl /O2 /EHsc /std:c++17 microbench.cpp`. Never use fast-math.

## Output columns
| Column | Role |
|---|---|
| working_set_bytes, access_pattern, stride, mlp, compute_ratio, n_corunners, corunner_intensity | model inputs |
| slowdown | label = C_multi / C_solo (median of 5 interleaved pairs) |
| compute_iters, chains, corunner_type | also model inputs (settings of the run, known before measuring) |
| slowdown_std, c_solo_ns, c_multi_ns, accesses, timestamp | for checking and reproducing; never use these as model inputs |

Definitions:
- `mlp` = how many memory requests one thread can have in flight, as the code allows. For chase it's the number of independent chains K (1, 2, 4, 8, 16). seq, strided, and gather loads don't depend on each other, so the code sets no limit; those rows get `64`, a value above any core's miss buffers, meaning "unbounded". The hardware still caps the real number (about 13 on this laptop, judging by 78 ns ÷ 6 ns).
- `corunner_intensity` = pressure on the shared L3 and DRAM: the sum of each co-runner's solo bandwidth, measured on the core it actually runs on (GB/s). A co-runner whose working set fits in its private L2 (the light type, 256 KB) never reaches the shared resources, so it counts as 0. P-cores and E-cores deliver different bandwidth, so `corunner_bw.json` stores one value per co-runner type per core.
- n_corunners 1, 3, 5 use P-cores only; 9 adds all 4 E-cores. With P-cores only, 6 cores reach about 48 GB/s together.
- `compute_ratio` = 1 − t(memory only) / t(memory + compute), measured solo. It's approximate: an out-of-order core hides compute behind cache misses, so chase rows often show about 0 even with compute added.
- `metadata.json` holds the topology and settings. Fill in the CPU model, RAM speed, and channel count by hand (for threats to validity).

## Grid
8 working sets (256 KB – 256 MB) × 10 pattern settings (seq; gather; strided at 64/256/4096 B; chase at K = 1/2/4/8/16) × 4 compute levels × co-runner counts {1, 3, 5, 9} × co-runner types {light, heavy} = **2,560 rows**. Rows run in shuffled order so thermal drift doesn't line up with any one parameter. Rows with `slowdown_std > 0.05` are flagged; rerun them by deleting those rows and starting the script again.

## How chase works
The chase table is built with Sattolo's algorithm, so it is one cycle through every cache line. The K chains start evenly spaced along that cycle and never catch up with each other. K is a template parameter, so the chain positions stay in registers and the chains really run in parallel. v2's bug was that they didn't.
