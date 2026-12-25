"""
sweep the L0 parameter grid and write data/L0/measurement.csv
how to use (from the folder that holds microbencn.exe): 
    python run_grid.py  # full grid  about 4 hours
    python run_grid.py --quick  # 12 rows, to check everything works
    python run_grid.py --exe ./microbench --cores 0,1,2,3 --out data/other # other machine / Linux test
The script is resumable: rows already in measurements.csv are skipped, 
so you can stop it and start it again 

before a full run: plug in the laptop, set power mode to the "Best performance", 
close other apps (browser, window update)
"""

import argparse
import csv 
import itertools
import json 
import platform
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

MB = 1<<20
KB = 1<<10

# grid 

WORKING_SETS = [256 * KB, 1 * MB, 4 * MB, 16 * MB, 32 * MB, 64 * MB, 128 * MB, 256 * MB]

# (access pattern, stride bytes, chains)
PATTERNS = [
    ("seq", 0, 1),
    ("gather", 0, 1),
    ("strided", 64, 1),
    ("strided", 256, 1),
    ("strided", 4096, 1),
    ("chase", 0, 1),   # chase sweeps MLP: K independent chains per thread
    ("chase", 0, 2),
    ("chase", 0, 4),
    ("chase", 0, 8),
    ("chase", 0, 16)
]

# mlp (memory-level parallelism) features = memory requests one thread can have in flight, as the code allows
# chase : exactly K. 
# eq/gather/strided: no dependency between loads, so the code puts no limit on it
MLP_UNBOUNDED = 64
COMPUTE_ITERS = [0, 4, 16, 64]  # FP ops between accesses -> measured compute_ratio
N_CORUNNERS = [1, 3, 5, 9]
CORUNNER_TYPES = {  # name -> (pattern, working set, stride)
    "light": ("seq", 256 * KB, 0),     # fits in L2: little shared-resource pressure
    "heavy": ("gather", 128 * MB, 0),  # far beyond LLC, high MLP: saturates bandwidth
}

PRIVATE_CACHE_BYTES=2 * MB

QUICK = dict(
    WORKING_SETS=[1 * MB, 128 * MB],
    PATTERNS=[("chase", 0, 1), ("chase", 0, 16), ("gather", 0, 1)],
    COMPUTE_ITERS=[0],
    N_CORUNNERS=[1, 9],
    CORUNNER_TYPES=["heavy"],
)

FIELDS = [
    "run_id",
    # ---- model inputs (with compute_iters, chains, corunner_type below) ----
    "working_set_bytes", "access_pattern", "stride", "mlp", "compute_ratio",
    "n_corunners", "corunner_intensity",
    # ---- label ----
    "slowdown",
    # ---- extra, for checking and reproducing ----
    "slowdown_std", "c_solo_ns", "c_multi_ns", "compute_iters",
    "chains", "corunner_type", "accesses", "timestamp",
]

# rows noiser than this get flagged
STD_WARN = 0.05

def run_exe(exe, args, timeout=600):
    out=subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout)
    if out.returncode != 0:
        raise RuntimeError(f"{exe} {' '.join(args)} failed:\n{out.stderr.strip()}")
    return out.stdout.strip()

def workload_args(pattern, ws, stride, prefix="", chains=1):
    args = [f"--{prefix}ws", str(ws), f"--{prefix}pattern", pattern]
    if pattern == "strided":
        args += [f"--{prefix}stride", str(stride)]
    if pattern == "chase":
        args += [f"--{prefix}chains", str(chains)]
    return args

def mlp_of(pattern, chains):
    return chains if pattern == "chase" else MLP_UNBOUNDED

def row_key(ws, pattern, stride, chains, compute, n_co, co_type):
    return f"{ws}|{pattern}|{stride}|{chains}|{compute}|{n_co}|{co_type}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="microbench.exe" if sys.platform == "win32" else "./microbench")
    ap.add_argument("--out", default="data/l0")
    ap.add_argument("--cores", default="2,4,6,8,10,0,12,13,14,15",
                    help="victim core first, then co-runner cores in the order they are filled. "
                         "Default for a 6P+4E Intel laptop: victim on a P-core, co-runners on the "
                         "other 5 P-cores (one logical core each), then the 4 E-cores")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--target-ms", type=float, default=200)
    ap.add_argument("--cooldown", type=float, default=0.5, help="seconds to rest between rows")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
 
    exe = str(Path(a.exe).resolve())
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "measurements.csv"
    common = ["--cores", a.cores, "--reps", str(a.reps), "--target-ms", str(a.target_ms), "--seed", str(a.seed)]
 
    working_sets, patterns, computes, n_cos = WORKING_SETS, PATTERNS, COMPUTE_ITERS, N_CORUNNERS
    co_types = list(CORUNNER_TYPES)
    if a.quick:
        working_sets, patterns, computes = QUICK["WORKING_SETS"], QUICK["PATTERNS"], QUICK["COMPUTE_ITERS"]
        n_cos, co_types = QUICK["N_CORUNNERS"], QUICK["CORUNNER_TYPES"]
    max_co = len(a.cores.split(",")) - 1
    n_cos = [n for n in n_cos if n <= max_co]
 
    # 1) metadata: hardware, OS, settings — goes into threats to validity
    meta_path = out_dir / "metadata.json"
    if meta_path.exists():
        # rows and bandwidths measured with other settings must not be mixed in one folder
        old = json.loads(meta_path.read_text())["settings"]
        changed = [f"{k}: {old.get(k)} -> {getattr(a, k)}" for k in ("cores", "reps", "target_ms", "seed")
                   if old.get(k) != getattr(a, k)]
        if changed:
            raise SystemExit(f"{out_dir} was measured with other settings ({'; '.join(changed)}). "
                             "Use the same settings, or a new folder with --out.")
    else:
        meta = {
            "created": datetime.now().isoformat(timespec="seconds"),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "topology": json.loads(run_exe(exe, ["--topo"])),
            "settings": vars(a),
            "note": "fill in by hand: CPU model, RAM speed and channels, power mode",
        }
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"wrote {meta_path}")
 
    # 2) corunner_intensity = sum of the solo bandwidth of each co-runner, measured on
    #    the core it actually runs on (P-cores and E-cores deliver different bandwidth)
    co_cores = [c.strip() for c in a.cores.split(",")[1:]]
    bw_path = out_dir / "corunner_bw.json"
    bw = json.loads(bw_path.read_text()) if bw_path.exists() else {}
    for name in co_types:
        if not isinstance(bw.get(name), dict):  # old format (one number) -> remeasure
            bw[name] = {}
        pat, ws, stride = CORUNNER_TYPES[name]
        for core in co_cores:
            if core not in bw[name]:
                bw[name][core] = float(run_exe(exe, ["--bw", *workload_args(pat, ws, stride),
                                                     "--cores", core, "--reps", str(a.reps),
                                                     "--target-ms", str(a.target_ms), "--seed", str(a.seed)]))
                print(f"co-runner '{name}' on core {core}: {bw[name][core]:.2f} GB/s")
                bw_path.write_text(json.dumps(bw, indent=2))
    bw_path.write_text(json.dumps(bw, indent=2))
 
    def intensity(co_type, n_co):
        if CORUNNER_TYPES[co_type][1] <= PRIVATE_CACHE_BYTES:
            return 0.0
        return sum(bw[co_type][c] for c in co_cores[:n_co])
 
    # 3) the grid, in shuffled order so slow drift (heat) doesn't line up with one parameter
    grid = list(itertools.product(working_sets, patterns, computes, n_cos, co_types))
    random.Random(a.seed).shuffle(grid)
 
    done, last_id = set(), 0
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                done.add(row_key(int(r["working_set_bytes"]), r["access_pattern"], int(r["stride"]),
                                 int(r["chains"]), int(r["compute_iters"]), int(r["n_corunners"]),
                                 r["corunner_type"]))
                last_id = max(last_id, int(r["run_id"]))
    todo = [g for g in grid
            if row_key(g[0], g[1][0], g[1][1], g[1][2], g[2], g[3], g[4]) not in done]
    print(f"{len(grid)} rows in grid, {len(done)} already done, {len(todo)} to run")
 
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        next_id = last_id + 1            # not len(done) + 1: noisy rows may have been deleted
        t_start = time.time()
        for i, (ws, (pat, stride, chains), compute, n_co, co_type) in enumerate(todo, 1):
            co_pat, co_ws, co_stride = CORUNNER_TYPES[co_type]
            args = [*workload_args(pat, ws, stride, chains=chains), "--compute", str(compute),
                    "--n-co", str(n_co), *workload_args(co_pat, co_ws, co_stride, prefix="co-"), *common]
            try:
                line = run_exe(exe, args)
            except Exception as e:  # keep going; a failed row can be rerun later
                print(f"  row failed, skipped: {e}")
                continue
            (r_ws, r_pat, r_stride, _r_chains, r_iters, r_cratio, r_nco, _co_ws, _co_pat,
             r_acc, r_solo, r_multi, r_slow, r_std) = line.split(",")
            row = {
                "run_id": f"{next_id:05d}",
                "working_set_bytes": r_ws, "access_pattern": r_pat, "stride": r_stride,
                "mlp": mlp_of(pat, chains), "compute_ratio": r_cratio, "n_corunners": r_nco,
                "corunner_intensity": f"{intensity(co_type, n_co):.3f}",
                "slowdown": r_slow, "slowdown_std": r_std,
                "c_solo_ns": r_solo, "c_multi_ns": r_multi, "compute_iters": r_iters,
                "chains": chains, "corunner_type": co_type, "accesses": r_acc,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
            w.writerow(row)
            f.flush()
            next_id += 1
 
            flag = "  <-- noisy, consider rerunning" if float(r_std) > STD_WARN else ""
            flag += "  <-- slowdown < 0.95, check" if float(r_slow) < 0.95 else ""
            eta = (time.time() - t_start) / i * (len(todo) - i) / 60
            tag = f"/{stride}" if stride else (f" K={chains}" if pat == "chase" else "")
            print(f"[{i}/{len(todo)}] ws={ws // KB}KB {pat}{tag} "
                  f"compute={compute} n_co={n_co} {co_type}: slowdown={float(r_slow):.3f} "
                  f"(std {float(r_std):.3f}) ETA {eta:.0f} min{flag}")
            time.sleep(a.cooldown)
 
    print(f"done -> {csv_path}")
 
 
if __name__ == "__main__":
    main()