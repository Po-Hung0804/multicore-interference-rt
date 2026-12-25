"""generate_data.py — generate E1 task sets from the model's results.csv (no verdicts).

Usage:
    python e1/generate_data.py model/results.csv
    python e1/generate_data.py model/results.csv --cores 4 --sets 200 --out data/e1

Input
    results.csv with measured_slowdown, predicted_slowdown (or s_true, s_*),
    n_corunners, corunner_type and the feature columns.
    Only heavy rows with n_corunners = cores - 1 are used (unless --include-light).

One task set
    * M cores (--cores), partitioned, tasks sorted by period on each core (RM priority)
    * 3-5 tasks per core on average (M times a random 3-5); utilizations from UUniFast-Discard (total U*M, each <= 1)
    * periods from {10, 20, 50, 100, 200} ms, implicit deadline D = P, C = u * P (solo time)
    * placed on cores by worst-fit decreasing utilization
    * each task gets one random row of results.csv: its features, s_true, predictions
    * --filter-solo (default on): keep the set only if it is RM-schedulable with slowdown 1,
      so every deadline miss later comes from interference, not from the set itself

Output
    tasksets.csv   one row per task:
        set, U_per_core, core, priority, period_ms, deadline_ms, C_solo_ms,
        run_id + features, s_true, prediction columns
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

PERIODS_MS = [10, 20, 50, 100, 200]
U_GRID = np.round(np.arange(0.30, 0.951, 0.05), 2)
FEATURES = ["run_id", "working_set_bytes", "access_pattern", "stride", "mlp",
            "compute_ratio", "n_corunners", "corunner_intensity"]


def uunifast_discard(n, total, rng, tries=1000):
    for _ in range(tries):
        out, left = [], total
        for i in range(1, n):
            nxt = left * rng.random() ** (1.0 / (n - i))
            out.append(left - nxt)
            left = nxt
        out.append(left)
        if max(out) <= 1.0:
            return out
    return None


def worst_fit(tasks, m):
    cores, load = [[] for _ in range(m)], [0.0] * m
    for t in sorted(tasks, key=lambda t: -t["u"]):
        k = int(np.argmin(load))
        cores[k].append(t)
        load[k] += t["u"]
    for ts in cores:
        ts.sort(key=lambda t: t["P"])
    return cores


def solo_ok(tasks):
    """RM response-time test with slowdown 1 (only used to filter sets)."""
    for i, t in enumerate(tasks):
        r = t["C"]
        while True:
            nxt = t["C"] + sum(math.ceil(r / tasks[j]["P"] - 1e-12) * tasks[j]["C"] for j in range(i))
            if nxt > t["P"] + 1e-12:
                return False
            if abs(nxt - r) < 1e-12:
                break
            r = nxt
    return True


def make_set(rows, m, u_core, rng, filter_solo, tries=200):
    for _ in range(tries):
        n = int(rng.integers(3, 6)) * m
        us = uunifast_discard(n, u_core * m, rng)
        if us is None:
            continue
        periods = rng.choice(PERIODS_MS, n) / 1000.0
        pick = rows.sample(n, replace=len(rows) < n, random_state=int(rng.integers(1 << 31)))
        tasks = [{"P": float(p), "C": float(u * p), "u": float(u), "row": r}
                 for u, p, (_, r) in zip(us, periods, pick.iterrows())]
        cores = worst_fit(tasks, m)
        if not filter_solo or all(solo_ok(ts) for ts in cores):
            return cores
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out", default="data/e1")
    ap.add_argument("--cores", type=int, default=4)
    ap.add_argument("--sets", type=int, default=200, help="task sets per utilization point")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--include-light", action="store_true")
    ap.add_argument("--no-filter-solo", dest="filter_solo", action="store_false")
    a = ap.parse_args()

    df = pd.read_csv(a.results)
    if "measured_slowdown" in df.columns:
        true_col, pred_cols = "measured_slowdown", [c for c in df.columns if c.startswith("predicted")]
    else:
        true_col, pred_cols = "s_true", [c for c in df.columns if c.startswith("s_") and c != "s_true"]

    n_co = a.cores - 1
    pool = df if a.include_light else df[df["corunner_type"] == "heavy"]
    pool = pool[pool["n_corunners"] == n_co].reset_index(drop=True)
    if pool.empty:
        raise SystemExit(f"--cores {a.cores} needs rows with n_corunners = {n_co}; "
                         f"the file has {sorted(df['n_corunners'].unique())}")
    print(f"{a.results}: {len(pool)} rows with {n_co} co-runners ({a.cores} cores)")

    rng = np.random.default_rng(a.seed)
    rows, set_id = [], 0
    for u in U_GRID:
        made = 0
        while made < a.sets:
            cores = make_set(pool, a.cores, float(u), rng, a.filter_solo)
            if cores is None:
                break
            for k, ts in enumerate(cores):
                for prio, t in enumerate(ts):
                    r = t["row"]
                    p_ms = round(t["P"] * 1000, 3)
                    rows.append({"set": set_id, "U_per_core": u, "core": k, "priority": prio,
                                 "period_ms": p_ms, "deadline_ms": p_ms,
                                 "C_solo_ms": round(t["C"] * 1000, 4),
                                 **{f: r[f] for f in FEATURES if f in r},
                                 "s_true": r[true_col], **{c: r[c] for c in pred_cols}})
            set_id += 1
            made += 1
        if made < a.sets:
            print(f"  U={u}: only {made} task sets")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "tasksets.csv", index=False)
    print(f"wrote {out / 'tasksets.csv'}: {len(rows)} tasks in {set_id} task sets")


if __name__ == "__main__":
    main()