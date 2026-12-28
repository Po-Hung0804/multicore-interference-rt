"""
triage_e1.py -- E1 with a third answer: accept, reject, or "measure this task first".

A point prediction gives RTA one number per task and hides how sure the model is. Here each
prediction becomes an interval, and RTA runs on both ends:
    schedulable with every upper bound      -> accept
    not schedulable with every lower bound  -> reject
    otherwise                               -> measure the task that matters most, and repeat

Interval (split-conformal style)
    ratio = measured / predicted slowdown, on heavy rows of results.csv that are NOT used by the
    task sets: the nearest co-runner counts below and above the one the task sets use (1 and 5
    for 4 cores). Bounds are prediction x the lower / upper LEVEL quantile of that ratio.
    Two groups get their own quantiles: working sets that fit the shared L3 but not a private L2
    (co-runners can evict them, so they are hard to predict), and all the others.

Which task to measure
    Take the task closest to missing its deadline under the upper bounds, at its best scheduling
    point, and measure the unmeasured task there whose interval width adds the most demand.

What this does not give: a guarantee. The calibration rows have other co-runner counts, the bounds
hold per task and not per task set, and "measuring" returns the same median slowdown that defines
the truth (see the noise rows for a less ideal measurement).

Usage:
    python e1/triage_e1.py data/e1/tasksets.csv model/results.csv --out data/e1
Output:
    triage_summary.csv, triage_by_u.csv, e1_triage.png
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

LEVEL = 0.9
NOISE = 0.03            # same run-to-run noise as the jitter in E2
NOISE_SEEDS = 10


# ------------------------------------------------------------- schedulability --
def demand_matrices(g):
    """RM schedulability of one task set as a linear test in the slowdowns s.

    Task i meets its deadline iff at some scheduling point t <= D_i its own demand plus that of the
    higher-priority tasks on its core fits: min over t of (A[i, t] @ s) <= 1. Exact for D = P.
    """
    P, C, D, core = (g[c].to_numpy() for c in ("period_ms", "C_solo_ms", "deadline_ms", "core"))
    points = np.unique([k * p for p in P for k in range(1, int(P.max() // p) + 1)])
    jobs = np.ceil(points[None, :] / P[:, None] - 1e-9)
    A = np.full((len(g), len(points), len(g)), 1e9)        # 1e9: point after the deadline, unusable
    for i in range(len(g)):
        use = points <= D[i] + 1e-9
        A[i, use] = 0.0
        for j in range(i):                                 # rows are sorted by core, then priority
            if core[j] == core[i]:
                A[i, use, j] = jobs[j, use] * C[j] / points[use]
        A[i, use, i] = C[i] / points[use]
    return A


def schedulable(A, s):
    return (A @ s).min(axis=1).max() <= 1 + 1e-9


# ------------------------------------------------------------------ intervals --
def between_l2_and_l3(rows, l2, l3):
    ws = rows["working_set_bytes"].to_numpy()
    return (ws > l2) & (ws <= l3)


def conformal_bounds(cal, pool, cal_group, pool_group, level=LEVEL, use_model=True):
    """Lower and upper slowdown bound for every pool row; one-sided `level` quantiles per group."""
    lo, hi = np.ones(len(pool)), np.ones(len(pool))
    for k in np.unique(pool_group):
        c = cal[cal_group == k]
        base = c["pred"].to_numpy() if use_model else 1.0
        ratio = np.sort(c["true"].to_numpy() / base)
        n = len(ratio)
        up, down = math.ceil((n + 1) * level), math.floor((n + 1) * (1 - level) + 1e-9)
        if up > n or down < 1:
            raise ValueError(f"only {n} calibration rows in a group: too few for level {level}")
        m = pool_group == k
        base = pool["pred"].to_numpy()[m] if use_model else 1.0
        lo[m], hi[m] = np.maximum(1.0, base * ratio[down - 1]), np.maximum(1.0, base * ratio[up - 1])
    return lo, hi


# --------------------------------------------------------------------- triage --
def triage(sets, true, pred, lo, hi, rule="influence", noise=0.0, seed=0, known=None):
    """Verdict and number of measurements per task set. `known` (a dict) keeps measured workloads
    from one set to the next; without it every set starts from nothing."""
    rng = np.random.default_rng(seed)
    verdicts, counts = [], []
    for A, w in sets:
        l, h, open_ = lo[w].copy(), hi[w].copy(), np.ones(len(w), dtype=bool)
        if known is not None:
            for i, x in enumerate(w):
                if x in known:
                    l[i] = h[i] = known[x]
                    open_[i] = False
        n = 0
        while True:
            if schedulable(A, h):
                verdicts.append(True)
                break
            if not schedulable(A, l):
                verdicts.append(False)
                break
            if rule == "influence":
                load = A @ h
                i = load.min(axis=1).argmax()              # the task closest to (or past) its deadline
                score = A[i, load[i].argmin()] * (h - l)
                if score[open_].max() <= 0:                # it is fully measured: look at any open task
                    score = h - l
            elif rule == "largest prediction":
                score = pred[w]
            else:
                score = rng.random(len(w))
            j = int(np.where(open_, score, -1.0).argmax())
            s = true[w[j]]
            if noise:
                s = max(1.0, s * math.exp(rng.normal(0.0, noise)))
            l[j] = h[j] = s
            open_[j] = False
            n += 1
            if known is not None:
                known[w[j]] = s
        counts.append(n)
    return np.array(verdicts), np.array(counts)


def one_measurement(sets, true, pred, budget):
    """Same number of measurements without intervals: spend one each on the `budget` task sets whose
    point prediction is closest to the schedulability limit, on the task that loads the critical point most."""
    verdicts = point_verdicts(sets, pred)
    load = np.array([(A @ pred[w]).min(axis=1).max() for A, w in sets])
    counts = np.zeros(len(sets), dtype=int)
    for k in np.argsort(np.abs(np.log(load)), kind="stable")[:budget]:
        A, w = sets[k]
        s = pred[w].copy()
        demand = A @ s
        i = demand.min(axis=1).argmax()
        j = int((A[i, demand[i].argmin()] * s).argmax())
        s[j] = true[w[j]]
        verdicts[k], counts[k] = schedulable(A, s), 1
    return verdicts, counts


def rates(verdict, truth):
    return {"correct_%": 100 * (verdict == truth).mean(), "unsafe_%": 100 * (verdict & ~truth).mean(),
            "pessimistic_%": 100 * (~verdict & truth).mean()}


def point_verdicts(sets, s):
    return np.array([schedulable(A, s[w]) for A, w in sets])


def compare(cal, pool, sets, l2, l3, level):
    """Plain prediction and triage on one pool; used for the bootstrap and other co-runner counts."""
    true, pred = pool["true"].to_numpy(), pool["pred"].to_numpy()
    truth = point_verdicts(sets, true)
    lo, hi = conformal_bounds(cal, pool, between_l2_and_l3(cal, l2, l3), between_l2_and_l3(pool, l2, l3), level)
    v, n = triage(sets, true, pred, lo, hi)
    return rates(point_verdicts(sets, pred), truth), {**rates(v, truth), "measured": n.mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tasksets", nargs="?", default="data/e1/tasksets.csv")
    ap.add_argument("results", nargs="?", default="model/results.csv")
    ap.add_argument("--metadata", default="L0/data/l0/metadata.json", help="cache sizes of the platform")
    ap.add_argument("--out", default="data/e1")
    ap.add_argument("--pred", default="predicted_slowdown")
    ap.add_argument("--level", type=float, default=LEVEL)
    ap.add_argument("--bootstrap", type=int, default=100, help="draws for the uncertainty ranges (0 = skip)")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    caches = json.loads(Path(a.metadata).read_text())["topology"]["caches"]
    l2 = min(c["size_bytes"] for c in caches if c["level"] == 2)       # the P-core L2: the victim ran there
    l3 = max(c["size_bytes"] for c in caches if c["level"] == 3)

    df = pd.read_csv(a.tasksets).sort_values(["set", "core", "priority"], kind="stable")
    res = pd.read_csv(a.results)
    heavy = res[res["corunner_type"] == "heavy"].copy()
    heavy["true"] = heavy["measured_slowdown"].clip(lower=1.0)
    heavy["pred"] = heavy[a.pred].clip(lower=1.0)

    n_co = df["core"].nunique() - 1
    pool = heavy[heavy["n_corunners"] == n_co].reset_index(drop=True)
    counts = sorted(heavy["n_corunners"].unique())
    near = [max((c for c in counts if c < n_co), default=None), min((c for c in counts if c > n_co), default=None)]
    cal = heavy[heavy["n_corunners"].isin([c for c in near if c is not None])].reset_index(drop=True)
    if None in near:
        print("WARNING: no calibration rows on one side of this co-runner count; the bounds will be unreliable")
    index = {r: i for i, r in enumerate(pool["run_id"])}
    if not set(df["run_id"]) <= set(index):
        raise SystemExit("the task sets use rows that are not in the heavy pool of results.csv")

    groups = list(df.groupby("set"))
    sets = [(demand_matrices(g), g["run_id"].map(index).to_numpy()) for _, g in groups]
    util = np.array([g["U_per_core"].iloc[0] for _, g in groups])
    true, pred = pool["true"].to_numpy(), pool["pred"].to_numpy()
    truth = point_verdicts(sets, true)
    print(f"{len(sets)} task sets, {len(pool)} workloads; calibration: {len(cal)} heavy rows with "
          f"{[int(c) for c in near if c is not None]} co-runners; hard group: {l2 >> 20} MB < working set <= {l3 >> 20} MB")

    cg, pg = between_l2_and_l3(cal, l2, l3), between_l2_and_l3(pool, l2, l3)
    try:
        lo, hi = conformal_bounds(cal, pool, cg, pg, a.level)
    except ValueError as e:
        raise SystemExit(e)
    one_c, one_p = np.zeros(len(cal)), np.zeros(len(pool))
    print(f"coverage on the task sets' workloads: upper bound {100 * (true <= hi).mean():.0f}%, "
          f"lower bound {100 * (true >= lo).mean():.0f}% (target {100 * a.level:.0f}%)")

    rows = []

    def add(name, verdict, n):
        rows.append({"method": name, **rates(verdict, truth), "measured_per_set": n.mean(),
                     "sets_without_measuring_%": 100 * (n == 0).mean()})

    none = np.zeros(len(sets), dtype=int)
    add("prediction", point_verdicts(sets, pred), none)
    add("upper bound only", point_verdicts(sets, hi), none)
    main_v, main_n = triage(sets, true, pred, lo, hi)
    add("triage", main_v, main_n)
    add("same measurements, no intervals", *one_measurement(sets, true, pred, int(main_n.sum())))
    add("triage, largest prediction first", *triage(sets, true, pred, lo, hi, "largest prediction"))
    add("triage, random task", *triage(sets, true, pred, lo, hi, "random", seed=a.seed))
    add("triage, one group", *triage(sets, true, pred, *conformal_bounds(cal, pool, one_c, one_p, a.level)))
    add("triage, prediction +-10%", *triage(sets, true, pred, np.maximum(1.0, 0.9 * pred), 1.1 * pred))
    add("triage, no model", *triage(sets, true, pred, *conformal_bounds(cal, pool, cg, pg, a.level, use_model=False)))
    for level in (0.8, 0.95):
        try:
            add(f"triage, {100 * level:.0f}% bounds", *triage(sets, true, pred, *conformal_bounds(cal, pool, cg, pg, level)))
        except ValueError as e:
            print(f"skipped {level}: {e}")
    noisy = [triage(sets, true, pred, lo, hi, noise=NOISE, seed=a.seed + k) for k in range(NOISE_SEEDS)]
    r = pd.DataFrame([{**rates(v, truth), "measured_per_set": n.mean(),
                       "sets_without_measuring_%": 100 * (n == 0).mean()} for v, n in noisy])
    rows.append({"method": f"triage, {100 * NOISE:.0f}% measurement noise", **r.mean()})
    summary = pd.DataFrame(rows)
    print("\n== all task sets ==")
    print(summary.round(2).to_string(index=False))

    known = {}
    triage(sets, true, pred, lo, hi, known=known)
    print(f"\nremembering measurements from set to set: {len(known)} of {len(pool)} workloads end up measured")

    by_u = pd.DataFrame([{"U_per_core": u, **{f"prediction_{k}": x for k, x in rates(point_verdicts(
        [s for s, m in zip(sets, util == u) if m], pred), truth[util == u]).items()},
        **{f"triage_{k}": x for k, x in rates(main_v[util == u], truth[util == u]).items()},
        "measured_per_set": main_n[util == u].mean()} for u in np.unique(util)])
    print("\n== by utilization ==")
    print(by_u.round(2).to_string(index=False))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(out / "triage_summary.csv", index=False)
    by_u.round(4).to_csv(out / "triage_by_u.csv", index=False)
    print(f"\nwrote {out / 'triage_summary.csv'} and {out / 'triage_by_u.csv'}")

    rng = np.random.default_rng(a.seed)
    print("\n== same method, other co-runner counts (task sets redrawn from those rows) ==")
    for n, near_n in [(1, [3, 5]), (5, [1, 3]), (9, [3, 5])]:
        p = heavy[heavy["n_corunners"] == n].reset_index(drop=True)
        c = heavy[heavy["n_corunners"].isin(near_n)].reset_index(drop=True)
        if len(p) == 0 or len(c) == 0:
            continue
        try:
            plain, tri = compare(c, p, [(A, rng.integers(0, len(p), len(w))) for A, w in sets], l2, l3, a.level)
        except ValueError as e:
            print(f"{n} co-runners: skipped, {e}")
            continue
        print(f"{n} co-runners, calibrated on {near_n}: correct {plain['correct_%']:.1f} -> {tri['correct_%']:.1f}%, "
              f"unsafe {plain['unsafe_%']:.1f} -> {tri['unsafe_%']:.1f}%, {tri['measured']:.2f} measured per set")

    if a.bootstrap:
        sub, draws = sets[::7], []
        for _ in range(a.bootstrap):
            p = pool.iloc[rng.integers(0, len(pool), len(pool))].reset_index(drop=True)
            c = cal.iloc[rng.integers(0, len(cal), len(cal))].reset_index(drop=True)
            try:
                plain, tri = compare(c, p, [(A, rng.integers(0, len(p), len(w))) for A, w in sub], l2, l3, a.level)
            except ValueError:              # too few calibration rows of one group in this draw
                continue
            draws.append({**{f"prediction {k}": v for k, v in plain.items()}, **{f"triage {k}": v for k, v in tri.items()},
                          "gain in correct_%": tri["correct_%"] - plain["correct_%"]})
        if draws:
            q = pd.DataFrame(draws).quantile([0.025, 0.5, 0.975]).T
            q.columns = ["2.5%", "median", "97.5%"]
            print(f"\n== {len(draws)} bootstrap draws of the workloads and calibration rows, {len(sub)} task sets each ==")
            print(q.round(2).to_string())
        else:
            print("\nbootstrap skipped: every draw had too few calibration rows")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipped the plot (pip install matplotlib)")
        return
    grey, blue = "#666666", "#257de0"
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, k, title in ((axes[0], "correct_%", "Correct verdicts (%)"), (axes[1], "unsafe_%", "Unsafe verdicts (%)")):
        ax.plot(by_u["U_per_core"], by_u[f"prediction_{k}"], color=grey, linewidth=2, linestyle="--",
                marker="o", markersize=4, label="prediction only")
        ax.plot(by_u["U_per_core"], by_u[f"triage_{k}"], color=blue, linewidth=2, marker="o", markersize=4,
                label="accept / reject / measure")
        ax.set_title(title)
    axes[0].set_ylim(0, 103)
    axes[0].legend(fontsize=9, loc="lower left")
    axes[2].bar(by_u["U_per_core"], by_u["measured_per_set"], width=0.035, color=blue)
    axes[2].set_title("Tasks measured per set")
    for ax in axes:
        ax.set_xlabel("utilization per core when running alone")
        ax.grid(axis="y", color="#e7e7e7")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[1].set_ylim(0, None)
    fig.suptitle("E1 with a third answer: measure the task that matters most before deciding")
    fig.tight_layout()
    fig.savefig(out / "e1_triage.png", dpi=150)
    print(f"wrote {out / 'e1_triage.png'}")


if __name__ == "__main__":
    main()
