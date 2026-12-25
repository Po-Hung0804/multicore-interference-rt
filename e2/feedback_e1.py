"""
feedback_e1.py -- E2 on the E1 task sets :what does the system do when a prediction is wrong?

Usage:
    python e2/feedback_e1.py data/e1/tasksets.csv --util 0.7,0.8,0.85 --sets 100 --out data/e2

Input 
    tasksets.csv from generate_data.py: one row per task with set, U_per_core, core, priority, period_ms, 
    deadline_ms, C_solo_ms, s_true and the s_prediction columns
    The same task sets as E1, so the two experiments can compare directly.

System being simulated 
    M real-time cores (partitioned RM, as in tasksets.csv). The interference comes from 
    memory-heavy best-effort work (the heavy co-runners the slowdowns were measured with).
    The only knob is the best-effort duty cycle d (0 to 1), shared by all cores:
    the best-effort work runs a fraction d of the time and sleep the rest.
    best-effort work: no deadline, runs when resources are free (e.g. logging, file compression)

The feedback cycle (answer to "if we miss deadline, what do we do?")
    1. feedforward : pick d with RTA, using the model's predicted slowdown
    2. measure : every finished job tells us how slow that task really ran
    3. correct : Level 1 updates that task's correction factor alpha_i
                 (fast when the prediction was too low, slow when too high)
    4. re-plan : every control tick (100 ms) re-run RTA on all cores with alpha_i * spred
                 and take the largest d it accepts

System Model assumptions (state these in the report)
    1. While best-effort work sleeps, a task runs at solo speed. At duty cycle d the  
    effective slowdown is s_eff = 1 / (d / s_on + (1-d)).

    2. Each job's slowdown gets +-3% random jitter (our measured run-to-run noise).

    3. A job still running at its next release makes that release a skipped job; 
    a late finish and a skip both count as deadline miss.

    4. RTA here uses floats; on the E1 task sets it gives the same verdict as the 
    Fraction-based RTA in rta_e1.py for every set

Policies
    no_throttle    d=1 always (= ignore interference)
    static_worst   d from RTA with one worst-case slowdown for every task, never changed
    ff_only        d from RTA with the predictions, never changed (open loop)
    miss_aimd      no model, no estimation: cut d after a deadline miss, raise it slowly otherwise
    fb_only        Level 1 without the model: every task starts at slowdown 1
    fb_mean        Level 1 without the model: every task starts at the mean measured slowdown
    fb_p90         Level 1 without the model: every task starts at the 90th percentile
                   (fb_mean / fb_p90 take their constant from the evaluated tasks themselves,
                   which favours these two baselines)
    ff_L1          predictions + Level 1 (per-task correction)  (main proposal)

Scenarios
    1_accurate  prediction used as they are
    2_underestimate    the predicted interference (s - 1) is 20% too low. Scaling s itself would push
                       most predictions to 1, i.e. remove the model instead of making it wrong
    3_load_jump     best-effort load grows 1.5x at t=5s (the environment changes)
    
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

D_GRID = np.round(np.arange(1.0, -0.001, -0.05), 2)
TICK=0.1
JITTER=0.03
HORIZON=10.0
START = 0.5 
POLICIES = ["no_throttle", "static_worst", "ff_only", "miss_aimd", "fb_only", "fb_mean", "fb_p90", "ff_L1"]
SCENARIOS = {
    "1_accurate": "predictions used as they are",
    "2_underestimate": "predicted interference is 20% too low",
    "3_load_jump": "best-effort load grows 1.5x at t = 5 s",
}

USE_L1 = ("ff_L1", "fb_only", "fb_mean", "fb_p90")   # policies that learn from every job
AIMD_UP, AIMD_DOWN = 0.005, 0.5
SWEEP_UP = [0.005, 0.01, 0.02, 0.05, 0.1]
SWEEP_DOWN = [0.5, 0.8, 0.9]
COLORS = {"no_throttle": "grey", "static_worst": "black", "ff_only": "#d62728",
          "miss_aimd": "#e69f00", "fb_only": "#9ecae1",
          "fb_mean": "#74c476", "fb_p90": "#9467bd", "ff_L1": "#1f77b4"}

def s_eff(s_on, d):
    return 1.0 / (d / s_on + (1.0 - d))


def rta_core(tasks, s):
    c = [t["C"] * si for t, si in zip(tasks, s)]
    for i, t in enumerate(tasks):
        r = c[i]
        while True:
            nxt = c[i] + sum(math.ceil(r / tasks[j]["P"] - 1e-12) * c[j] for j in range(i))
            if nxt > t["D"] + 1e-12:
                return False
            if abs(nxt - r) < 1e-12:
                break
            r = nxt
    return True

def plan_d(cores, s_on):
    # find the most safe d
    for d in D_GRID:
        if all(rta_core(ts, [s_eff(max(1.0, s), d) for s in ss]) for ts, ss in zip(cores, s_on)):
            return float(d)
    return 0.0

def slowdown_constants(df):
    """The constants the model-free baselines use, from the measured slowdowns of all tasks."""
    return {"fb_mean": float(df["s_true"].mean()), "fb_p90": float(df["s_true"].quantile(0.9))}

def start_estimates(cores, policy, scenario, s_const):
    """Slowdown each task is assumed to have before any job has been measured."""
    if policy == "fb_only":                    # no model: start from 'no interference'
        return [[1.0] * len(ts) for ts in cores]
    if policy in s_const:                      # no model: one constant for every task
        return [[s_const[policy]] * len(ts) for ts in cores]
    s_pred = [[max(1.0, t["s_pred"]) for t in ts] for ts in cores]
    if scenario == "2_underestimate":
        s_pred = [[1.0 + 0.8 * (s - 1.0) for s in ss] for ss in s_pred]
    return s_pred

def simulate(cores, policy, scenario, s_worst, s_const, rng, aimd_up=AIMD_UP, aimd_down=AIMD_DOWN):
    """Run all cores together for HORIZON seconds under one policy. Returns miss ratio, mean d, timeline."""
    use_l1 = policy in USE_L1
    s_true = [[t["s_true"] for t in ts] for ts in cores]
    s_pred = start_estimates(cores, policy, scenario, s_const)
    alpha = [[1.0] * len(ts) for ts in cores]

    def load(t):
        return 1.5 if scenario == "3_load_jump" and t >= 5.0 - 1e-9 else 1.0

    truth_cache = {}

    def truth_ok(dd, t):
        """Ground truth: would RTA with the real slowdowns accept duty cycle dd right now?"""
        key = (dd, load(t))
        if key not in truth_cache:
            truth_cache[key] = all(
                rta_core(ts, [s_eff(max(1.0, 1.0 + (s - 1.0) * key[1]), dd) for s in ss])
                for ts, ss in zip(cores, s_true))
        return truth_cache[key]

    def corrected():
        return [[a * s for a, s in zip(aa, ss)] for aa, ss in zip(alpha, s_pred)]

    if policy in ("no_throttle", "miss_aimd"):
        d = 1.0
    elif policy == "static_worst":
        d = plan_d(cores, [[s_worst] * len(ts) for ts in cores])
    else:
        d = plan_d(cores, s_pred)          # feedforward: ff_only keeps it, ff_L1/fb_only re-plan it

    m = len(cores)
    next_rel = [[0.0] * len(ts) for ts in cores]
    job = [[None] * len(ts) for ts in cores]
    t, next_tick = 0.0, TICK
    releases = misses = 0
    win_miss, win_rel, d_area = 0, 0, 0.0
    timeline = []                          # per tick: (time, d, misses, unsafe, releases)

    while t < HORIZON - 1e-12:
        # which job runs on each core (highest priority = lowest index) and how fast
        run, speed = [None] * m, [None] * m
        t_next = min(next_tick, HORIZON, min(min(r) for r in next_rel))
        for k in range(m):
            i = next((i for i, j in enumerate(job[k]) if j is not None), None)
            if i is not None:
                j = job[k][i]
                se = s_eff(1.0 + (s_true[k][i] * j["jit"] - 1.0) * load(t), d)
                run[k], speed[k] = i, se
                t_next = min(t_next, t + j["rem"] * se)
        dt = t_next - t
        d_area += d * dt
        for k in range(m):
            if run[k] is not None:
                j = job[k][run[k]]
                j["rem"] -= dt / speed[k]
                j["exec"] += dt
                j["dsum"] += d * dt
        t = t_next

        # completions: measure, and (Level 1) correct this task's prediction
        for k in range(m):
            i = run[k]
            if i is None or job[k][i]["rem"] > 1e-12:
                continue
            j, task = job[k][i], cores[k][i]
            rd = (t - j["rel"]) / task["D"]          # response time / deadline
            if rd > 1.0 + 1e-9:
                misses += 1
                win_miss += 1
            if use_l1 and j["exec"] > 0:
                d_avg = j["dsum"] / j["exec"]
                inv = task["C"] / j["exec"] - (1.0 - d_avg)      # = d_avg / s_on
                a = alpha[k][i]
                if d_avg >= 0.2 and inv > 1e-6:
                    ratio = (d_avg / inv) / s_pred[k][i]          # measured s_on / predicted
                    a = ratio if ratio > a else 0.9 * a + 0.1 * ratio
                elif rd > 1.0 + 1e-9:
                    # d too low to back out s_on reliably, but the job was late: the estimate is too low
                    a *= 1.1
                alpha[k][i] = min(max(a, 0.5), 10.0)
            job[k][i] = None

        # releases
        for k in range(m):
            for i, task in enumerate(cores[k]):
                if next_rel[k][i] <= t + 1e-12:
                    releases += 1
                    win_rel += 1
                    if job[k][i] is not None:                     # still running: skip this release
                        misses += 1
                        win_miss += 1
                        if use_l1:                                # a skip means the estimate is too low
                            alpha[k][i] = min(alpha[k][i] * 1.1, 10.0)
                    else:
                        job[k][i] = {"rem": task["C"], "rel": next_rel[k][i], "exec": 0.0, "dsum": 0.0,
                                     "jit": float(np.exp(rng.normal(0.0, JITTER)))}
                    next_rel[k][i] += task["P"]

        # control tick: re-plan d
        if next_tick <= t + 1e-12:
            # unsafe window: the controller ran with a d that RTA with the real slowdowns rejects
            timeline.append((round(t, 3), d, win_miss, 0.0 if truth_ok(d, t - 1e-9) else 1.0, win_rel))
            if use_l1:
                d = plan_d(cores, corrected())     # re-plan with alpha_i * s_pred
            elif policy == "miss_aimd":            # count misses only: cut fast, grow back slowly
                d = d * aimd_down if win_miss else min(1.0, d + aimd_up)
            win_miss, win_rel = 0, 0
            next_tick += TICK

    return {"miss_ratio": misses / max(releases, 1), "mean_d": d_area / HORIZON, "timeline": timeline}


def window_miss(timeline, keep):
    """Miss ratio over the ticks whose time passes keep(t)."""
    rel = sum(x[4] for x in timeline if keep(x[0]))
    return sum(x[2] for x in timeline if keep(x[0])) / max(rel, 1)


def steady(t):
    """After the start-up, and (scenario 3) away from the jump at 5 s."""
    return 2.0 < t <= 5.0 or t > 7.0

def load_sets(df, pred_col):
    """tasksets.csv -> {set_id: (U, [core0 tasks, core1 tasks, ...])}, tasks sorted by priority."""
    out = {}
    for sid, g in df.groupby("set"):
        cores = []
        for _, c in g.sort_values(["core", "priority"]).groupby("core"):
            cores.append([{"P": r.period_ms / 1000, "D": r.deadline_ms / 1000, "C": r.C_solo_ms / 1000,
                           "s_true": r.s_true, "s_pred": getattr(r, pred_col)}
                          for r in c.itertuples()])
        out[sid] = (g["U_per_core"].iloc[0], cores)
    return out

def run_sweep(utils, chosen_by_u, s_worst, s_const, seed, summary, out):
    """Every miss-counter setting vs ff_L1 and fb_only: does any setting beat estimation?"""
    rows = []
    for u in utils:
        chosen = chosen_by_u[u]
        for sc in SCENARIOS:
            for up in SWEEP_UP:
                for down in SWEEP_DOWN:
                    res = [simulate(c, "miss_aimd", sc, s_worst, s_const, np.random.default_rng(seed + k), up, down)
                           for k, c in enumerate(chosen)]
                    rows.append({"U_per_core": u, "scenario": sc, "up": up, "down": down,
                                 "miss_ratio_%": 100 * np.mean([r["miss_ratio"] for r in res]),
                                 "mean_duty_cycle": np.mean([r["mean_d"] for r in res])})
            print(f"  sweep U = {u}, {sc}: done")
    sw = pd.DataFrame(rows)
    sw.round(4).to_csv(out / "e2_sweep.csv", index=False)

    print("\n== miss counter (all settings) vs ff_L1 ==")
    for u in utils:
        for sc in SCENARIOS:
            f = summary[(summary.U_per_core == u) & (summary.scenario == sc) & (summary.policy == "ff_L1")].iloc[0]
            g = sw[(sw.U_per_core == u) & (sw.scenario == sc)]
            beats = g[(g.mean_duty_cycle >= f.mean_duty_cycle) & (g["miss_ratio_%"] <= f["miss_ratio_%"])]
            same_d = g[g.mean_duty_cycle >= f.mean_duty_cycle - 0.01]["miss_ratio_%"]
            same_m = g[g["miss_ratio_%"] <= 1.15 * f["miss_ratio_%"]]["mean_duty_cycle"]
            print(f"U = {u} {sc:16s} ff_L1: miss {f['miss_ratio_%']:.3f}%, d {f.mean_duty_cycle:.3f} | "
                  f"settings that beat it: {len(beats)}/{len(g)} | "
                  f"miss counter at the same d: {same_d.min() if len(same_d) else float('nan'):.3f}% | "
                  f"d at the same miss: {same_m.max() if len(same_m) else float('nan'):.3f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(utils), len(SCENARIOS), figsize=(15, 4.2 * len(utils)), squeeze=False)
        for r, u in enumerate(utils):
            for c, sc in enumerate(SCENARIOS):
                ax = axes[r, c]
                g = sw[(sw.U_per_core == u) & (sw.scenario == sc)]
                for down, mk in zip(SWEEP_DOWN, "os^"):
                    s = g[g.down == down].sort_values("up")
                    ax.plot(s.mean_duty_cycle, s["miss_ratio_%"], marker=mk, color=COLORS["miss_aimd"],
                            label=f"miss counter (cut x{down})")
                p = summary[(summary.U_per_core == u) & (summary.scenario == sc)].set_index("policy")
                ax.scatter(p.loc["fb_only", "mean_duty_cycle"], p.loc["fb_only", "miss_ratio_%"], s=200,
                           facecolors="none", edgecolors=COLORS["ff_L1"], linewidths=2, zorder=5,
                           label="fb_only (no model)")
                ax.scatter(p.loc["ff_L1", "mean_duty_cycle"], p.loc["ff_L1", "miss_ratio_%"], s=240,
                           color=COLORS["ff_L1"], marker="*", zorder=6, label="ff_L1 (prediction + feedback)")
                ax.set_ylim(0, None)
                ax.grid(alpha=0.3)
                if r == 0:
                    ax.set_title(f"{sc}: {SCENARIOS[sc]}", fontsize=10)
                if c == 0:
                    ax.set_ylabel(f"U = {u}\ndeadline misses (%)")
                if r == len(utils) - 1:
                    ax.set_xlabel("best-effort duty cycle d (higher = better)")
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=5, fontsize=9, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(out / "e2_pareto.png", dpi=150)
        print(f"wrote {out / 'e2_pareto.png'}")
    except ImportError:
        print("matplotlib not installed: skipped the sweep plot")
    print(f"wrote {out / 'e2_sweep.csv'}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tasksets", nargs="?", default="data/e1/tasksets.csv")
    ap.add_argument("--out", default="data/e2")
    ap.add_argument("--util", default="0.8", help="comma-separated U_per_core values from tasksets.csv")
    ap.add_argument("--sets", type=int, default=100, help="task sets per U (the first N in tasksets.csv)")
    ap.add_argument("--pred", default=None, help="prediction column (default: the first predicted*/s_* column)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sweep", action="store_true",
                    help=f"also run all {len(SWEEP_UP) * len(SWEEP_DOWN)} miss-counter settings (slow)")
    a = ap.parse_args()

    df = pd.read_csv(a.tasksets)
    pred_col = a.pred or next(c for c in df.columns
                              if c.startswith("predicted") or (c.startswith("s_") and c != "s_true"))
    s_worst = float(df["s_true"].max())
    s_const = slowdown_constants(df)
    utils = [round(float(u), 2) for u in a.util.split(",")]
    sets = load_sets(df[df["U_per_core"].round(2).isin(utils)], pred_col)
    m = len(next(iter(sets.values()))[1])
    print(f"{a.tasksets}: {m} cores, prediction column '{pred_col}', worst measured slowdown {s_worst:.2f}, "
          f"constants: " + ", ".join(f"{k} {v:.3f}" for k, v in s_const.items()))

    rows, lines, chosen_by_u = [], {}, {}
    for u in utils:
        chosen = [cores for (uu, cores) in sets.values() if round(uu, 2) == u][:a.sets]
        chosen_by_u[u] = chosen
        print(f"\nU_per_core = {u}: {len(chosen)} task sets x {len(POLICIES)} policies x {len(SCENARIOS)} scenarios")
        for sc in SCENARIOS:
            for pol in POLICIES:
                res = [simulate(c, pol, sc, s_worst, s_const, np.random.default_rng(a.seed + k))
                       for k, c in enumerate(chosen)]
                rows.append({"U_per_core": u, "scenario": sc, "policy": pol,
                             "miss_ratio_%": 100 * np.mean([r["miss_ratio"] for r in res]),
                             "sets_with_miss_%": 100 * np.mean([r["miss_ratio"] > 0 for r in res]),
                             # start-up: before the controller has learned anything
                             "miss_start_%": 100 * np.mean([window_miss(r["timeline"], lambda x: x <= START)
                                                            for r in res]),
                             "sets_miss_start_%": 100 * np.mean([sum(x[2] for x in r["timeline"] if x[0] <= START) > 0
                                                                 for r in res]),
                             "miss_steady_%": 100 * np.mean([window_miss(r["timeline"], steady) for r in res]),
                             "mean_duty_cycle": np.mean([r["mean_d"] for r in res]),
                             # share of task sets whose current d is unsafe (truth RTA rejects it)
                             "unsafe_first_%": 100 * np.mean([r["timeline"][0][3] for r in res]),
                             "unsafe_last_%": 100 * np.mean([r["timeline"][-1][3] for r in res]),
                             "unsafe_time_%": 100 * np.mean([np.mean([x[3] for x in r["timeline"]]) for r in res])})
                tl = np.array([[x[1:4] for x in r["timeline"]] for r in res])
                lines[(u, sc, pol)] = (np.array([x[0] for x in res[0]["timeline"]]),
                                       tl[:, :, 0].mean(0), tl[:, :, 1].mean(0),
                                       100 * tl[:, :, 2].mean(0))   # % of task sets unsafe at each tick

    summary = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(out / "e2_summary.csv", index=False)
    for u in utils:
        for sc, text in SCENARIOS.items():
            print(f"\n== U = {u}, scenario {sc}: {text} ==")
            s = summary[(summary.U_per_core == u) & (summary.scenario == sc)]
            print(s.drop(columns=["U_per_core", "scenario"]).round(3).to_string(index=False))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        u = utils[len(utils) // 2]
        show = ["no_throttle", "ff_only", "miss_aimd", "fb_only", "ff_L1"]
        fig, axes = plt.subplots(2, len(SCENARIOS), figsize=(13, 6), sharex=True, sharey="row")
        for k, sc in enumerate(SCENARIOS):
            for pol in show:
                tt, dd, mm, _ = lines[(u, sc, pol)]
                style = {"linestyle": "--"} if pol == "fb_only" else {}
                axes[0, k].plot(tt, mm, label=pol, linewidth=1.6, color=COLORS[pol], **style)
                axes[1, k].plot(tt, dd, label=pol, linewidth=1.6, color=COLORS[pol], **style)
            axes[0, k].set_title(f"{sc}: {SCENARIOS[sc]}", fontsize=10)
            axes[1, k].set_xlabel("time (s)")
            for ax in axes[:, k]:
                ax.grid(alpha=0.3)
        axes[0, 0].set_ylabel("deadline misses per 100 ms\n(mean over task sets)")
        axes[1, 0].set_ylabel("best-effort duty cycle")
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"E2 on the E1 task sets: {m} cores, U_per_core = {u}, feedforward = {pred_col}")
        fig.tight_layout()
        fig.savefig(out / "e2_timeline.png", dpi=150)
        print(f"\nwrote {out / 'e2_timeline.png'}")

        # unsafe ratio over time: share of task sets whose current d the real slowdowns reject
        fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(13, 4), sharey=True)
        for k, sc in enumerate(SCENARIOS):
            for pol in ["static_worst", *show]:
                tt, _, _, uu = lines[(u, sc, pol)]
                style = {"linestyle": "--"} if pol == "fb_only" else {}
                axes[k].plot(tt, uu, label=pol, linewidth=1.6, color=COLORS[pol], **style)
            if sc == "3_load_jump":
                axes[k].axvline(5.0, color="grey", linestyle="--", linewidth=1)
            axes[k].set_title(f"{sc}: {SCENARIOS[sc]}", fontsize=10)
            axes[k].set_xlabel("time (s)")
            axes[k].grid(alpha=0.3)
        axes[0].set_ylabel("task sets running with an unsafe d (%)")
        axes[0].legend(fontsize=8)
        fig.suptitle(f"Unsafe ratio over time: {m} cores, U_per_core = {u}")
        fig.tight_layout()
        fig.savefig(out / "e2_unsafe.png", dpi=150)
        print(f"wrote {out / 'e2_unsafe.png'}")
    except ImportError:
        print("\nmatplotlib not installed: skipped the plot (pip install matplotlib)")
    print(f"wrote {out / 'e2_summary.csv'}")

    if a.sweep:
        print(f"\nsweeping {len(SWEEP_UP) * len(SWEEP_DOWN)} miss-counter settings ...")
        run_sweep(utils, chosen_by_u, s_worst, s_const, a.seed, summary, out)


if __name__ == "__main__":
    main()
