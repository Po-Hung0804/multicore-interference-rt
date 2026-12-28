"""change_task_every_2s.py -- E2 with task churn: a new task set arrives every SWITCH seconds.

Question: does the prediction help more when the system keeps changing?
    Every SWITCH s the running task set is replaced by a different one (same U).
    ff_L1 / ff_only plan d for the new tasks from the model's predictions;
    fb_only starts the new tasks from s = 1 and has to learn them from jobs again;
    fb_mean / fb_p90 start them from one constant (mean / 90th percentile measured slowdown);
    ff_new is ff_L1 with a safety margin on every estimate: large (NEW) until the task's first
    measurement, small (KNOWN) afterwards. ff_x1.03 ... ff_x1.10 are ff_L1 with one margin for all
    tasks at all times, the simple alternative; fb_p90_new is ff_new without the model;
    miss_aimd does not know about tasks and simply keeps its current d.
    Jobs of the old task set still running at a switch are dropped (not counted).

Usage:
    python e2/change_task_every_2s.py data/e1/tasksets.csv --util 0.7,0.8,0.85 --runs 100 --out data/e2_churn
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from feedback_e1 import (s_eff, plan_d, load_sets, start_estimates, slowdown_constants, USE_L1, TICK, JITTER, HORIZON,
                         AIMD_UP, AIMD_DOWN, COLORS)

SWITCH = 2.0
NEW, KNOWN = 1.20, 1.03          # chosen by hand; KNOWN matches the simulated noise (JITTER = 3%)
MARGINS = {  # policy -> (policy it extends, margin before the first measurement, margin after it)
    "ff_x1.03": ("ff_L1", 1.03, 1.03), "ff_x1.05": ("ff_L1", 1.05, 1.05), "ff_x1.10": ("ff_L1", 1.10, 1.10),
    "ff_new": ("ff_L1", NEW, KNOWN), "fb_p90_new": ("fb_p90", NEW, KNOWN)}
UNIFORM = ["ff_L1", "ff_x1.03", "ff_x1.05", "ff_x1.10"]
POLICIES = ["no_throttle", "static_worst", "ff_only", "miss_aimd", "fb_only", "fb_mean", "fb_p90", "ff_L1", *MARGINS]
SCENARIOS = {"1_accurate": "predictions used as they are",
             "2_underestimate": "predicted interference is 20% too low"}


def simulate_churn(sequence, policy, scenario, s_worst, s_const, rng):
    """sequence: list of task sets (each a list of cores); one per SWITCH-second segment."""
    policy, m_new, m_known = MARGINS.get(policy, (policy, 1.0, 1.0))
    use_l1 = policy in USE_L1
    m = len(sequence[0])
    d = 1.0
    releases = misses = 0
    d_area = 0.0
    timeline = []                    # per tick: (time, d, misses, releases)
    seg_stats = []                   # per segment: misses and releases in its first 0.5 s

    t, next_tick = 0.0, TICK
    for seg, cores in enumerate(sequence):
        t_end = min(HORIZON, (seg + 1) * SWITCH)
        s_true = [[x["s_true"] for x in ts] for ts in cores]
        s_pred = start_estimates(cores, policy, scenario, s_const)
        alpha = [[1.0] * len(ts) for ts in cores]
        margin = [[m_new] * len(ts) for ts in cores]          # drops to m_known at the first measurement

        # what each policy does when the new task set arrives
        if policy == "no_throttle":
            d = 1.0
        elif policy == "static_worst":
            d = plan_d(cores, [[s_worst] * len(ts) for ts in cores])
        elif policy == "ff_only" or use_l1:
            d = plan_d(cores, [[g * s for g, s in zip(gg, ss)] for gg, ss in zip(margin, s_pred)])
        # miss_aimd: keeps its current d

        next_rel = [[t] * len(ts) for ts in cores]
        job = [[None] * len(ts) for ts in cores]
        win_miss = win_rel = 0
        seg_start, start_miss, start_rel = t, 0, 0

        while t < t_end - 1e-12:
            run, speed = [None] * m, [None] * m
            t_next = min(next_tick, t_end, min(min(r) for r in next_rel))
            for k in range(m):
                i = next((i for i, j in enumerate(job[k]) if j is not None), None)
                if i is not None:
                    j = job[k][i]
                    se = s_eff(s_true[k][i] * j["jit"], d)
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
            early = t - seg_start <= 0.5 + 1e-9

            for k in range(m):
                i = run[k]
                if i is None or job[k][i]["rem"] > 1e-12:
                    continue
                j, task = job[k][i], cores[k][i]
                rd = (t - j["rel"]) / task["D"]
                if rd > 1.0 + 1e-9:
                    misses += 1
                    win_miss += 1
                    start_miss += early
                if use_l1 and j["exec"] > 0:
                    d_avg = j["dsum"] / j["exec"]
                    inv = task["C"] / j["exec"] - (1.0 - d_avg)
                    a = alpha[k][i]
                    if d_avg >= 0.2 and inv > 1e-6:
                        ratio = (d_avg / inv) / s_pred[k][i]
                        a = ratio if ratio > a else 0.9 * a + 0.1 * ratio
                        margin[k][i] = m_known
                    elif rd > 1.0 + 1e-9:
                        a *= 1.1
                    alpha[k][i] = min(max(a, 0.5), 10.0)
                job[k][i] = None

            for k in range(m):
                for i, task in enumerate(cores[k]):
                    if next_rel[k][i] <= t + 1e-12 and next_rel[k][i] < t_end - 1e-12:
                        releases += 1
                        win_rel += 1
                        start_rel += early
                        if job[k][i] is not None:
                            misses += 1
                            win_miss += 1
                            start_miss += early
                            if use_l1:
                                alpha[k][i] = min(alpha[k][i] * 1.1, 10.0)
                        else:
                            job[k][i] = {"rem": task["C"], "rel": next_rel[k][i], "exec": 0.0, "dsum": 0.0,
                                         "jit": float(np.exp(rng.normal(0.0, JITTER)))}
                        next_rel[k][i] += task["P"]

            if next_tick <= t + 1e-12:
                timeline.append((round(t, 3), d, win_miss, win_rel))
                if use_l1:
                    d = plan_d(cores, [[g * a * s for g, a, s in zip(gg, aa, ss)]
                                       for gg, aa, ss in zip(margin, alpha, s_pred)])
                elif policy == "miss_aimd":
                    d = d * AIMD_DOWN if win_miss else min(1.0, d + AIMD_UP)
                win_miss = win_rel = 0
                next_tick += TICK
        seg_stats.append((start_miss, start_rel))

    return {"miss_ratio": misses / max(releases, 1), "mean_d": d_area / HORIZON,
            "start_miss_ratio": sum(s[0] for s in seg_stats) / max(1, sum(s[1] for s in seg_stats)),
            "timeline": timeline}


def ci(x):
    return f"{x.mean():+.3f} +- {1.96 * x.std(ddof=1) / len(x) ** 0.5:.3f}"


def against_uniform(miss, duty, u, sc, policy):
    """policy minus a uniform margin that reaches the same mean d (interpolated), run by run."""
    d = duty[(u, sc, policy)].mean()
    for a, b in zip(UNIFORM, UNIFORM[1:]):
        da, db = duty[(u, sc, a)].mean(), duty[(u, sc, b)].mean()
        if db <= d <= da and da > db:
            w = (da - d) / (da - db)
            return miss[(u, sc, policy)] - ((1 - w) * miss[(u, sc, a)] + w * miss[(u, sc, b)])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tasksets", nargs="?", default="data/e1/tasksets.csv")
    ap.add_argument("--out", default="data/e2_churn")
    ap.add_argument("--util", default="0.8")
    ap.add_argument("--runs", type=int, default=100, help="runs per U, each with HORIZON/SWITCH task sets")
    ap.add_argument("--pred", default="predicted_slowdown")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    df = pd.read_csv(a.tasksets)
    s_worst = float(df["s_true"].max())
    s_const = slowdown_constants(df)
    utils = [round(float(u), 2) for u in a.util.split(",")]
    n_seg = int(round(HORIZON / SWITCH))
    rows, lines, miss, duty = [], {}, {}, {}
    for u in utils:
        pool = [c for (uu, c) in load_sets(df[df["U_per_core"].round(2) == u], a.pred).values()]
        pick = np.random.default_rng(a.seed)
        seqs = [[pool[i] for i in pick.choice(len(pool), n_seg, replace=False)] for _ in range(a.runs)]
        print(f"U = {u}: {a.runs} runs x {n_seg} task sets each (new set every {SWITCH} s)")
        for sc in SCENARIOS:
            for pol in POLICIES:
                res = [simulate_churn(s, pol, sc, s_worst, s_const, np.random.default_rng(a.seed + k))
                       for k, s in enumerate(seqs)]
                miss[(u, sc, pol)] = np.array([100 * r["miss_ratio"] for r in res])
                duty[(u, sc, pol)] = np.array([r["mean_d"] for r in res])
                rows.append({"U_per_core": u, "scenario": sc, "policy": pol,
                             "miss_ratio_%": 100 * np.mean([r["miss_ratio"] for r in res]),
                             "miss_after_switch_%": 100 * np.mean([r["start_miss_ratio"] for r in res]),
                             "runs_with_miss_%": 100 * np.mean([r["miss_ratio"] > 0 for r in res]),
                             "mean_duty_cycle": np.mean([r["mean_d"] for r in res])})
                tl = np.array([[(x[1], x[2]) for x in r["timeline"]] for r in res])
                lines[(u, sc, pol)] = (np.array([x[0] for x in res[0]["timeline"]]), tl[:, :, 0].mean(0),
                                       tl[:, :, 1].mean(0))
    summary = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(out / "churn_summary.csv", index=False)
    for u in utils:
        for sc in SCENARIOS:
            print(f"\n== U = {u}, {sc}, new task set every {SWITCH} s ==")
            print(summary[(summary.U_per_core == u) & (summary.scenario == sc)]
                  .drop(columns=["U_per_core", "scenario"]).round(3).to_string(index=False))
            for pol in ["fb_only", "fb_mean", "fb_p90"]:       # same runs, so compare them pairwise
                print(f"  {pol} - ff_L1: {ci(miss[(u, sc, pol)] - miss[(u, sc, 'ff_L1')])} points of miss ratio (95% CI)")
            gap = against_uniform(miss, duty, u, sc, "ff_new")
            if gap is not None:
                print(f"  ff_new - uniform margin at the same d: {ci(gap)} points of miss ratio (95% CI)")
            print(f"  ff_new - fb_p90_new: miss {ci(miss[(u, sc, 'ff_new')] - miss[(u, sc, 'fb_p90_new')])} points, "
                  f"d {ci(duty[(u, sc, 'ff_new')] - duty[(u, sc, 'fb_p90_new')])}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        u = utils[len(utils) // 2]
        fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
        for pol in ["ff_only", "miss_aimd", "fb_only", "fb_mean", "fb_p90", "ff_L1"]:
            tt, dd, mm = lines[(u, "1_accurate", pol)]
            style = {"linestyle": "--"} if pol == "fb_only" else {}
            axes[0].plot(tt, mm, color=COLORS[pol], label=pol, linewidth=1.6, **style)
            axes[1].plot(tt, dd, color=COLORS[pol], label=pol, linewidth=1.6, **style)
        for ax in axes:
            for s in np.arange(SWITCH, HORIZON, SWITCH):
                ax.axvline(s, color="grey", linestyle=":", linewidth=1)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("deadline misses per 100 ms")
        axes[1].set_ylabel("best-effort duty cycle d")
        axes[1].set_xlabel("time (s); dotted lines = a new task set arrives")
        axes[0].legend(fontsize=9, ncol=3)
        fig.suptitle(f"Task churn: new task set every {SWITCH:g} s, U_per_core = {u}, accurate predictions")
        fig.tight_layout()
        fig.savefig(out / "churn_timeline.png", dpi=150)
        print(f"\nwrote {out / 'churn_timeline.png'}")

        # margin only for new tasks vs one margin for all: misses against best-effort time
        fig, axes = plt.subplots(1, len(utils), figsize=(4.4 * len(utils), 4), squeeze=False)
        for ax, u in zip(axes[0], utils):
            s = summary[(summary.U_per_core == u) & (summary.scenario == "1_accurate")].set_index("policy")
            x, y = s["mean_duty_cycle"], s["miss_ratio_%"]
            ax.plot(x[UNIFORM], y[UNIFORM], color="#666666", marker="o", markersize=6, linewidth=2,
                    label="one margin for all tasks")
            for pol, text in zip(UNIFORM, ["none", "3%", "5%", "10%"]):
                ax.annotate(text, (x[pol], y[pol]), xytext=(7, -11), textcoords="offset points", ha="left",
                            fontsize=9, color="#666666")
            ax.scatter(x["fb_p90_new"], y["fb_p90_new"], s=70, facecolors="none", edgecolors="#f47230", linewidths=2,
                       zorder=5, label="margin for new tasks, no model (90th percentile)")
            ax.scatter(x["ff_new"], y["ff_new"], s=170, marker="*", color="#257de0", zorder=6,
                       label="margin for new tasks, with the model")
            ax.set_title(f"U = {u}")
            ax.set_xlabel("best-effort duty cycle d (higher = better)")
            ax.set_ylim(0, 1.1 * y[UNIFORM].max())
            ax.margins(x=0.15)
            ax.grid(color="#e7e7e7")
            ax.set_axisbelow(True)
        axes[0, 0].set_ylabel("deadline misses (%, lower = better)")
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=3, fontsize=9, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(out / "churn_margin.png", dpi=150)
        print(f"wrote {out / 'churn_margin.png'}")
    except ImportError:
        pass
    print(f"wrote {out / 'churn_summary.csv'}")


if __name__ == "__main__":
    main()