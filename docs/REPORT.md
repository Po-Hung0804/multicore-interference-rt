# Interference-Aware Real-Time Scheduling on Multicore with XGBoost and Feedback

*CS 424 Real-Time Systems, University of Illinois Urbana-Champaign, Fall 2026*
*Team: Po-Hung Sung (team lead), Asher Wang, TsungYi Wang*

*This is the full report. For a short overview, see the [README](../README.md).*

## The problem

A real-time system has to prove, before it runs, that every task finishes before its deadline. The standard tool is **response-time analysis (RTA)**: given each task's execution time C and period P, it computes the worst-case response time R and checks R ≤ D.

On a multicore processor, that execution time is not fixed. Tasks on different cores share the **L3 cache** and **DRAM bandwidth**. When a neighbor floods the cache, your task's data gets evicted and its memory requests wait in line, so the same task runs slower.

We measure this as the **slowdown**, `s = t_multi / t_solo`: the task's time with busy neighbors divided by its time alone. A slowdown of 1.3 means the task takes 30% longer than it does alone.

The two simplest ways to handle this are:

- **Ignore it** (s = 1). Simple, but the analysis can say a task set is safe when it isn't.
- **Assume the worst case** for every task. Safe, but most tasks are nowhere near the worst case, so the system rejects task sets it could have run.

Research systems do better by predicting interference or by regulating it at run time; see [Related work](#related-work).

Our question: **can we predict each task's own slowdown, and what should the system do when that prediction turns out to be wrong?**

## Our approach

The project has two parts.

**Offline**, once per platform, we measure how real workloads slow down under interference, train an XGBoost model to predict a per-task slowdown, and plug the predictions into RTA to decide whether a task set can be admitted (experiment **E1**).

**At run time**, a feedback cycle measures every finished job, corrects the slowdown estimates, and throttles background work just enough to keep every deadline (experiment **E2**).

![Architecture: XGBoost predicts a slowdown per task, RTA turns it into a duty cycle d, the scheduler runs the tasks, and measured execution times correct the slowdown estimate](architecture.svg)

*Blue boxes are steps, white boxes are data. The slowdown ratio is computed after removing the effect of d on the execution time. The figure shows the basic feedback controller; two additions are described later: [measuring a task first](#a-third-answer-measure-this-task-first) when the prediction is too uncertain to decide, and [a margin for new tasks](#extra-care-only-for-new-tasks).*

## Step 1 (L0): Measuring interference

We wrote a microbenchmark (the *victim*) and timed it alone and with *co-runners* on the other cores. The platform is an Intel laptop with 6 P-cores and 4 E-cores sharing a 20 MB L3 cache, plugged in and in best-performance mode so the CPU frequency stays stable.

There are two kinds of co-runners:

- **Heavy:** random reads over 128 MB. This floods the shared L3 and DRAM.
- **Light:** works inside 256 KB, so it stays in its own private L2. This is the control.

Solo and co-run measurements are interleaved and we take the median, so frequency drift affects both sides equally. We swept **2,560 configurations**: 8 working-set sizes, 10 access patterns, 4 compute levels, 1 to 9 co-runners, light or heavy. The full sweep takes about 4 hours. The microbenchmark and the sweep script are in [`L0/`](../L0/README.md).

## Step 2: Predicting the slowdown

Each measurement becomes one training row. The model sees ten inputs: seven describe the task's own memory behavior, and three describe the interference.

| Input | What it captures |
|---|---|
| Working set size | Whether data lives in L2, L3 or DRAM |
| Access pattern (sequential, strided, gather, pointer chase) | Whether the prefetcher can hide memory latency |
| Stride | Cache-line and page effects |
| Memory-level parallelism, number of pointer-chase chains | How many memory requests overlap |
| Compute iterations, compute ratio | How much computation dilutes memory stalls |
| Co-runner type (light or heavy) | Whether the co-runners reach the shared L3 and DRAM at all |
| Number of co-runners | How many cores compete |
| Co-runner intensity (GB/s) | How hard they press on L3 and DRAM |

The two categorical inputs are one-hot encoded. The data is split 80/20 into 2,048 training rows and 512 test rows, grouped by configuration so the same configuration never appears on both sides. Hyperparameters were chosen by sweeping each one: 450 trees, maximum depth 9, learning rate 0.02.

| Model | MAE | RMSE |
|---|---|---|
| **XGBoost** | **0.0816** | **0.3666** |
| Linear regression | 0.1491 | 0.4668 |

The XGBoost row is computed from the predictions in `model/results.csv`; the linear regression row is from an earlier notebook run and could not be recomputed, because its predictions were not saved. Two test rows with a measured slowdown above 7, both predicted at about 2, dominate the XGBoost RMSE: without them the MAE is 0.0608 and the RMSE is 0.1455. Neither row is used in E1 or E2.

E1 and E2 draw only from these 512 test-set predictions (the 62 with 3 heavy co-runners), so every predicted slowdown in the experiments below comes from data the model never trained on.

## Step 3 (E1): Is the task set schedulable?

We generated **2,800 random task sets** for a 4-core system, the standard way in real-time research:

- Utilization is split among 3–5 tasks per core on average with **UUniFast**, which gives an unbiased random split.
- Periods are 10–200 ms, deadlines equal periods, and tasks run under partitioned Rate Monotonic.
- Each task is matched to one test-set workload measured with 3 heavy co-runners, which gives it a true slowdown and a predicted one.
- We keep only task sets that are schedulable when running alone, so any later deadline miss comes from interference.

E1 therefore asks what happens when three heavy best-effort co-runners are always on. E2 then throttles them.

RTA then uses `C_i × s_i` as each task's execution time. We compare its verdict with the truth, which is RTA with the measured slowdown.

![E1 schedulability](../data/e1/e1_schedulability.png)

| Slowdown used in RTA | Correct | Unsafe | Pessimistic |
|---|---|---|---|
| None (s = 1) | 75.9% | 24.1% | 0.0% |
| Worst case for every task (2.19) | 45.9% | 0.0% | 54.1% |
| Mean for every task (1.12) | 87.6% | 9.1% | 3.2% |
| 90th percentile for every task (1.19) | 86.2% | 6.0% | 7.8% |
| **Predicted per task** | **92.4%** | **3.3%** | **4.3%** |

*Unsafe*: the analysis accepts a task set that misses deadlines. *Pessimistic*: it rejects one that is fine. The mean and the 90th percentile are computed from the evaluated tasks themselves, which favours those two baselines.

Predicting each task's own slowdown is more accurate than any single constant (the best possible one reaches 87.8%), but **3.3% are still unsafe**. Two things to keep in mind about that number:

- **It is an average over all utilizations**, and light or overloaded task sets are easy to judge. At 80% utilization per core the verdict is right for 79.5% of task sets, and 24 of the 123 accepted sets are unsafe. At 85% it is right for 75.5%, mostly because it rejects sets that are fine.
- **It rests on few workloads.** The test set has 62 workloads with 3 heavy co-runners, and all 2,800 task sets draw from them. Two of the 62, whose slowdown of about 2 is badly underestimated, cause 87 of the 93 unsafe verdicts. Resampling the 62 workloads (95% bootstrap range) moves the unsafe rate between roughly 0% and 8%, and the correct rate between 90% and 96%.

### A third answer: measure this task first

A single predicted number hides how sure the model is. So we turn each prediction into an **interval** and run RTA on both ends:

1. Schedulable even with every upper bound: **accept**.
2. Not schedulable even with every lower bound: **reject**.
3. Otherwise the uncertainty decides the verdict: **measure one task**, replace its interval with the result, and try again. We pick the task whose uncertainty adds the most demand where the set is closest to missing a deadline.

The interval comes from how far off the model was on *other* test rows: the 134 heavy rows with 1 or 5 co-runners, which no task set uses. Workloads that fit in the shared L3 but not in a private L2 get their own, wider interval, because co-runners can evict their data and the model is worst there.

![Accept, reject or measure](../data/e1/e1_triage.png)

| Method | Correct | Unsafe | Pessimistic | Tasks measured per set (of 16) |
|---|---|---|---|---|
| Prediction only | 92.4% | 3.3% | 4.3% | 0 |
| **Accept / reject / measure** | **99.0%** | **0.4%** | **0.6%** | **0.42** |
| Same number of measurements, no intervals | 97.0% | 1.8% | 1.2% | 0.42 |
| ... measuring the largest prediction first | 99.2% | 0.3% | 0.5% | 1.24 |
| ... measuring a random task | 98.9% | 0.5% | 0.6% | 2.03 |
| ... without the model (measured quantiles only) | 99.4% | 0.6% | 0.0% | 1.43 |
| ... with a plain ±10% interval | 98.0% | 1.8% | 0.2% | 0.56 |
| ... with one interval for all workloads | 96.4% | 3.4% | 0.2% | 0.23 |

- **Part of the gain is simply measuring.** Spending the same measurements on the sets closest to the limit, without intervals, already gives 97.0%. The intervals add the rest and cut the unsafe verdicts from 1.8% to 0.4%.
- **Most sets need no measurement.** 76% are decided right away. The hard ones, at 80–90% utilization, need 1 to 1.5 measurements on average.
- **Choosing the right task matters.** Picking by influence needs about a third of the measurements of picking the largest prediction.
- **The model saves measurements, not accuracy.** Without it the verdicts are about as good, but cost 3.4× more measurements.

What this does not show:

- **It is not a guarantee.** The calibration rows have other co-runner counts, and the bounds hold per task, not per task set. Resampling the workloads gives 93–100% correct and 0–7% unsafe (95% bootstrap range); the gain over prediction only is 2 to 10 points.
- **It does not extrapolate.** For 9 co-runners, calibrated on 3 and 5, 11% of the sets are still unsafe. Calibrate on co-runner counts on both sides of the one you run with.
- **It depends on how wide the intervals are.** Our 90% bounds give 0.4% unsafe; 80% bounds give 3.1%, and 95% bounds 0.1% with 0.62 measurements per set.
- **Measuring is idealised.** It returns the same slowdown that defines the truth. With 3% measurement noise the verdict is right for 97.7% and unsafe for 0.9%.
- **The saving is per new task set.** The same 62 workloads repeat across our task sets, so a system that remembers its measurements would end up measuring almost all of them.
- **We chose the two workload groups after seeing where the predictions failed.** The rule has a hardware reason, and the calibration rows show the same pattern, but it needs a test on fresh data.

## Step 4 (E2): What if we miss a deadline anyway?

Prediction alone leaves two problems. The model has errors, and it is trained offline, so it cannot see changes at run time, such as a car that starts uploading its driving logs halfway through a trip.

### One knob: the duty cycle d

Besides the real-time tasks, the system runs **best-effort work**: background jobs with no deadline, like logging or uploads. That work is what causes the interference. We control it with a single knob, the **duty cycle d**, the share of time best-effort work is allowed to run (d = 1 is always on, d = 0 is paused).

The goal is the **largest d that keeps all four cores schedulable**: a larger d gives background work more time, a smaller d gives real-time tasks less interference.

### The feedback cycle

Every 100 ms the controller:

1. **Plans:** runs RTA with the current slowdown estimates and picks the largest safe d.
2. **Throttles:** lets best-effort work run only that share of the time.
3. **Measures:** reads every finished job's execution time and works out how slow that task really ran.
4. **Corrects:** updates a per-task correction factor α. If the task ran slower than predicted, α jumps up at once, because underestimating causes misses. If it ran faster, α comes down slowly, because overestimating only wastes some background time.

The model's prediction is only the starting point. Feedback takes it from there.

**Optional margin in the Plan step.** The slowdown that RTA uses for each task is

> α × predicted slowdown × margin

The basic controller uses no margin (1.00), and so do the main results below. The [task-change experiment](#extra-care-only-for-new-tasks) also tests a version with a margin of 1.20 until a task's first usable measurement, and 1.03 after it. Only the Plan step changes: throttling, measuring and correcting stay the same. A larger margin means fewer misses but a lower d, and we found little or no gain when the task set stays the same.

The evaluation is a **measurement-driven simulation**: the slowdowns come from our hardware measurements, and the scheduling runs in a simulator we wrote, so we can test many task sets under controlled scenarios.

### Three controllers, each adding one thing

To see what each part contributes, we compare:

- **Counting misses:** no model, no estimation. Cut d in half after a deadline miss, and raise it slowly otherwise. This is the same idea as TCP congestion control, and it is the simplest controller that could work.
- **Feedback without the model:** measures every job, but starts every task at slowdown 1.
- **Ours:** the same feedback, starting from the model's prediction.

We also show two reference points: prediction only (d set once, never changed) and no throttling at all.

### Results

![Feedback over time](../data/e2/e2_timeline.png)

Each column is a scenario: accurate predictions, predicted interference (s − 1) 20% too low, and the background load jumping 1.5× at 5 seconds. The top row is deadline misses, the bottom row is d.

- **Prediction only** (red) keeps d fixed, so the misses never stop.
- **Counting misses** (orange) does stop the misses, but it has to miss first to find the limit, so it pushes d down to about 75%.
- **Both feedback versions** (blue) reach almost zero misses within half a second and keep d at about 86%. When the load jumps at 5 seconds, they lower d on their own.

At 80% utilization per core:

| Controller | Deadline misses | Best-effort time |
|---|---|---|
| Prediction only | 1.3% | 91% |
| Counting misses | 0.10% | 75% |
| Feedback without the model | 0.11% | 86% |
| **Ours** | **0.08%** | **86%** |

![Unsafe ratio over time](../data/e2/e2_unsafe.png)

The same runs, seen another way: the share of task sets whose current d is actually unsafe. With prediction only, a quarter to almost half of the task sets stay unsafe for the whole run. With feedback, unsafe states almost disappear within half a second.

### Why not just count misses?

Counting misses is attractive because it needs no model at all. To give it a fair chance, we swept 15 settings: cutting d by ×0.5, ×0.8 or ×0.9, and raising it by 0.005 to 0.1 every 100 ms.

![Counting misses vs. feedback, all settings](../data/e2/e2_pareto.png)

Each panel is one utilization level and one scenario. Further right means more time for best-effort work; lower means fewer misses. So **the bottom right is best**. Each orange point is one setting of the miss counter; the blue star is ours, and the hollow circle is feedback without the model.

Each orange line is a trade-off: tune it to miss less, and you give up best-effort time. **No setting beats ours on both axes in any of the nine panels.** At 80% utilization per core and the same d, counting misses has 2.3× to 3.6× more misses, depending on the scenario. At 70% utilization the gap is small. A cautious miss counter can also miss less than ours, but only by giving up best-effort time: at 70% utilization the default setting misses 0.012% against our 0.028%, with d at 92% instead of 96%.

The reason is the signal. A deadline miss only says *yes* or *no*, and it is rare, so the controller has to cross the limit to find it. Measuring every job tells us how close we are to the limit **without crossing it**.

### What does the model add?

In the experiments above, feedback without the model ends up in the same place as ours, because the task set never changes and feedback learns it within half a second. But in a real system, tasks come and go: an app starts, the system switches modes.

So we ran a second experiment where a **new task set arrives every 2 seconds**.

![Task churn](../data/e2_churn/churn_timeline.png)

- **Without the model** (light blue, dashed), the controller knows nothing about each new task set, resets d to 1, and misses heavily until it relearns. Look at the spikes after each change.
- **With the model** (dark blue), each new task set starts near the right d, so the spikes are much smaller.
- **A constant instead of the model** (green, purple) starts every new task at the mean or the 90th percentile of all measured slowdowns. This is the fairest comparison without a model, since it already knows how much interference is typical.
- **Counting misses** (orange) can't tell task sets apart either. After every change it misses, cuts d, and climbs back slowly, so d slides down to about 50%.

Deadline misses over the whole run, with d in brackets:

| Every new task starts at | U = 80%, accurate | U = 85%, accurate | U = 80%, 20% too low | U = 85%, 20% too low |
|---|---|---|---|---|
| s = 1 | 0.250% (0.827) | 0.281% (0.745) | same | same |
| Mean slowdown | 0.214% (0.821) | 0.230% (0.732) | same | same |
| 90th percentile | 0.187% (0.811) | 0.148% (0.705) | same | same |
| **Model's prediction (ours)** | **0.170% (0.816)** | **0.138% (0.719)** | 0.203% (0.820) | 0.189% (0.727) |

- **Against starting from nothing**, the model cuts misses by about a third at 80% utilization per core and by half at 85%. It still helps when the predicted interference is 20% too low.
- **Against the mean slowdown**, the cut is about 20% and 40%. When the predictions are 20% too low, the difference at 80% is within the noise of this run.
- **Against the 90th percentile**, the misses are not clearly different in this run (95% confidence intervals include zero), and the model keeps slightly more best-effort time. When the predictions are 20% too low, the 90th percentile misses less, at a lower d.

So a typical value (the mean) gives a bit less than half of the model's head start over s = 1. A cautious one (the 90th percentile) gives most of it, at a slightly lower d.

### Extra care only for new tasks

The weak moment is right after a change, before a new task has been measured. So we add a **safety margin that depends on what we know**: 20% on top of the estimate until a task's first measurement, then 3%, which matches the run-to-run noise we simulate. We picked both numbers by hand, on the same 62 workloads; the other settings we tried gave similar gains.

The simple alternative is one margin for every task, all the time. Any margin lowers misses by lowering d, so the fair question is who misses less *at the same d*.

![Margin for new tasks](../data/e2_churn/churn_margin.png)

The grey line is one margin for all tasks (none, 3%, 5%, 10%). Our star is below it in every panel.

| Deadline misses (d) | U = 70% | U = 80% | U = 85% |
|---|---|---|---|
| No margin | 0.052% (0.933) | 0.170% (0.816) | 0.138% (0.719) |
| 5% for all tasks | 0.017% (0.916) | 0.048% (0.764) | 0.035% (0.612) |
| **20% for new tasks, then 3%** | **0.010% (0.916)** | **0.026% (0.770)** | **0.012% (0.637)** |
| The same, without the model (90th percentile) | 0.020% (0.912) | 0.044% (0.755) | 0.030% (0.610) |

- **Compared with one margin for all tasks at the same d**, misses fall by about half. At 85% the cut is three quarters in this run, but about half on other task sets we drew (code not included here). With predictions 20% too low the gain is larger.
- **The model now clearly helps.** With this margin, starting from its predictions gives both fewer misses and a higher d than starting from the 90th percentile, at every utilization and in both scenarios of this run. On other task sets at 85%, only the higher d was clear.
- **It is not free.** Compared with no margin, d drops by 0.02 to 0.08.
- **It only helps when tasks change.** When the task set stays the same, tasks are new only once, and we found little or no gain there or when the load jumps (code not included here). A real system would also have to measure its own noise to choose the 3%.

## Takeaways

- **Per-task prediction** makes the admission decision more accurate than ignoring interference (92% vs 76% correct), assuming the worst case (46%), or using one average slowdown (88%), before anything runs.
- **Measuring the few tasks that decide the verdict** raises correct verdicts from 92% to 99%, at 0.42 of 16 tasks per new task set.
- **Feedback** is what brings deadline misses close to zero at run time, including when the environment changes.
- **Measuring every job** beats counting misses: at high load, about the same miss rate with much more time left for background work.
- **The model** gives feedback a head start, which matters most when tasks keep changing. A cautious constant gets close to it, unless new tasks also get a safety margin: then the model does better.
- **Being careful only with what has not been measured yet** beats being a little careful with everything, when combined with the model's predictions: about half the misses for the same background time when tasks change.

## Related work

Each building block here has a precedent. What we add is the combination, and measurements of what it buys.

- **Predicting interference.** [Forecast-Based Interference](https://doi.org/10.1145/3139258.3139275) (Griffin et al., RTNS 2017) learns an interference multiplier per task from observable factors, and names schedulability analysis as a use for it. We measure how often such prediction errors turn into wrong RTA verdicts.
- **Interference inside the analysis.** [Davis, Griffin and Bate](https://doi.org/10.1007/s11241-022-09377-8) (Real-Time Systems, 2022) build the stress and sensitivity of tasks into multicore schedulability analysis. Our slowdowns are measured medians, not bounds.
- **Throttling best-effort work at run time.** [Aghilinasab et al.](https://par.nsf.gov/servlets/purl/10267567) (EMSOFT 2020) recompute the largest best-effort memory budget that keeps a GPU kernel on time. [Bubble-Flux](https://www.jasonmars.org/wp-content/uploads/2020/05/2508148.2485974.pdf) (Yang et al., ISCA 2013) pauses batch jobs for part of the time in datacentres and corrects predictions online. We plan the duty cycle with RTA over whole task sets.
- **Why miss counting is a weak signal.** [Lu et al.](https://www.cis.upenn.edu/~lee/04cis700/papers/LSTS02.pdf) (Real-Time Systems, 2002) showed that the miss ratio saturates at zero below the limit, so it cannot tell a controller how much room is left.
- **Prediction with uncertainty.** [Huang et al.](https://arxiv.org/abs/2503.06428) (MLSys 2025) put conformal bounds on run times under interference, and [MPORA](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ECRTS.2026.17) (ECRTS 2026) uses conformal prediction to allocate cache and bandwidth to real-time tasks. We use intervals to decide *which task to measure* before admission. We did not find this in earlier work, but our search was not exhaustive.

## Limitations and future work

- **Simulation.** Slowdowns are measured on hardware, but scheduling is simulated. The next step is a real-time kernel with a bandwidth regulator such as MemGuard or Intel RDT.
- **Duty-cycle model.** We model throttling as a time-weighted average of interfered and solo speed. It ignores cache warm-up after background work pauses.
- **Where interference comes from.** We assume it comes only from best-effort work, and that it stops when that work is paused. Interference between the real-time tasks themselves, and cache reloads after preemption, are not modelled.
- **Known execution times.** The controller knows each task's solo time exactly and every job runs for exactly that long. With real variation, a short job would look like a low slowdown.
- **No safety margin in E1 and the main E2 runs.** The measured slowdown is a median, not a worst case, so "unsafe" in E1 means unsafe at the median slowdown. The simulator adds 3% random jitter per job while RTA assumes none. This jitter causes most of the misses that remain after start-up. A margin on s removes many of them at the cost of a lower d.
- **Very low d.** Below d = 0.2 the controller can raise its estimates after a miss but no longer lowers them, because interference is too weak to measure. A task set whose slowdown is overestimated can stay throttled more than it needs.
- **Faster reaction.** We also tried pausing background work only when a job is about to run out of time. It looks strong in simulation, but it did worse than our controller once 10% of the interference lingered after a pause (code not included here). That has to be measured on hardware first.
- **Synthetic timing.** Only the slowdown ratio is measured; execution times and periods are generated, as is standard for task set generation.
- **Energy.** All measurements ran plugged in at maximum performance. Power limits lower the CPU frequency and could change the interference.
- **Model selection.** Hyperparameters were picked on the same 20% split used for testing, so the reported error is slightly optimistic; a separate validation split would fix this.
- **Known workloads.** No configuration is in both training and test data, but each test workload also appears in the training data with other co-runners. The reported error is for a known task under new interference, not for a task the model has never seen.
- **One platform.** The model has to be retrained for each chip.

## Running the code

Run these from the repository root.

```bash
# Model: train XGBoost on measurements.csv; writes model/results.csv (test-set predictions)
#        and slowdown_model.joblib. Run the notebook model/training.ipynb.
#        measurements.csv is not in the repository; L0/run_grid.py writes it to L0/data/l0/,
#        copy it to model/ first.

# E1: generate task sets and check schedulability
python e1/generate_data.py model/results.csv --cores 4 --sets 200 --out data/e1
python e1/rta_e1.py data/e1/tasksets.csv --out data/e1

# E1: accept, reject, or measure one more task
python e1/triage_e1.py data/e1/tasksets.csv model/results.csv --out data/e1

# E2: feedback cycle, all controllers, plus the miss-counter sweep
python e2/feedback_e1.py data/e1/tasksets.csv --util 0.7,0.8,0.85 --sets 100 --out data/e2 --sweep

# E2: task churn
python e2/change_task_every_2s.py data/e1/tasksets.csv --util 0.7,0.8,0.85 --runs 100 --out data/e2_churn
```

Requirements: Python 3.10+, `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `xgboost`, `joblib`; a C++17 compiler for the microbenchmark (see `L0/README.md`).

## Contributions

The team built the original project, up to commit `1494a3d`:

- **Po-Hung Sung (team lead):** the RTA experiment (E1, with TsungYi Wang), the feedback controller and its simulator (E2), the task-change experiment, and the first version of this report (then the README).
- **Asher Wang:** the hardware measurements (L0).
- **TsungYi Wang:** training the XGBoost model, and the RTA experiment (E1, with Po-Hung Sung).

Po-Hung Sung also directed the later work with Claude: asked for the audit and the search for new ideas, chose which changes to make and which to leave out, and decided what to merge.

**Claude (Anthropic's AI model, used through Claude Code)** did the following under that direction, from commit `6c4cb51` on:

- **Audit and fixes:** checked the code and reran E1 and E2, fixed the "predictions 20% too low" scenario and several smaller bugs, and recomputed the model error from `model/results.csv`.
- **Fairer baselines:** added the constant-slowdown baselines (mean and 90th percentile).
- **Two new methods:** proposed, implemented and tested [measuring the deciding task first](#a-third-answer-measure-this-task-first) and [the extra margin for new tasks](#extra-care-only-for-new-tasks).
- **Writing:** the text and figures for these changes, and the related work search.

The reviews of these changes were also done by Claude agents, not by independent people. Claude took no hardware measurements: all of its results come from the team's data and simulator. Commits with Claude's work carry a `Co-Authored-By: Claude` line.

## License

This project is released under the [MIT License](../LICENSE).
