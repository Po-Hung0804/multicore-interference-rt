# Interference-Aware Real-Time Scheduling on Multicore

Keeping real-time tasks on time when other programs compete for the same cache and memory, using measurement, XGBoost, and feedback control.

*CS 424 Real-Time Systems, University of Illinois Urbana-Champaign, Fall 2026*
*Team: Po-Hung Sung (team lead), Asher Wang, TsungYi Wang*

**[Read the full report](docs/REPORT.md)** for the method, all results, limitations, and related work.

## The problem

Cars, robots, and drones run tasks that must finish before a deadline. On a multicore chip, programs on other cores share the cache and memory, so the same task can suddenly run slower and miss its deadline. Ignoring this is unsafe. Always assuming the worst wastes most of the machine.

We predict how much each task slows down, and correct the prediction while the system runs.

## How it works

```mermaid
flowchart LR
    A["Measure<br/>2,560 hardware<br/>configurations"] --> B["Predict<br/>slowdown per task<br/>(XGBoost)"]
    B --> C["Decide<br/>is the task set<br/>schedulable?"]
    C -->|unsure| D["Measure the task<br/>that matters most"]
    D --> C
    C -->|accept| E["Run<br/>throttle background work"]
    E -->|"every job corrects<br/>the estimate"| E
```

## Results

Slowdowns are measured on real hardware; scheduling is simulated.

**1. Before running: 99% correct decisions, up from 92%.** When the model is unsure, we measure the one task that matters most and decide again.

| 2,800 random task sets | Correct | Wrongly accepted (unsafe) | Tasks measured, of 16 |
|---|---|---|---|
| Ignore interference | 75.9% | 24.1% | 0 |
| Prediction only | 92.4% | 3.3% | 0 |
| **Prediction, measuring when unsure** | **99.0%** | **0.4%** | **0.42 on average** |

**2. While running: few deadline misses, with more time for background work.** Every 100 ms, the controller checks how slow each job really ran and adjusts how much background work may run.

| Cores 80% busy with real-time tasks | Deadline misses | Time background work can run |
|---|---|---|
| Prediction only | 1.3% | 91% |
| Counting misses (the simplest controller) | 0.10% | 75% |
| **Our feedback controller** | **0.08%** | **86%** |

![Deadline misses and background time over time, for each controller](data/e2/e2_timeline.png)

**3. When tasks change: about half the misses.** Being extra careful only with tasks we have not measured yet beats being a little careful with all of them, for the same amount of background work.

## Limitations

- Scheduling is simulated, not yet run on a real-time operating system.
- The task sets use 62 measured workloads from one laptop. Resampling them puts the unsafe rate of our method between 0% and 7%, so it is not a safety guarantee.
- Extra measurements are assumed exact. With 3% measurement noise, 97.7% of decisions are correct instead of 99.0%.

The report has the [full list](docs/REPORT.md#limitations-and-future-work).

## Run it

Python 3.10+ with `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `xgboost`, and `joblib`. The model's predictions are included, so no hardware measurement is needed:

```bash
python e1/generate_data.py model/results.csv --cores 4 --sets 200 --out data/e1
python e1/rta_e1.py data/e1/tasksets.csv --out data/e1
python e1/triage_e1.py data/e1/tasksets.csv model/results.csv --out data/e1
python e2/feedback_e1.py data/e1/tasksets.csv --util 0.7,0.8,0.85 --sets 100 --out data/e2 --sweep
python e2/change_task_every_2s.py data/e1/tasksets.csv --util 0.7,0.8,0.85 --runs 100 --out data/e2_churn
```

| Folder | Contents |
|---|---|
| [`L0/`](L0/README.md) | C++ microbenchmark and measurement sweep |
| [`model/`](model) | XGBoost training notebook and its predictions |
| [`e1/`](e1) | Schedulability analysis and the "measure when unsure" method |
| [`e2/`](e2) | Feedback controller and scheduling simulator |
| [`data/`](data) | Figures and generated data |

## Who did what

- **Po-Hung Sung (team lead):** schedulability analysis (with TsungYi Wang), feedback controller and simulator, task-change experiment.
- **Asher Wang:** hardware measurements.
- **TsungYi Wang:** XGBoost model training, schedulability analysis (with Po-Hung Sung).
- **Claude (AI, through Claude Code):** under Po-Hung Sung's direction, audited and fixed the code, added fairer baselines, and proposed and implemented results 1 (measuring when unsure) and 3. [Details](docs/REPORT.md#contributions).

## License

[MIT](LICENSE)
