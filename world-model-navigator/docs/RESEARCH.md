# Model training and experimental results

This document records the existing experiments and their limitations. These numbers are measurements from small local tests, not guarantees for new layouts or hardware.

## Training

The baseline `models/experimental_model.pt` was trained offline on simulator-generated transitions. Its MLP has a 50-value input, two 128-unit SiLU hidden layers, and four position/velocity delta outputs. Seeded trajectories include randomized actions and layouts; collision callbacks identify contact steps, which are oversampled. The recorded run used 1,200 training episodes, 50 epochs, and 120 separately seeded held-out episodes.

The optional collision-focused experiment fine-tunes from that baseline using approaches with varied normal and tangential speeds. Model selection and final tests use separate seeds. The candidate `models/collision_model.pt` is not used by the demo because its general rollout and navigation results were worse. `models/experimental_v1.pt` is an older architecture-incompatible checkpoint retained for historical context.

From the project directory, the following retrains the baseline and **overwrites** `models/experimental_model.pt` and `results/evaluation.json`. Preserve copies first if needed:

```powershell
.\.venv\Scripts\python.exe backend\train.py --episodes 1200 --epochs 50
```

Training uses CUDA if the installed PyTorch build reports it available, otherwise CPU. The recorded build reported `2.15.0+cpu`; the application loads the model on CPU.

## Paired prediction evaluation

| Measurement | Baseline | Collision-focused candidate |
| --- | ---: | ---: |
| Targeted collision-step mean velocity error, 1,323 contact steps | 2.661 units/s | 1.039 units/s |
| General non-collision mean velocity error, 11,747 steps | 0.056 units/s | 0.121 units/s |
| General 30-step mean position error, 163 windows containing a collision | 0.485 units | 0.787 units |

The candidate improved targeted impact cases while degrading general free-motion and longer-rollout performance. See [paired_evaluation.json](../results/paired_evaluation.json) for counts, seeds, percentiles, and impact categories. Angle groups use approximate nearest-face classification.

## Navigation and latency

- **Prepared layouts:** 17/18 successes in one headless baseline run: basic 6/6, turn 5/6, and dynamic 6/6; one turn attempt timed out. The run used the earlier waypoint implementation; current code adds direct line-of-sight guidance for off-grid goals. See [rehearsal_benchmark.json](../results/rehearsal_benchmark.json).
- **Path interruption:** In 6/6 controlled dynamic trials, a barrier was placed on the selected predicted path, the plan changed with matched random samples, and the ball reached the goal. See [dynamic_controlled.json](../results/dynamic_controlled.json).
- **Unseen layouts:** An earlier baseline run succeeded in 11/12 attempts across six generated single-obstacle layouts. See [mpc_unseen_original_results.json](../results/mpc_unseen_original_results.json).
- **CPU microbenchmark:** 100 fixed-state plans after five warmups, one PyTorch thread, 32 candidates and 30 steps: mean 6.94 ms and p95 7.49 ms per plan; mean 32-candidate batch forward time 0.045 ms. System load changes timings. See [latency_measurement.json](../results/latency_measurement.json).

## Reproduce experiments

Run from the project folder:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe backend\collision_experiment.py --episodes 5000 --epochs 35
.\.venv\Scripts\python.exe backend\evaluate_models.py
.\.venv\Scripts\python.exe backend\benchmark_mpc.py --checkpoint models/experimental_model.pt --output results/my_mpc_results.json
.\.venv\Scripts\python.exe backend\benchmark_unseen.py
.\.venv\Scripts\python.exe backend\rehearsal_benchmark.py --dynamic-only --output results/my_dynamic_results.json
.\.venv\Scripts\python.exe backend\measure_latency.py
```

The collision experiment overwrites `models/collision_model.pt` and `results/collision_comparison.json`; evaluation overwrites `results/paired_evaluation.json`; the unseen-layout and latency scripts overwrite their corresponding result files.

## Limitations

Collision prediction remains inaccurate, especially at high impact speeds. Goal settling can time out, and the planner uses programmed geometry. Pymunk uses discrete stepping and high-speed tunnelling has not been ruled out. The model supports up to eight obstacles and has not seen every arrangement. The tests do not replace a visual interactive browser rehearsal. Dependencies are unpinned and should be tested across supported Python versions.
