# World Model Navigator

A local university research prototype for exploring **world models and model-predictive control in agentic AI**, developed for a HAW Hamburg presentation. A neural network learns approximate 2D ball dynamics from simulated experience. A planner uses that network to imagine action sequences, selects one, executes a short action in the real simulator, and replans from the next observation.

The browser shows the ball, goal, editable barriers, imagined trajectories, the observed trail, and measured one-step prediction error. The app runs locally after installation without an external AI service. It is an educational prototype, not a Dreamer implementation or a claim of general physical understanding.

> **Presentation status:** Physics, model, planner, and API tests pass. Browser interaction and a complete live rehearsal were not verified during development because the browser automation host was unavailable. Rehearse on the presentation computer before relying on it live.

## World models and architecture

A world model approximates how an environment changes when an agent acts. Here a small PyTorch network trained offline on Pymunk transitions receives the ball state, an acceleration command, and collision geometry; it predicts changes in position and velocity. The simulator generates experience, executes real actions, and evaluates predictions. It is not used to calculate the network's imagined next states.

```mermaid
flowchart LR
    UI["Browser: HTML, CSS, Canvas"] <-->|"HTTP polling and commands"| API["FastAPI server"]
    API --> MPC["Random-shooting MPC"]
    Geometry["Programmed A* waypoint guidance"] --> MPC
    MPC -->|"candidate actions"| WM["PyTorch world model"]
    WM -->|"imagined state sequences"| MPC
    MPC -->|"first short action"| Physics["Pymunk environment"]
    Physics -->|"observed state"| API
    API -->|"state, predictions, metrics"| UI
```

The A* grid supplies programmed geometric waypoint guidance; it is not learned physics. For the complete runtime, training, and evaluation pipelines, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Technology

| Component | Implementation |
| --- | --- |
| Interface | HTML, CSS, JavaScript, Canvas; served by FastAPI |
| Backend | Python, FastAPI, Uvicorn |
| Physics | Pymunk, fixed timestep of 1/30 s |
| World model | PyTorch MLP and NumPy feature encoding |
| Planning | Random-shooting MPC and programmed A* waypoint guidance |
| Tests | pytest and FastAPI test client |

The frontend does **not** use React, TypeScript, Vite, or WebSockets. Browser state is polled over HTTP. Dependencies are unpinned; recorded runs used Python 3.13 and a CPU-only PyTorch build.

## How a decision is made

1. The server observes position, velocity, goal and obstacle geometry. Actions are bounded two-dimensional acceleration commands.
2. Model input includes normalized position and velocity, action, boundary features, and up to eight padded obstacle records. Obstacles are sorted to make predictions insensitive to input ordering. The goal guides planning but is not an input to the physical transition model.
3. The application samples 32 action sequences over 30 model steps and rolls the neural network forward. The interface displays these imagined trajectories.
4. MPC scores futures using waypoint distance, final speed, control effort and a soft obstacle-proximity penalty. It executes the first action for up to five physics steps, observes, and replans. Accepted obstacle or goal edits invalidate the current plan.
5. Immediately before each real step, a one-step model prediction is made from the same state and action. Its position is compared with the resulting observation. The recent mean covers up to 120 errors; this metric is distinct from multi-step rollout error.

The simulator includes walls, momentum, damping, rectangular barriers and restitution. Success requires the ball to remain within 0.36 simulation units of the goal for nine consecutive steps while moving below 0.4 units/s. A fast pass through the goal is not sufficient. Replanning uses feedback but does not retrain the model.

## Training and evaluation

[`train.py`](train.py) generates seeded episodes using the simulator. The baseline is a 50-input MLP with two 128-unit SiLU hidden layers and four outputs for position and velocity deltas. Pymunk callbacks identify collision steps, which are oversampled during training. Separately seeded layouts are used for evaluation. The recorded baseline run used 1,200 training episodes, 50 epochs and 120 held-out episodes. Its checkpoint, `experimental_model.pt`, is loaded by the app.

[`collision_experiment.py`](collision_experiment.py) fine-tunes a candidate using face-directed impacts with varied normal and tangential speeds. Model-selection and final-test seeds differ. The candidate `collision_model.pt` is experimental and is not used by the demo because its general rollout and navigation results were worse. `experimental_v1.pt` is an older, architecture-incompatible checkpoint retained for historical context.

To reproduce baseline training:

```powershell
.\.venv\Scripts\python.exe train.py --episodes 1200 --epochs 50
```

**This overwrites `experimental_model.pt` and `evaluation.json`.** Preserve artifacts before retraining. Baseline training uses CUDA if the installed PyTorch build reports it available, otherwise CPU. The recorded build reported `2.15.0+cpu`; the app loads the model on CPU.

## Measured results

These are recorded experiments, not guarantees for new layouts or hardware. See [paired_evaluation.json](paired_evaluation.json) for full counts, seeds and percentiles.

| Measurement | Baseline | Collision-focused candidate |
| --- | ---: | ---: |
| Targeted collision-step mean velocity error, 1,323 contact steps | 2.661 units/s | 1.039 units/s |
| General non-collision mean velocity error, 11,747 steps | 0.056 units/s | 0.121 units/s |
| General 30-step mean position error, 163 windows containing a collision | 0.485 units | 0.787 units |

The candidate improved targeted impacts but degraded general free-motion and longer-rollout performance.

- **Prepared layouts:** 17/18 successes in a headless baseline run: basic 6/6, turn 5/6, dynamic 6/6. One turn attempt timed out. The run used the earlier waypoint implementation; current code adds direct line-of-sight guidance for off-grid goals. See [rehearsal_benchmark.json](rehearsal_benchmark.json).
- **Path interruption:** In 6/6 controlled dynamic trials, a barrier was placed on the selected predicted path, the plan changed with matched random samples, and the ball reached the goal. See [dynamic_controlled.json](dynamic_controlled.json).
- **Unseen layouts:** An earlier baseline run succeeded in 11/12 attempts across six generated single-obstacle layouts. See [mpc_unseen_original_results.json](mpc_unseen_original_results.json).
- **CPU microbenchmark:** 100 fixed-state plans after five warmups, one PyTorch thread, 32 candidates and 30 steps: mean 6.94 ms, p95 7.49 ms per plan; mean 32-candidate batch forward time 0.045 ms. System load changes timings. See [latency_measurement.json](latency_measurement.json).
- **Tests:** 16 passed in the latest local run; FastAPI/Starlette emitted deprecation warnings.

## Install on Windows

1. Install Python 3.13 and ensure `python` is available in PowerShell.
2. Open PowerShell in this project directory.
3. Create an isolated environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Installation requires access to the Python package index. Once dependencies and the checkpoint are installed, the app itself works offline. A CUDA-enabled PyTorch build is optional for baseline training.

## Run locally

Double-click [start.bat](start.bat), then open [http://localhost:5173](http://localhost:5173). Keep the console window open. Alternatively:

```powershell
.\.venv\Scripts\python.exe run_app.py
```

The server binds to `127.0.0.1:5173` and serves the page and API. If the model fails to load, the interface reports it unavailable and disables starting.

## Interface controls

- **Level selector:** Load Basic navigation, Collision & replanning, or Dynamic obstacle. Changing selection resets the level.
- **Start / Pause:** Run or pause. **Reset ball** preserves edited geometry and goal; it can be rejected if a barrier covers the starting point. **Reset level** restores the selected layout.
- **Add barrier / Remove selected:** Add or remove a barrier, up to eight. Drag a barrier to move it and its lower-right handle to resize. Invalid edits and edits overlapping the ball are rejected.
- **Move goal:** Drag the green goal marker.
- **Show imagined trajectories:** Toggle cyan model rollouts. The bright line is selected; faint lines are sampled alternatives; orange is the observed trail.
- **Agent state and prediction error:** Show model-loading status, simulation state, current action, plan latency and measured one-step position errors.

Example levels are not proof of robust navigation. User-created layouts can be unreachable or cause timeouts.

## Tests and experiments

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe collision_experiment.py --episodes 5000 --epochs 35
.\.venv\Scripts\python.exe evaluate_models.py
.\.venv\Scripts\python.exe benchmark_mpc.py --checkpoint experimental_model.pt --output my_mpc_results.json
.\.venv\Scripts\python.exe benchmark_unseen.py
.\.venv\Scripts\python.exe rehearsal_benchmark.py --dynamic-only --output my_dynamic_results.json
.\.venv\Scripts\python.exe measure_latency.py
```

The collision experiment overwrites `collision_model.pt` and `collision_comparison.json`; evaluation overwrites `paired_evaluation.json`; the unseen-layout and latency scripts overwrite their corresponding result files. Tests cover stepping, collisions, goal detection, obstacle safety, encoding, inference, checkpoint loading, replanning and API behavior; they do not replace a visual browser rehearsal.

## Project structure

```text
world-model-navigator/
├── README.md                 # overview, setup and results
├── docs/ARCHITECTURE.md      # detailed diagrams and data flow
├── index.html                # Canvas interface and HTTP polling
├── server.py                 # FastAPI routes and simulation loop
├── physics.py                # Pymunk ground truth
├── world_model.py            # feature encoder and PyTorch network
├── planner.py                # MPC and geometric guidance
├── train.py                  # baseline data generation and training
├── collision_experiment.py   # collision-focused fine-tuning
├── evaluate_models.py        # paired held-out evaluation
├── benchmark_*.py            # navigation experiments
├── rehearsal_benchmark.py    # path-interruption experiment
├── measure_latency.py        # CPU latency measurement
├── *.pt / *.json             # checkpoints and recorded results
├── tests/                    # automated checks
├── requirements.txt
├── run_app.py
└── start.bat
```

The frontend and backend are currently files in one project directory, not separate React and API packages.

## Limitations and future work

- Collision prediction remains inaccurate, especially at high impact speeds. Additional collision-focused data and better models are potential research directions.
- Goal settling can time out, and navigation partly relies on programmed geometry. Test more seeds, moving-barrier timings, difficult layouts and unreachable goals.
- Pymunk uses discrete stepping; high-speed tunnelling has not been ruled out. The model supports at most eight obstacles and training did not cover every arrangement.
- A full interactive browser rehearsal and verified screenshots remain outstanding. Add automated browser tests and verify the presentation workflow.
- Pin and test dependencies across supported Python versions; keep reproducible benchmark outputs separate from retraining artifacts.

## Suggested 2–3 minute presentation

1. Start Basic navigation. Orange is observed motion, faint cyan lines are imagined futures, and the bright line is the selected plan.
2. Show the one-step error and distinguish it from full-rollout error. The network was trained offline.
3. Load Dynamic obstacle, start, and move a barrier into an imagined path. Explain that replanning uses the new observation; model weights do not change.
4. Explain the programmed waypoint guidance and the measured collision and timeout limitations.
