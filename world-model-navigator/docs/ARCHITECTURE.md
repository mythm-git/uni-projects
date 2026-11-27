# System architecture

World Model Navigator separates a ground-truth physics simulator from a neural transition model. The simulator creates training experience and executes selected actions. The trained model predicts future states. MPC evaluates those predictions and chooses short actions. The browser visualizes observations and predictions.

## Complete runtime

```mermaid
flowchart LR
    User["User"]
    UI["Browser: frontend/index.html, Canvas"]
    API["FastAPI: backend/server.py"]
    Sim["Simulation state and fixed-step loop"]
    Phys["Pymunk: backend/physics.py"]
    Guide["A* waypoint: backend/planner.py"]
    MPC["Random-shooting MPC: backend/planner.py"]
    Encode["Feature encoder: backend/world_model.py"]
    Model["PyTorch MLP and baseline checkpoint"]
    User -->|"controls and edits"| UI
    UI -->|"HTTP POST commands and edits"| API
    UI -->|"HTTP GET /api/state polling"| API
    API -->|"JSON snapshot"| UI
    API <--> Sim
    Sim -->|"real state and goal"| Guide
    Guide -->|"geometric waypoint"| MPC
    Sim -->|"state and obstacle geometry"| MPC
    MPC -->|"candidate state and action"| Encode
    Encode --> Model
    Model -->|"predicted deltas"| MPC
    MPC -->|"selected first action"| Sim
    Sim -->|"execute action"| Phys
    Phys -->|"observed next state"| Sim
```

- **Browser:** Canvas renders the simulation, recorded trail, selected trajectory and a subset of candidates. It polls state over HTTP and sends control, obstacle and goal edits.
- **FastAPI server:** Loads `models/experimental_model.pt` on CPU, owns the simulation and planner, exposes the local API and runs a fixed-step loop in a background thread.
- **Pymunk environment:** Applies bounded acceleration, damping and collision response to the ball. Goal detection requires a low-speed dwell.
- **Waypoint guidance:** Programmed A* on a grid uses known obstacle geometry to choose a local target. It is not learned and does not simulate dynamics.
- **MPC:** Samples and scores candidate actions using neural predictions, then returns the first action segment.
- **World model:** A PyTorch MLP predicts the change in ball position and velocity.

## Physics and training-data generation

```mermaid
flowchart LR
    Seed["Seeded layout and trajectory"]
    State["Ball state and obstacle geometry"]
    Action["Bounded sampled acceleration"]
    Engine["Pymunk step: ground truth"]
    Next["Observed next state"]
    Contact["Pymunk collision callback"]
    Sample["Features, state delta, collision label"]
    Seed --> State
    State --> Engine
    Action --> Engine
    Engine --> Next
    Engine --> Contact
    State --> Sample
    Action --> Sample
    Next --> Sample
    Contact --> Sample
```

`backend/train.py` generates seeded trajectories and randomized obstacle layouts. Samples contain encoded state and action, the observed state delta, and a collision label. The baseline training run oversamples collision transitions. `backend/collision_experiment.py` adds face-directed impacts with varied normal and tangential velocities. Samples are generated in memory rather than distributed as a large dataset.

## Offline training and evaluation

```mermaid
flowchart LR
    Train["Training layouts and transitions"]
    Validation["Separately seeded validation layouts"]
    Features["Normalized features and target deltas"]
    Fit["PyTorch MLP: Adam and mean squared error"]
    Checkpoint["Saved checkpoint"]
    Report["One-step and rollout evaluation"]
    Train --> Features --> Fit --> Checkpoint
    Validation --> Report
    Checkpoint --> Report
```

The baseline MLP has a 50-value input, two 128-unit SiLU hidden layers and four delta outputs. Baseline training records losses and reports collision and non-collision one-step errors and a 30-step rollout position error. The collision-focused experiment fine-tunes from the baseline, selects a candidate using a separate validation seed, and compares baseline and candidate on identical held-out targeted and general data. `backend/evaluate_models.py` also groups multi-step windows by whether they contain a collision. Training updates weights **offline**; moving a barrier and replanning do not update weights.

## Learned inference and MPC

```mermaid
sequenceDiagram
    participant S as Current observation
    participant G as Programmed waypoint
    participant P as MPC planner
    participant M as Learned transition model
    participant E as Real physics
    S->>G: Position, goal and obstacle geometry
    G-->>P: Local waypoint
    S->>P: Current state
    P->>P: Sample candidate action sequences
    loop 30 predicted steps for each candidate
        P->>M: Encoded predicted state and action
        M-->>P: Predicted position and velocity deltas
        P->>P: Accumulate imagined state
    end
    P->>P: Score imagined progress, speed, effort and obstacle proximity
    P->>E: Apply first short action
    E-->>S: Observe actual next state
    Note over S,P: Replan every five steps or after accepted geometry edits
```

The observation contains position, velocity, goal and obstacle geometry. The goal is used by the planner, not the transition network. Model features include normalized kinematics and action, boundary distances, and sorted padded obstacle records with masks; the limit is eight obstacles. At runtime, 32 candidate sequences are rolled out in batches for 30 model steps. The real Pymunk engine is never called to advance hypothetical candidate futures.

## Frontend/backend communication and error metric

```mermaid
sequenceDiagram
    participant B as Browser
    participant A as FastAPI
    participant S as Simulation loop
    loop approximately every 100 ms
        B->>A: GET /api/state
        A-->>B: Observed state, trail, last plan and metrics
    end
    B->>A: POST /api/command
    B->>A: POST /api/obstacles or /api/goal
    A->>S: Apply valid edit and invalidate plan
    S->>S: Replan on next running step
```

The latest one-step position error is calculated by predicting from the observed state and chosen action immediately before a real step, then comparing with that step's observed position. The displayed recent mean uses up to 120 such errors. A displayed multi-step path is the **last planned rollout**, not a sequence of future ground-truth physics states. See the [README](../README.md) for setup, recorded measurements and limitations.
