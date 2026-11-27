# World Model Navigator

World Model Navigator is a local university research prototype developed for a HAW Hamburg presentation on **World Models in Agentic AI**. An agent navigates a ball through a 2D environment by using a trained neural network to imagine possible outcomes and model-predictive control (MPC) to select short actions.

The demonstration runs locally after installation, with no external AI API. It is an educational prototype, not a Dreamer implementation or a claim of general physical understanding.

## Features

- A fixed-step Pymunk environment with momentum, damping, walls, obstacles, and collision response.
- A trained PyTorch dynamics model and a random-shooting MPC planner.
- A Canvas interface showing candidate futures, the selected prediction, and the ball's observed trail.
- Live barrier and goal editing, three example layouts, and start, pause, and reset controls.
- Measured one-step prediction error, status information, automated tests, and recorded experiments.

## How the World Model works

The simulator generates training experiences containing a ball state, action, obstacle geometry, observed next state, and collision label. A small neural network learns to predict the change in position and velocity. During navigation, MPC samples candidate action sequences and repeatedly applies the learned model to imagine their consequences. It scores those predictions, executes only a short action in the physics environment, observes the result, and replans.

Programmed A* geometry supplies waypoint guidance around barriers; it is not learned physics. Moving a barrier causes replanning, not retraining. The ground-truth simulator executes real actions and evaluates predictions; it is not used to generate imagined trajectories.

## Architecture

```mermaid
flowchart LR
    UI["Canvas interface"] <-->|"HTTP"| API["FastAPI server"]
    API --> MPC["Model-predictive control"]
    Geometry["Programmed waypoint guidance"] --> MPC
    MPC -->|"candidate actions"| Model["Learned PyTorch model"]
    Model -->|"imagined futures"| MPC
    MPC -->|"chosen action"| Physics["Pymunk physics"]
    Physics -->|"observation"| API
```

See the [architecture guide](docs/ARCHITECTURE.md) for the full training, inference, and communication pipelines.

## Project structure

| Path | Purpose |
| --- | --- |
| [frontend/index.html](frontend/index.html) | Browser interface and Canvas visualization |
| [backend/server.py](backend/server.py) | FastAPI routes and simulation loop |
| [backend/physics.py](backend/physics.py) | Ground-truth Pymunk environment |
| [backend/world_model.py](backend/world_model.py) | Feature encoding and neural network |
| [backend/planner.py](backend/planner.py) | MPC and programmed waypoint guidance |
| [backend/train.py](backend/train.py) | Baseline data generation and training |
| [backend/](backend/) | Evaluation and navigation benchmark scripts |
| [models/](models/) | Baseline and experimental model checkpoints |
| [tests/](tests/) | Physics, model, planner, and API tests |
| [results/](results/) | Recorded evaluation and benchmark results |
| [docs/RESEARCH.md](docs/RESEARCH.md) | Training details, measurements, and limitations |

## Quick start

Follow the beginner-friendly [Windows installation guide](INSTALLATION.md) to clone the repository, install dependencies, run the demo, and troubleshoot common issues. Start the application with [start.bat](start.bat) or `.\.venv\Scripts\python.exe run_app.py`, then open [http://localhost:5173](http://localhost:5173).

The frontend and backend run in **one Python process**. Node.js is optional and only used for an optional JavaScript syntax check.

## Technologies

Python, PyTorch, NumPy, Pymunk, FastAPI, Uvicorn, HTML, CSS, JavaScript, Canvas, and pytest. The frontend does not use React or a Node development server.

## Results and limitations

A recorded headless baseline run succeeded in 17 of 18 attempts across three example layouts; one attempt timed out. In six controlled dynamic-obstacle trials, a barrier was placed on the selected predicted path and the selected plan changed using matched random samples. These are small experiments, not a guarantee for arbitrary layouts. Collision prediction remains imperfect, particularly at higher speeds.

The displayed one-step error compares a prediction and the following real observation from the same state and action; it is not the error of an entire imagined trajectory. Full metrics, reproduction commands, and limitations are in [Research results](docs/RESEARCH.md).

Browser interaction and a complete live presentation rehearsal were not verified in the original development session because browser automation was unavailable. No screenshot is included without verification. Test the demo on the presentation computer before using it live.

## Authors

- Maytham Hachem
- Omar Ebrahem
- Fares Abdelkader
