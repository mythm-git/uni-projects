# Installation and local usage on Windows

This guide starts both the browser interface and the simulation backend. They are served by **one Python process**; there is no separate frontend server or build step.

## 1. Install the prerequisites

- **Python 3.13:** Install Python from [python.org](https://www.python.org/downloads/windows/) and enable “Add Python to PATH” during installation. The project was tested with Python 3.13; other versions have not been fully verified.
- **Git for Windows:** Install it from [git-scm.com](https://git-scm.com/download/win).
- **Node.js:** **Optional.** The application does not use React, npm, Vite, or a Node server. Node is only needed if you want to run the optional JavaScript syntax check. If desired, install it from [nodejs.org](https://nodejs.org/).

Open a **new PowerShell window** after installation and check the commands:

```powershell
python --version
git --version
# Optional:
node --version
```

## 2. Download the repository

In PowerShell, choose a folder where you want the repository. For example, the following commands clone it inside your user profile and enter the project directory:

```powershell
cd $HOME
git clone https://github.com/mythm-git/uni-projects.git
cd uni-projects\world-model-navigator
```

If you already cloned the repository, use `cd` to enter its `world-model-navigator` folder instead. Run the remaining commands from that folder.

## 3. Create the environment and install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The first installation downloads packages, including PyTorch, and may take several minutes. No PowerShell environment activation is required: the commands explicitly use the virtual environment's Python. The application runs locally without internet after installation; the included checkpoint is loaded on CPU.

## 4. Start the application

From the project folder, run:

```powershell
.\.venv\Scripts\python.exe run_app.py
```

Alternatively, double-click `start.bat` in the project folder. Keep the console window open and visit [http://localhost:5173](http://localhost:5173) in a browser. FastAPI serves both the API and the frontend at that address.

If port 5173 is already in use, start the same app on a different port:

```powershell
.\.venv\Scripts\python.exe run_app.py --port 5180
```

Then open [http://localhost:5180](http://localhost:5180).

## 5. Stop and restart

In the server's PowerShell window, press **Ctrl+C**. If you started with `start.bat`, close its console after the server stops. To restart, open PowerShell in the project folder and repeat the start command; dependencies do not need to be reinstalled each time.

## 6. Run tests (optional)

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

For the optional frontend JavaScript syntax check, install Node.js first, then run:

```powershell
.\.venv\Scripts\python.exe backend\check_frontend.py
```

## 7. Use the interface

- Select one of the three example levels, then choose **Start** or **Pause**.
- **Reset ball** preserves your current obstacles and goal; **Reset level** restores the selected layout.
- Drag a barrier to move it, or drag its lower-right handle to resize it. Use **Add barrier** and **Remove selected** to edit the layout. Edits overlapping the ball or extending outside the playfield are rejected.
- Drag the green goal marker to move the goal. Toggle **Show imagined trajectories** to hide or show predictions.
- Faint cyan lines are model-generated candidate futures, the bright line is selected, and the orange trail shows actual observed motion. The displayed latest and recent mean errors compare one-step model predictions with actual next positions.

## Troubleshooting

- **`python` or `git` is not recognized:** Reopen PowerShell after installation and ensure the relevant program was added to PATH.
- **Package installation fails:** Check the internet connection and Python version. Retry the pip install command and read the error; `requirements.txt` is currently unpinned, so dependency compatibility can change.
- **“Address already in use” or the wrong page appears:** Another process is using port 5173. Stop that process if appropriate, or use the `--port 5180` command above and open the corresponding URL.
- **Model unavailable:** Confirm `models\experimental_model.pt` exists and dependencies installed successfully. The startup console may show an error. Restore the checkpoint from the repository if it is missing.
- **Page shows “Disconnected”:** Make sure the server console is still open and the browser is using the same port. Restart the server if needed.
- **A barrier edit is rejected:** Rectangles must remain inside the playfield and may not overlap the ball. Reset the level if a layout becomes difficult.
- **Ball times out or the goal is unreachable:** The learned model and planner are imperfect. Reset the ball or level, or adjust the layout; success is not guaranteed.
- **PowerShell blocks script activation:** Use the explicit `.\.venv\Scripts\python.exe` commands in this guide. They do not require `Activate.ps1` or a change to execution policy.

For model details, measured results, and limitations, see the [README](README.md) and [architecture guide](docs/ARCHITECTURE.md).
