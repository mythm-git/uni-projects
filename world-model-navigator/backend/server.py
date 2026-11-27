"""Local single-user demo server; the simulation and planner run off the UI thread."""
import math
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from physics import Environment, Rect, DT, WIDTH, HEIGHT
from planner import MPC
from world_model import WorldModel, predict
from benchmark_mpc import LEVELS

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)

class Simulation:
    def __init__(self):
        self.lock=threading.RLock()
        self.model=None; self.model_error=None
        try:
            self.model=WorldModel().eval()
            checkpoint=torch.load(ROOT/"models"/"experimental_model.pt",map_location="cpu",weights_only=True)
            self.model.load_state_dict(checkpoint["state_dict"])
        except Exception as exc:
            self.model=None; self.model_error=str(exc)
        self.running=False
        self.level="basic"
        self.reset_level("basic")

    def reset_level(self,level):
        if level not in LEVELS: raise ValueError("Unknown level")
        self.level=level
        self.env=Environment(obstacles=LEVELS[level])
        self.planner=MPC(self.model,seed=0,candidates=32,horizon=30,action_interval=5) if self.model else None
        self.running=False; self.tick=0; self.plan=None; self.action=[0.,0.]
        self.trail=deque([list(self.env.body.position)],maxlen=400)
        self.errors=deque(maxlen=120); self.latest=None; self.status="ready"

    def reset_ball(self):
        obstacles=list(self.env.obstacles); goal=self.env.goal
        env=Environment(goal=goal,obstacles=obstacles)
        self.env=env; self.running=False; self.tick=0; self.plan=None; self.action=[0.,0.]
        self.trail=deque([list(env.body.position)],maxlen=400)
        self.errors.clear(); self.latest=None; self.status="ready"
        if self.model: self.planner=MPC(self.model,seed=0,candidates=32,horizon=30,action_interval=5)

    def tick_once(self):
        if not self.running or not self.model: return
        state=self.env.state()
        if self.tick%5==0 or self.plan is None:
            self.plan=self.planner.plan(state)
            self.action=self.plan["action"]
            if self.plan["status"]=="unreachable":
                self.status="unreachable"; self.running=False; return
        predicted=predict(self.model,state,self.action)
        actual=self.env.step(self.action)
        self.latest=float(np.linalg.norm(np.asarray(predicted["position"])-actual["position"]))
        self.errors.append(self.latest)
        self.trail.append(actual["position"])
        self.tick+=1
        if actual["success"]:
            self.status="goal reached"; self.running=False
        elif self.tick>=1800:
            self.status="timeout"; self.running=False
        else: self.status="navigating"

    def edit(self,rects):
        self.env.set_obstacles(rects)
        self.plan=None
        if self.status=='unreachable': self.status='paused'

    def snapshot(self):
        return {"state":self.env.state(),"running":self.running,"model_loaded":self.model is not None,
                "model_error":self.model_error,"model":"experimental_model.pt","level":self.level,
                "status":self.status,"action":self.action,"plan":self.plan,"trail":list(self.trail),
                "latest_error":self.latest,
                "mean_error":float(np.mean(self.errors)) if self.errors else None,"tick":self.tick}

sim=Simulation()
app=FastAPI()

@app.on_event("startup")
def start_loop():
    def loop():
        deadline=time.perf_counter()
        while True:
            with sim.lock:
                try: sim.tick_once()
                except Exception as exc:
                    sim.running=False; sim.status="simulation error: "+str(exc)
            deadline+=DT
            now=time.perf_counter()
            if now>deadline+DT: deadline=now
            time.sleep(max(0,deadline-time.perf_counter()))
    threading.Thread(target=loop,daemon=True).start()

@app.get("/")
def index(): return FileResponse(ROOT/"frontend"/"index.html")

@app.get("/api/state")
def state():
    with sim.lock: return sim.snapshot()

class Command(BaseModel):
    command:str
    level:str|None=None

@app.post("/api/command")
def command(body:Command):
    with sim.lock:
        try:
            if body.command=="start":
                if not sim.model: raise ValueError("World model unavailable")
                if sim.status in ("goal reached","timeout","unreachable"): raise ValueError("Reset the ball before restarting")
                sim.running=True; sim.status="navigating"
            elif body.command=="pause": sim.running=False; sim.status="paused"
            elif body.command=="reset_ball": sim.reset_ball()
            elif body.command=="reset_level": sim.reset_level(body.level or sim.level)
            else: raise ValueError("Unknown command")
        except ValueError as exc: raise HTTPException(status_code=400,detail=str(exc))
        return sim.snapshot()

class Edit(BaseModel):
    obstacles:list[dict]

@app.post("/api/obstacles")
def obstacles(body:Edit):
    with sim.lock:
        try:
            rects=[Rect(**r) for r in body.obstacles]
            sim.edit(rects)
        except (ValueError,TypeError) as exc: raise HTTPException(status_code=400,detail=str(exc))
        return sim.snapshot()

class Goal(BaseModel):
    x:float
    y:float

@app.post("/api/goal")
def goal(body:Goal):
    with sim.lock:
        if not (math.isfinite(body.x) and math.isfinite(body.y) and .4<=body.x<=WIDTH-.4 and .4<=body.y<=HEIGHT-.4):
            raise HTTPException(status_code=400,detail="Goal is outside the playfield")
        sim.env.goal=(body.x,body.y); sim.env.goal_steps=0; sim.plan=None
        if sim.status=='unreachable': sim.status='paused'
        return sim.snapshot()
