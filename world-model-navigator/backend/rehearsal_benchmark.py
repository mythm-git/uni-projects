"""Repeatable headless navigation and deliberate path interruption benchmark."""
import json
import time
import copy
import argparse
from pathlib import Path
import numpy as np
import torch
from physics import Environment, Rect, RADIUS
from planner import MPC
from benchmark_mpc import LEVELS
from world_model import WorldModel

def blocker(plan, env):
    path=plan["paths"][plan["selected"]]
    px,py=env.body.position
    for x,y in path[14:][::3]:
        r=Rect(float(x-.28),float(y-.28),.56,.56)
        if r.valid() and not r.overlaps_ball(px,py) and not any(
            r.x<q.x+q.w and r.x+r.w>q.x and r.y<q.y+q.h and r.y+r.h>q.y for q in env.obstacles):
            return r
    return None

def main():
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    model=WorldModel().eval()
    model.load_state_dict(torch.load("models/experimental_model.pt",map_location="cpu",weights_only=True)["state_dict"])
    parser=argparse.ArgumentParser()
    parser.add_argument('--dynamic-only',action='store_true')
    parser.add_argument('--output',default='results/rehearsal_benchmark.json')
    args=parser.parse_args()
    results=[]
    for level, obstacles in LEVELS.items():
        if args.dynamic_only and level!='dynamic': continue
        for seed in range(6):
            env=Environment(obstacles=obstacles); planner=MPC(model,seed=seed,candidates=32,horizon=30,action_interval=5)
            ticks=0; times=[]; status="timeout"; interrupted=False; changed=False; plan=None; action=[0.,0.]
            for step in range(900):
                state=env.state()
                if step%5==0:
                    rng_before=copy.deepcopy(planner.rng.bit_generator.state)
                    plan=planner.plan(state); times.append(plan["latency_ms"]); action=plan["action"]
                    if plan["status"]=="unreachable": status="unreachable"; break
                    if level=="dynamic" and not interrupted and step>=35:
                        rect=blocker(plan,env)
                        if rect:
                            oldpath=np.array(plan["paths"][plan["selected"]])
                            inside=((oldpath[:,0]>=rect.x)&(oldpath[:,0]<=rect.x+rect.w)&
                                    (oldpath[:,1]>=rect.y)&(oldpath[:,1]<=rect.y+rect.h))
                            if inside.any():
                                env.set_obstacles([*env.obstacles,rect]); interrupted=True
                                planner.rng.bit_generator.state=rng_before
                                replanned=planner.plan(env.state()); times.append(replanned["latency_ms"])
                                changed=not np.allclose(oldpath,np.array(replanned["paths"][replanned["selected"]]))
                                action=replanned["action"]
                state=env.step(action); ticks=step+1
                if state["success"]: status="success"; break
            record={"level":level,"seed":seed,"status":status,"ticks":ticks,
                    "path_interrupted":interrupted,"plan_changed":changed,
                    "latency_mean_ms":float(np.mean(times)),"latency_p95_ms":float(np.quantile(times,.95))}
            results.append(record); print(json.dumps(record),flush=True)
    Path(args.output).write_text(json.dumps({"checkpoint":"experimental_model.pt",
        "cpu_threads":1,"candidates":32,"horizon_steps":30,"results":results},indent=2))
if __name__=="__main__": main()
