"""Evaluate the real physics loop; never use physics to predict planner futures."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from physics import Environment, Rect
from planner import MPC
from world_model import WorldModel

LEVELS = {
 "basic": [Rect(4.1,1.1,.7,2.1)],
 "turn": [Rect(4.7,2.0,.6,2.5),Rect(7.0,.5,.6,2.0)],
 "dynamic": [Rect(4.3,1.8,.65,2.2)],
}
def main():
    torch.set_num_threads(1)
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='models/experimental_model.pt')
    parser.add_argument('--output', default='results/mpc_results.json')
    args=parser.parse_args()
    checkpoint=Path(args.checkpoint)
    model=WorldModel()
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True)["state_dict"])
    records=[]
    for level, obstacles in LEVELS.items():
        for seed in range(3):
            e=Environment(position=(1,3),goal=(9,3),obstacles=obstacles)
            planner=MPC(model,seed=seed,candidates=32,horizon=30,action_interval=5)
            timings=[]; collisions=0; status="timeout"; action=[0,0]; changed=False; state=e.state()
            for step in range(900):
                if level=="dynamic" and step==150:
                    try:
                        e.set_obstacles([Rect(4.3,3.2,.65,2.2)])
                        changed=True
                    except ValueError:
                        pass
                if step%5==0:
                    result=planner.plan(e.state())
                    timings.append(result["latency_ms"])
                    action=result["action"]
                    if result["status"]=="unreachable":
                        status="unreachable"; break
                state=e.step(action)
                collisions+=int(e.collision)
                if state["success"]:
                    status="success"; break
            record={"level":level,"seed":seed,"status":status,"steps":step+1,
                    "end_position":state["position"],"collision_steps":collisions,
                    "moved_obstacle":changed,"plan_ms_mean":float(np.mean(timings)),
                    "plan_ms_p95":float(np.quantile(timings,.95))}
            records.append(record); print(json.dumps(record),flush=True)
    report={"checkpoint":str(checkpoint),"records":records}
    Path(args.output).write_text(json.dumps(report,indent=2))
if __name__=="__main__": main()
