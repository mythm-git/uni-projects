"""Extra randomized layouts for a modest out-of-sample navigation check."""
import json
from pathlib import Path
import numpy as np
import torch
from physics import Environment, Rect
from planner import MPC
from world_model import WorldModel

def main():
    torch.set_num_threads(1)
    model=WorldModel().eval()
    model.load_state_dict(torch.load("models/experimental_model.pt",map_location="cpu",weights_only=True)["state_dict"])
    rng=np.random.default_rng(891773)
    records=[]
    for layout in range(6):
        rects=[Rect(float(rng.uniform(3.5,6.0)),float(rng.uniform(.6,3.5)),
                    float(rng.uniform(.45,.8)),float(rng.uniform(1.,2.)))]
        for seed in range(2):
            env=Environment(obstacles=rects)
            planner=MPC(model,seed=seed,candidates=32,horizon=30,action_interval=5)
            status="timeout"; state=env.state(); collisions=0; times=[]
            for step in range(750):
                if step%5==0:
                    plan=planner.plan(state); times.append(plan["latency_ms"])
                    if plan["status"]=="unreachable": status="unreachable"; break
                    action=plan["action"]
                state=env.step(action)
                collisions+=int(env.collision)
                if state["success"]: status="success"; break
            record={"layout":layout,"obstacles":[vars(r) for r in rects],"seed":seed,
                    "status":status,"steps":step+1,"collision_steps":collisions,
                    "plan_ms_mean":float(np.mean(times))}
            records.append(record); print(json.dumps(record),flush=True)
    Path("results/mpc_unseen_results.json").write_text(json.dumps({"checkpoint":"experimental_model.pt","layout_seed":891773,"records":records},indent=2))
if __name__=="__main__": main()
