"""CPU latency benchmark, single process / one PyTorch thread."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from physics import Environment
from planner import MPC
from world_model import WorldModel

class TimedModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__(); self.model=model; self.samples=[]
    def forward(self, x):
        start=time.perf_counter(); result=self.model(x); self.samples.append((time.perf_counter()-start)*1000)
        return result

def main():
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    model=WorldModel().eval()
    model.load_state_dict(torch.load("models/experimental_model.pt",map_location="cpu",weights_only=True)["state_dict"])
    timed=TimedModel(model).eval(); planner=MPC(timed,seed=4,candidates=32,horizon=30)
    state=Environment().state()
    for _ in range(5): planner.plan(state)
    timed.samples.clear()
    durations=[planner.plan(state)["latency_ms"] for _ in range(100)]
    def summary(values): return {"count":len(values),"mean_ms":float(np.mean(values)),"p95_ms":float(np.quantile(values,.95))}
    report={"torch_threads":1,"candidates":32,"horizon_steps":30,"warmup_plans":5,
            "plan":summary(durations),"model_forward_batch":summary(timed.samples)}
    Path("results/latency_measurement.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
