"""Paired final-test diagnostics. No training or model selection uses these seeds."""
import json
from pathlib import Path
import numpy as np
import torch
from collision_experiment import targeted, metrics
from train import collect
from world_model import WorldModel

def impact_groups(model, x, y, collisions, trajectories):
    with torch.inference_mode(): delta=model(torch.from_numpy(x)).numpy()
    errors=np.linalg.norm(delta[:,2:]-y[:,2:],axis=1)
    speed_groups={"slow":[],"medium":[],"fast":[]}
    angle_groups={"near_normal":[],"oblique":[]}
    flat=[step for trajectory in trajectories for step in trajectory]
    for i in np.flatnonzero(collisions):
        state=flat[i][0]; velocity=np.array(state["velocity"])
        speed=np.linalg.norm(velocity)
        group="slow" if speed<1.2 else "medium" if speed<2.5 else "fast"
        speed_groups[group].append(errors[i])
        # Determine nearest rectangle face from its boundary; only stratification.
        p=state["position"]
        distances=[]
        for r in state["obstacles"]:
            distances.extend([(abs(p[0]-r["x"]),0),(abs(p[0]-r["x"]-r["w"]),0),
                              (abs(p[1]-r["y"]),1),(abs(p[1]-r["y"]-r["h"]),1)])
        axis=min(distances)[1]
        ratio=abs(velocity[1-axis])/(abs(velocity[axis])+1e-6)
        angle_groups["oblique" if ratio>.5 else "near_normal"].append(errors[i])
    return {kind:{name:{"count":len(values),"velocity_mean":float(np.mean(values)) if values else None}
                  for name,values in groups.items()} for kind,groups in
            (("impact_speed",speed_groups),("impact_angle",angle_groups))}

def main():
    torch.set_num_threads(1)
    x,y,c,tr=targeted(999001,1000)
    gx,gy,gc,gt=collect(999002,100)
    # Preserve true per-step collision labels from the exact generated samples.
    offset=0; annotated=[]
    for trajectory in gt:
        annotated.append([(*item,bool(gc[offset+i])) for i,item in enumerate(trajectory)])
        offset+=len(trajectory)
    report={"seeds":{"targeted":999001,"general":999002},"models":{}}
    for name,filename in [("baseline","experimental_model.pt"),("candidate","collision_model.pt")]:
        model=WorldModel().eval()
        model.load_state_dict(torch.load(Path("models") / filename,map_location="cpu",weights_only=True)["state_dict"])
        report["models"][name]={"targeted":metrics(model,x,y,c,tr,12),
            "general":metrics(model,gx,gy,gc,annotated,30),
            "targeted_impact_groups":impact_groups(model,x,y,c,tr)}
    Path("results/paired_evaluation.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__": main()
