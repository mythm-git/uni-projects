"""Collision-focused training and paired evaluation. Seeds separate all splits."""
import argparse
import json
import math
import random
from pathlib import Path
import numpy as np
import torch
from physics import Environment, Rect, RADIUS
from train import collect
from world_model import WorldModel, features, predict

def targeted(seed, episodes):
    rng = np.random.default_rng(seed)
    rows, trajectories = [], []
    for _ in range(episodes):
        # Spawn just outside one face, aiming towards it with a tangential component.
        r = Rect(float(rng.uniform(3, 6.5)), float(rng.uniform(1, 3.5)),
                 float(rng.uniform(.5, 1.3)), float(rng.uniform(.8, 1.8)))
        side = int(rng.integers(4))
        speed = float(rng.uniform(.4, 4.0))
        tangent = float(rng.uniform(-2.0, 2.0))
        gap = float(rng.uniform(.01, .18))
        if side == 0:
            pos = (r.x-RADIUS-gap, rng.uniform(r.y+.15, r.y+r.h-.15)); vel = (speed, tangent)
        elif side == 1:
            pos = (r.x+r.w+RADIUS+gap, rng.uniform(r.y+.15, r.y+r.h-.15)); vel = (-speed,tangent)
        elif side == 2:
            pos = (rng.uniform(r.x+.15, r.x+r.w-.15),r.y-RADIUS-gap); vel = (tangent,speed)
        else:
            pos = (rng.uniform(r.x+.15, r.x+r.w-.15),r.y+r.h+RADIUS+gap); vel = (tangent,-speed)
        # Additional distant obstacles introduce different arrangements without overlap.
        obstacles = [r]
        if rng.random() < .5:
            obstacles.append(Rect(.4, .4, .5, .7))
        e = Environment(position=pos, obstacles=obstacles)
        e.body.velocity = vel
        action = rng.uniform(-1,1,2)
        action /= max(1.0, np.linalg.norm(action))
        trajectory=[]
        for _ in range(12):
            before = e.state()
            after = e.step(action)
            delta = np.array(after["position"]+after["velocity"])-np.array(before["position"]+before["velocity"])
            rows.append((features(before,action),delta,e.collision))
            trajectory.append((before,action.copy(),after,e.collision))
        trajectories.append(trajectory)
    return (np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows]).astype(np.float32),
            np.array([r[2] for r in rows]), trajectories)

def metrics(model, x,y,c,trajectories, horizon):
    with torch.inference_mode():
        d=model(torch.from_numpy(x)).numpy()-y
    out={}
    for name,mask in (("collision",c),("free",~c)):
        out[name]={"count":int(mask.sum()),"position_mean":float(np.linalg.norm(d[mask,:2],axis=1).mean()),
                   "velocity_mean":float(np.linalg.norm(d[mask,2:],axis=1).mean()),
                   "velocity_p90":float(np.quantile(np.linalg.norm(d[mask,2:],axis=1),.9))}
    groups={"contains_collision":[],"no_collision":[]}
    for tr in trajectories:
        if len(tr)<horizon: continue
        for start in range(0,len(tr)-horizon+1,horizon):
            st=tr[start][0]
            for j in range(horizon): st=predict(model,st,tr[start+j][1])
            target=tr[start+horizon-1][2]
            label="contains_collision" if any(len(t)>3 and t[3] for t in tr[start:start+horizon]) else "no_collision"
            groups[label].append(float(np.linalg.norm(np.array(st["position"])-target["position"])))
    out["rollout_"+str(horizon)]={k:{"count":len(v),"position_mean":float(np.mean(v)) if v else None} for k,v in groups.items()}
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--episodes",type=int,default=5000)
    p.add_argument("--epochs",type=int,default=35)
    args=p.parse_args()
    torch.manual_seed(75); np.random.seed(75); random.seed(75); torch.set_num_threads(4)
    print("torch",torch.__version__,"cuda_build",torch.version.cuda,"cuda_available",torch.cuda.is_available(),flush=True)
    # Baseline checkpoint is loaded without overwriting it.
    baseline=WorldModel()
    baseline.load_state_dict(torch.load("models/experimental_model.pt",map_location="cpu",weights_only=True)["state_dict"])
    baseline.eval()
    bx,by,bc,_=collect(424242,800)
    cx,cy,cc,_=targeted(424243,args.episodes)
    x,y,c=np.concatenate([bx,cx]),np.concatenate([by,cy]),np.concatenate([bc,cc])
    sx,sy,_,_=targeted(999000,400)  # Model selection only; distinct from final test.
    vx,vy,vc,vt=targeted(999001,1000)
    fx,fy,fc,_=collect(999002,100)
    print("training transitions",len(x),"contacts",int(c.sum()),"heldout targeted contacts",int(vc.sum()),flush=True)
    model=WorldModel()
    model.load_state_dict(baseline.state_dict())
    opt=torch.optim.Adam(model.parameters(),lr=.0003)
    tx,ty=torch.from_numpy(x),torch.from_numpy(y)
    weights=torch.tensor(np.where(c,3.,1.),dtype=torch.float32)
    best=float("inf"); best_state=None
    for epoch in range(args.epochs):
        model.train()
        for indices in torch.multinomial(weights,len(weights),replacement=True).split(1024):
            loss=((model(tx[indices])-ty[indices])**2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.inference_mode(): score=((model(torch.from_numpy(sx))-torch.from_numpy(sy))**2).mean().item()
        if score<best:
            best=score; best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        print("epoch",epoch+1,"target_validation_mse",score,flush=True)
    model.load_state_dict(best_state); model.eval()
    report={"seed":{"training":424243,"heldout_targeted":999001,"heldout_general":999002},
        "baseline":{"targeted":metrics(baseline,vx,vy,vc,vt,12),"general_one_step":metrics(baseline,fx,fy,fc,[],30)},
        "improved":{"targeted":metrics(model,vx,vy,vc,vt,12),"general_one_step":metrics(model,fx,fy,fc,[],30)}}
    torch.save({"state_dict":model.state_dict(),"report":report},"models/collision_model.pt")
    Path("results/collision_comparison.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__": main()
