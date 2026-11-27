"""Reproducible offline training and held-out trajectory evaluation."""
import argparse
import json
import random
import numpy as np
import torch
from physics import Environment, Rect
from world_model import WorldModel, features, predict

def collect(seed, episodes, steps=120):
    rng = np.random.default_rng(seed)
    samples, trajectories = [], []
    for episode in range(episodes):
        # Each episode gets a new layout; validation uses a separate seed.
        rects = [Rect(float(rng.uniform(3, 7)), float(rng.uniform(.4, 4)),
                      float(rng.uniform(.3, 1.1)), float(rng.uniform(.5, 1.7)))
                 for _ in range(int(rng.integers(0, 4)))]
        e = Environment(position=(float(rng.uniform(.5, 2)), float(rng.uniform(.5, 5.5))),
                        obstacles=rects)
        e.body.velocity = tuple(rng.uniform(-2.5, 2.5, 2))
        trajectory = []
        action = np.zeros(2)
        for t in range(steps):
            if t % 10 == 0:
                action = rng.uniform(-1, 1, 2)
                action /= max(1.0, np.linalg.norm(action))
            before = e.state()
            after = e.step(action)
            old = np.array(before["position"] + before["velocity"])
            new = np.array(after["position"] + after["velocity"])
            delta = new - old
            # Ground-truth collision callback is used for evaluation and sampling only.
            collision = e.collision
            samples.append((features(before, action), delta, collision))
            trajectory.append((before, action.copy(), after))
        trajectories.append(trajectory)
    x = np.stack([s[0] for s in samples])
    y = np.stack([s[1] for s in samples]).astype(np.float32)
    c = np.array([s[2] for s in samples])
    return x, y, c, trajectories

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=800)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    seed = 42
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)
    x,y,c,_ = collect(seed, args.episodes)
    vx,vy,vc,trajectories = collect(100042, max(30,args.episodes//10))
    print("train",len(x),"collision",int(c.sum()),"validation",len(vx),"collision",int(vc.sum()),flush=True)
    model = WorldModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    tx,ty = torch.from_numpy(x),torch.from_numpy(y)
    xt,yt = torch.from_numpy(vx).to(device),torch.from_numpy(vy).to(device)
    # Upweight rare contacts without discarding free-motion observations.
    weights = torch.tensor(np.where(c, 4.0, 1.0), dtype=torch.float32)
    history=[]
    for epoch in range(args.epochs):
        order=torch.multinomial(weights,len(weights),replacement=True)
        model.train()
        for indices in order.split(512):
            px,py=tx[indices].to(device),ty[indices].to(device)
            loss=((model(px)-py)**2).mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        model.eval()
        with torch.inference_mode():
            val=((model(xt)-yt)**2).mean().item()
        history.append({"epoch":epoch+1,"train_batch_loss":loss.item(),"validation_loss":val})
        print("epoch",epoch+1,"validation",val,flush=True)
    model.cpu().eval()
    with torch.inference_mode(): pred=model(torch.from_numpy(vx)).numpy()
    diff=pred-vy
    metrics={"one_step_position_mean":float(np.linalg.norm(diff[:,:2],axis=1).mean()),
             "one_step_velocity_mean":float(np.linalg.norm(diff[:,2:],axis=1).mean())}
    for label, mask in [("collision",vc),("noncollision",~vc)]:
        metrics[label]={"count":int(mask.sum()),
           "position_mean":float(np.linalg.norm(diff[mask,:2],axis=1).mean()) if mask.any() else None,
           "velocity_mean":float(np.linalg.norm(diff[mask,2:],axis=1).mean()) if mask.any() else None}
    errors=[]
    for tr in trajectories:
        for start in range(0,len(tr)-30,30):
            state=tr[start][0]
            for j in range(30):
                state=predict(model,state,tr[start+j][1])
            errors.append(np.linalg.norm(np.array(state["position"])-np.array(tr[start+29][2]["position"])))
    metrics["rollout_30_step_position_mean"]=float(np.mean(errors))
    torch.save({"state_dict":model.state_dict(),"seed":seed,"metrics":metrics,"history":history}, "models/experimental_model.pt")
    with open("results/evaluation.json","w") as f: json.dump({"metrics":metrics,"history":history},f,indent=2)
    print(json.dumps(metrics,indent=2),flush=True)

if __name__ == "__main__":
    main()
