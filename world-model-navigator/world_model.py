"""Learned transition model; geometry is encoded in ball-relative coordinates."""
import numpy as np
import torch
from torch import nn
from physics import WIDTH, HEIGHT

MAX_OBSTACLES = 8

def features(state, action):
    x, y = state["position"]
    vx, vy = state["velocity"]
    # Sorting makes the padded representation independent of obstacle input order.
    rects = sorted(state["obstacles"], key=lambda r: (r["x"], r["y"], r["w"], r["h"]))
    out = [x / WIDTH, y / HEIGHT, vx / 4, vy / 4, *action,
           x / 2, (WIDTH-x) / 2, y / 2, (HEIGHT-y) / 2]
    for r in rects[:MAX_OBSTACLES]:
        out.extend([(r["x"] - x) / 2, (r["y"] - y) / 2,
                    r["w"] / 2, r["h"] / 2, 1.0])
    out.extend([0.0] * (5 * (MAX_OBSTACLES - len(rects))))
    return np.asarray(out, dtype=np.float32)

class WorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(50, 128), nn.SiLU(),
                                 nn.Linear(128, 128), nn.SiLU(),
                                 nn.Linear(128, 4))
    def forward(self, x):
        return self.net(x)

def predict(model, state, action):
    with torch.inference_mode():
        delta = model(torch.from_numpy(features(state, action))[None]).cpu().numpy()[0]
    result = dict(state)
    result["position"] = (np.asarray(state["position"]) + delta[:2]).tolist()
    result["velocity"] = (np.asarray(state["velocity"]) + delta[2:]).tolist()
    return result
