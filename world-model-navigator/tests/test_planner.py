import numpy as np
import torch
from physics import Environment, Rect
from planner import MPC, waypoint

class ConstantModel(torch.nn.Module):
    def __init__(self, change):
        super().__init__()
        self.change=change
        self.calls=0
    def forward(self,x):
        self.calls+=1
        result=torch.zeros((len(x),4))
        result[:,0]=self.change
        return result

def test_model_changes_imagined_paths():
    state=Environment().state()
    a,b=ConstantModel(0),ConstantModel(.05)
    x=MPC(a,seed=2,candidates=8,horizon=5).plan(state)
    y=MPC(b,seed=2,candidates=8,horizon=5).plan(state)
    assert a.calls==5 and b.calls==5
    assert not np.allclose(x["paths"],y["paths"])
    assert np.linalg.norm(x["action"])<=1.00001

def test_wall_makes_route_unreachable():
    state=Environment(obstacles=[Rect(4,0,1,6)]).state()
    assert waypoint(state) is None
