import numpy as np
import torch
from world_model import WorldModel, features, predict

def test_obstacle_order_is_irrelevant():
    obstacles = [dict(x=4, y=1, w=1, h=2), dict(x=2, y=3, w=.5, h=.8)]
    state = dict(position=[1,2], velocity=[.2,.3], obstacles=obstacles)
    first = features(state, [0,0])
    state["obstacles"] = obstacles[::-1]
    np.testing.assert_array_equal(first, features(state, [0,0]))

def test_prediction_uses_network():
    state = dict(position=[1.,2.], velocity=[0.,0.], obstacles=[])
    model = WorldModel()
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    unchanged = predict(model, state, [0,0])
    with torch.no_grad():
        model.net[-1].bias[0] = .2
    shifted = predict(model, state, [0,0])
    assert unchanged["position"] != shifted["position"]
