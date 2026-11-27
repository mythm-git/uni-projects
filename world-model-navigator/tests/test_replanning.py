from physics import Environment, Rect
from planner import MPC
from test_planner import ConstantModel

def test_changed_geometry_is_observed_on_next_plan():
    env = Environment(obstacles=[Rect(4, .5, .6, 2)])
    before = MPC(ConstantModel(0), seed=1, candidates=8, horizon=5).plan(env.state())
    env.set_obstacles([Rect(4, 2.0, .6, 3)])
    after = MPC(ConstantModel(0), seed=1, candidates=8, horizon=5).plan(env.state())
    assert before['status'] == after['status'] == 'planning'
    assert before['target'] != after['target'] or before['action'] != after['action']
