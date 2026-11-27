import numpy as np
from physics import Environment
from planner import waypoint

def test_final_waypoint_targets_exact_goal_not_grid_rounding():
    env=Environment(position=(8.0,3.0),goal=(9.13,3.11))
    np.testing.assert_allclose(waypoint(env.state()),[9.13,3.11],atol=1e-6)
