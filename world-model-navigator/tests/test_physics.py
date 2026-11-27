import math
import pytest
from physics import Environment, Rect, WIDTH, RADIUS

def test_determinism():
    a, b = Environment(), Environment()
    for i in range(100):
        assert a.step((0.4, -0.2)) == b.step((0.4, -0.2))

def test_acceleration_and_bounded_action():
    a, b = Environment(), Environment()
    a.step((1, 0))
    b.step((100, 0))
    assert a.state() == b.state()
    assert a.body.velocity.x > 0

def test_wall_rebound():
    e = Environment(position=(WIDTH-RADIUS-0.1, 3))
    e.body.velocity = (3, 0)
    for _ in range(10): e.step((0, 0))
    assert e.body.velocity.x < 0
    assert e.body.position.x < WIDTH

def test_obstacle_collision_is_recorded():
    e = Environment(position=(3.5, 3), obstacles=[Rect(4, 2, 1, 2)])
    e.body.velocity = (3, 0)
    contacts = []
    for _ in range(12):
        e.step((0, 0))
        contacts.append(e.collision)
    assert any(contacts)
    assert e.body.velocity.x < 0
    assert e.body.position.x < 4

def test_safe_edit_is_atomic():
    e = Environment(obstacles=[Rect(4, 2, 1, 1)])
    with pytest.raises(ValueError):
        e.set_obstacles([Rect(0.9, 2.9, 1, 1)])
    assert len(e.obstacles) == 1 and e.obstacles[0].x == 4

def test_goal_requires_time_and_low_speed():
    e = Environment(position=(1, 3), goal=(1, 3))
    for _ in range(8): assert not e.step((0,0))["success"]
    assert e.step((0,0))["success"]
    e.body.velocity = (2,0)
    assert not e.step((0,0))["success"]
