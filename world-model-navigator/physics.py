"""Ground-truth physics. This module is never called by the learned predictor."""
from dataclasses import dataclass
import math
import pymunk

WIDTH, HEIGHT = 10.0, 6.0
DT = 1 / 30
RADIUS = 0.18
MAX_ACCEL = 4.0
DAMPING = 0.8
RESTITUTION = 0.65

@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    w: float
    h: float

    def valid(self):
        return (self.w >= 0.2 and self.h >= 0.2 and self.x >= 0 and
                self.y >= 0 and self.x + self.w <= WIDTH and self.y + self.h <= HEIGHT)

    def overlaps_ball(self, x, y):
        dx = x - max(self.x, min(x, self.x + self.w))
        dy = y - max(self.y, min(y, self.y + self.h))
        return dx * dx + dy * dy < (RADIUS + 0.01) ** 2

class Environment:
    def __init__(self, position=(1.0, 3.0), goal=(9.0, 3.0), obstacles=()):
        self.space = pymunk.Space()
        self.space.gravity = (0, 0)
        self.space.damping = DAMPING
        self.collision = False
        self.space.on_collision(None, None, post_solve=self._on_collision)
        self.body = pymunk.Body(1, pymunk.moment_for_circle(1, 0, RADIUS))
        self.body.position = position
        self.ball = pymunk.Circle(self.body, RADIUS)
        self.ball.elasticity = RESTITUTION
        self.space.add(self.body, self.ball)
        static = self.space.static_body
        walls = [pymunk.Segment(static, a, b, 0) for a,b in [
            ((0,0),(WIDTH,0)), ((WIDTH,0),(WIDTH,HEIGHT)),
            ((WIDTH,HEIGHT),(0,HEIGHT)), ((0,HEIGHT),(0,0))]]
        for wall in walls:
            wall.elasticity = 1
        self.space.add(*walls)
        self.obstacles = []
        self.shapes = []
        self.goal = tuple(goal)
        self.goal_steps = 0
        self.set_obstacles(list(obstacles))

    def _on_collision(self, arbiter, space, data):
        self.collision = True

    def set_obstacles(self, obstacles):
        if len(obstacles) > 8 or any(not r.valid() or r.overlaps_ball(*self.body.position) for r in obstacles):
            raise ValueError("Invalid obstacle or obstacle overlaps ball")
        shapes = []
        for r in obstacles:
            shape = pymunk.Poly(self.space.static_body, [(r.x,r.y), (r.x+r.w,r.y),
                (r.x+r.w,r.y+r.h), (r.x,r.y+r.h)])
            shape.elasticity = 1
            shapes.append(shape)
        if self.shapes:
            self.space.remove(*self.shapes)
        if shapes:
            self.space.add(*shapes)
        self.shapes, self.obstacles = shapes, list(obstacles)

    def step(self, action):
        ax, ay = (float(action[0]), float(action[1]))
        if not math.isfinite(ax) or not math.isfinite(ay):
            raise ValueError("Action must be finite")
        norm = math.hypot(ax, ay)
        if norm > 1:
            ax, ay = ax / norm, ay / norm
        self.body.force = (ax * MAX_ACCEL, ay * MAX_ACCEL)
        self.collision = False
        self.space.step(DT)
        p, v = self.body.position, self.body.velocity
        inside = math.hypot(p.x-self.goal[0], p.y-self.goal[1]) < 0.36
        self.goal_steps = self.goal_steps + 1 if inside and v.length < 0.4 else 0
        return self.state()

    def state(self):
        return {"position": list(self.body.position), "velocity": list(self.body.velocity),
                "goal": list(self.goal), "obstacles": [vars(r) for r in self.obstacles],
                "success": self.goal_steps >= 9}
