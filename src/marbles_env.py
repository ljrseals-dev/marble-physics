"""
2D Marble Maze Simulator.

Lightweight rigid-body physics using NumPy Euler integration and elastic
collision resolution. Designed for high-throughput synthetic dynamics
generation in the spirit of GeoPT's dynamics-lifted pre-training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class CircleObstacle:
    center: np.ndarray
    radius: float

    def contains(self, point: np.ndarray) -> bool:
        return float(np.linalg.norm(point - self.center)) < self.radius


@dataclass
class Marble:
    pos: np.ndarray
    vel: np.ndarray
    radius: float = 0.2
    mass: float = 1.0


class MarbleMaze:
    """
    2D marble maze with circular obstacles, gravity, walls, and optional
    external force (action).

    State is continuous; collisions are resolved with elastic impulses
    against static obstacles and domain walls.
    """

    def __init__(
        self,
        width: float = 10.0,
        height: float = 10.0,
        n_obstacles: int = 15,
        gravity: Tuple[float, float] = (0.0, -9.81),
        dt: float = 0.01,
        restitution: float = 0.85,
        seed: Optional[int] = None,
    ):
        self.width = float(width)
        self.height = float(height)
        self.dt = float(dt)
        self.restitution = float(restitution)
        self.gravity = np.asarray(gravity, dtype=np.float64)
        self.rng = np.random.default_rng(seed)

        self.obstacles: List[CircleObstacle] = self._generate_obstacles(n_obstacles)
        self.marble = Marble(
            pos=np.array([1.0, 1.0], dtype=np.float64),
            vel=np.zeros(2, dtype=np.float64),
            radius=0.2,
            mass=1.0,
        )
        self.t = 0.0
        self._target: Optional[np.ndarray] = None

    def _generate_obstacles(self, n: int) -> List[CircleObstacle]:
        obs: List[CircleObstacle] = []
        margin = 0.8
        for _ in range(n):
            r = float(self.rng.uniform(0.25, 0.7))
            c = self.rng.uniform(
                [margin + r, margin + r],
                [self.width - margin - r, self.height - margin - r],
            )
            obs.append(CircleObstacle(center=c.astype(np.float64), radius=r))
        return obs

    def reset(
        self,
        pos: Optional[np.ndarray] = None,
        vel: Optional[np.ndarray] = None,
        n_obstacles: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if n_obstacles is not None:
            self.obstacles = self._generate_obstacles(n_obstacles)

        if pos is None:
            pos = self.rng.uniform([0.5, 0.5], [self.width - 0.5, self.height - 0.5])
        if vel is None:
            vel = (self.rng.random(2) - 0.5) * 5.0

        self.marble.pos = np.asarray(pos, dtype=np.float64).copy()
        self.marble.vel = np.asarray(vel, dtype=np.float64).copy()
        self.t = 0.0
        # Ensure marble does not start inside an obstacle
        self._resolve_collisions(max_iters=5)
        return self.get_state()

    def set_target(self, target: np.ndarray) -> None:
        self._target = np.asarray(target, dtype=np.float64)

    def step(self, action: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Advance physics by one timestep. Optional action is a force vector."""
        m = self.marble
        if action is not None:
            force = np.asarray(action, dtype=np.float64)
            m.vel = m.vel + (force / m.mass) * self.dt

        m.vel = m.vel + self.gravity * self.dt
        m.pos = m.pos + m.vel * self.dt
        self._resolve_collisions()
        self.t += self.dt
        return self.get_state()

    def _resolve_collisions(self, max_iters: int = 3) -> None:
        m = self.marble
        for _ in range(max_iters):
            # Walls
            for i, (low, high) in enumerate([(0.0, self.width), (0.0, self.height)]):
                if m.pos[i] - m.radius < low:
                    m.pos[i] = low + m.radius
                    if m.vel[i] < 0:
                        m.vel[i] = -m.vel[i] * self.restitution
                elif m.pos[i] + m.radius > high:
                    m.pos[i] = high - m.radius
                    if m.vel[i] > 0:
                        m.vel[i] = -m.vel[i] * self.restitution

            # Circular obstacles
            for obs in self.obstacles:
                delta = m.pos - obs.center
                dist = float(np.linalg.norm(delta))
                min_dist = m.radius + obs.radius
                if dist < 1e-8:
                    # Degenerate: push along random unit vector
                    n = self.rng.normal(size=2)
                    n = n / (np.linalg.norm(n) + 1e-8)
                    dist = 1e-8
                else:
                    n = delta / dist
                penetration = min_dist - dist
                if penetration > 0:
                    m.pos = m.pos + n * penetration
                    # Elastic impulse against static obstacle
                    v_n = float(np.dot(m.vel, n))
                    if v_n < 0:
                        m.vel = m.vel - (1.0 + self.restitution) * v_n * n

    def get_state(self) -> Dict[str, Any]:
        return {
            "pos": self.marble.pos.copy(),
            "vel": self.marble.vel.copy(),
            "t": self.t,
            "radius": self.marble.radius,
        }

    def get_full_observation(self) -> Dict[str, Any]:
        """State + geometry for model input."""
        state = self.get_state()
        centers = np.stack([o.center for o in self.obstacles]) if self.obstacles else np.zeros((0, 2))
        radii = np.array([o.radius for o in self.obstacles]) if self.obstacles else np.zeros(0)
        state["obstacle_centers"] = centers
        state["obstacle_radii"] = radii
        state["width"] = self.width
        state["height"] = self.height
        if self._target is not None:
            state["target"] = self._target.copy()
        return state

    def kinetic_energy(self) -> float:
        v = self.marble.vel
        return 0.5 * self.marble.mass * float(np.dot(v, v))

    def potential_energy(self) -> float:
        # Reference potential zero at y=0
        return self.marble.mass * abs(self.gravity[1]) * float(self.marble.pos[1])

    def total_energy(self) -> float:
        return self.kinetic_energy() + self.potential_energy()

    def max_penetration(self) -> float:
        """Largest penetration depth into any obstacle (should be ~0 after resolve)."""
        m = self.marble
        max_pen = 0.0
        for obs in self.obstacles:
            dist = float(np.linalg.norm(m.pos - obs.center))
            pen = (m.radius + obs.radius) - dist
            if pen > max_pen:
                max_pen = pen
        # Walls
        max_pen = max(max_pen, max(0.0, m.radius - m.pos[0]))
        max_pen = max(max_pen, max(0.0, m.pos[0] + m.radius - self.width))
        max_pen = max(max_pen, max(0.0, m.radius - m.pos[1]))
        max_pen = max(max_pen, max(0.0, m.pos[1] + m.radius - self.height))
        return max_pen

    def distance_to_target(self) -> float:
        if self._target is None:
            return float("inf")
        return float(np.linalg.norm(self.marble.pos - self._target))


def state_to_vector(state: Dict[str, Any]) -> np.ndarray:
    """Flatten pos + vel into a 4-D vector."""
    return np.concatenate([state["pos"], state["vel"]]).astype(np.float32)
