"""Import a City of the Eye top-down collision export into the marble simulator.

The importer deliberately accepts only explicit, validated 2D collision primitives.
A game-engine exporter must bake 3D collision geometry to the chosen X/Z ground
plane before writing this schema; visual meshes and camera images are not physics.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .marbles_env import CircleObstacle, MarbleMaze


@dataclass(frozen=True)
class RectObstacle:
    center: np.ndarray
    half_extents: np.ndarray
    obstacle_id: str = ""


@dataclass(frozen=True)
class CityScene:
    scene_id: str
    width: float
    height: float
    gravity: tuple[float, float]
    restitution: float
    spawn: tuple[float, float]
    circle_obstacles: tuple[dict[str, Any], ...]
    rectangles: tuple[dict[str, Any], ...]
    camera: dict[str, Any]
    source_revision: str
    units: str = "metres"

    @classmethod
    def load(cls, path: str | Path) -> "CityScene":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("schema_version") != 1:
            raise ValueError("City scene schema_version must be 1")
        if raw.get("units") != "metres":
            raise ValueError("City scene units must be explicitly converted to metres")
        world = raw.get("world", {})
        width, height = float(world.get("width", 0)), float(world.get("height", 0))
        if not all(math.isfinite(v) and v > 0 for v in (width, height)):
            raise ValueError("world width and height must be finite positive metres")
        gravity = tuple(float(v) for v in world.get("gravity", [0.0, -9.81]))
        if len(gravity) != 2 or not all(math.isfinite(v) for v in gravity):
            raise ValueError("gravity must contain two finite values")
        restitution = float(world.get("restitution", 0.85))
        if not math.isfinite(restitution) or not 0 <= restitution <= 1:
            raise ValueError("restitution must be in [0, 1]")
        spawn = tuple(float(v) for v in raw.get("spawn", [1.0, 1.0]))
        if len(spawn) != 2 or not all(math.isfinite(v) for v in spawn):
            raise ValueError("spawn must contain two finite values")
        if not (0 <= spawn[0] <= width and 0 <= spawn[1] <= height):
            raise ValueError("spawn must be inside world bounds")

        circles = tuple(raw.get("circle_obstacles", []))
        rectangles = tuple(raw.get("rectangles", []))
        seen: set[str] = set()
        for item in circles:
            oid = str(item.get("id", ""))
            center = item.get("center", [])
            radius = float(item.get("radius", 0))
            if not oid or oid in seen or len(center) != 2:
                raise ValueError("circle obstacles need unique IDs and 2D centers")
            seen.add(oid)
            if not all(math.isfinite(float(v)) for v in center) or not math.isfinite(radius) or radius <= 0:
                raise ValueError(f"invalid circle obstacle {oid}")
            if (float(center[0]) - radius < 0 or float(center[1]) - radius < 0 or
                float(center[0]) + radius > width or float(center[1]) + radius > height):
                raise ValueError(f"circle obstacle {oid} exceeds world bounds")
        for item in rectangles:
            oid = str(item.get("id", ""))
            center, half = item.get("center", []), item.get("half_extents", [])
            if not oid or oid in seen or len(center) != 2 or len(half) != 2:
                raise ValueError("rectangles need unique IDs, 2D centers and half_extents")
            seen.add(oid)
            vals = [float(v) for v in (*center, *half)]
            if not all(math.isfinite(v) for v in vals) or min(vals[2:]) <= 0:
                raise ValueError(f"invalid rectangle obstacle {oid}")
            if (vals[0] - vals[2] < 0 or vals[1] - vals[3] < 0 or
                vals[0] + vals[2] > width or vals[1] + vals[3] > height):
                raise ValueError(f"rectangle obstacle {oid} exceeds world bounds")
        camera = raw.get("camera", {})
        if camera and not isinstance(camera, dict):
            raise ValueError("camera metadata must be an object")
        return cls(
            scene_id=str(raw.get("scene_id", "city-of-the-eye")),
            width=width, height=height, gravity=gravity,
            restitution=restitution, spawn=spawn,
            circle_obstacles=circles, rectangles=rectangles,
            camera=camera, source_revision=str(raw.get("source_revision", "unversioned")),
        )


class CityMarbleMaze(MarbleMaze):
    """Marble simulator constrained by exported City of the Eye collision geometry."""

    def __init__(self, scene: CityScene, *, dt: float = 0.01, seed: int | None = None):
        self.scene = scene
        super().__init__(
            width=scene.width, height=scene.height, n_obstacles=0,
            gravity=scene.gravity, dt=dt, restitution=scene.restitution, seed=seed,
        )
        self.obstacles = [
            CircleObstacle(np.asarray(item["center"], dtype=np.float64), float(item["radius"]))
            for item in scene.circle_obstacles
        ]
        self.rectangles = [
            RectObstacle(np.asarray(item["center"], dtype=np.float64),
                         np.asarray(item["half_extents"], dtype=np.float64), str(item["id"]))
            for item in scene.rectangles
        ]
        self.marble.pos = np.asarray(scene.spawn, dtype=np.float64)
        self.marble.vel = np.zeros(2, dtype=np.float64)
        self._resolve_collisions(max_iters=8)

    def reset(self, pos=None, vel=None, n_obstacles=None, seed=None):
        if n_obstacles not in (None, 0):
            raise ValueError("CityMarbleMaze uses fixed exported geometry; n_obstacles is not supported")
        return super().reset(
            pos=np.asarray(self.scene.spawn if pos is None else pos, dtype=np.float64),
            vel=np.zeros(2, dtype=np.float64) if vel is None else vel,
            n_obstacles=0, seed=seed,
        )

    def _resolve_collisions(self, max_iters: int = 3) -> None:
        super()._resolve_collisions(max_iters=max_iters)
        marble = self.marble
        for _ in range(max_iters):
            for rect in getattr(self, "rectangles", []):
                low = rect.center - rect.half_extents
                high = rect.center + rect.half_extents
                closest = np.clip(marble.pos, low, high)
                delta = marble.pos - closest
                dist = float(np.linalg.norm(delta))
                if dist >= marble.radius:
                    continue
                if dist > 1e-9:
                    normal = delta / dist
                    penetration = marble.radius - dist
                else:
                    # Center is inside the rectangle: push through the nearest face.
                    gaps = np.array([
                        marble.pos[0] - low[0], high[0] - marble.pos[0],
                        marble.pos[1] - low[1], high[1] - marble.pos[1],
                    ])
                    face = int(np.argmin(gaps))
                    normals = (
                        np.array([-1.0, 0.0]), np.array([1.0, 0.0]),
                        np.array([0.0, -1.0]), np.array([0.0, 1.0]),
                    )
                    normal = normals[face]
                    penetration = marble.radius + float(gaps[face])
                marble.pos = marble.pos + normal * penetration
                normal_speed = float(np.dot(marble.vel, normal))
                if normal_speed < 0:
                    marble.vel -= (1.0 + self.restitution) * normal_speed * normal

    def get_full_observation(self):
        state = super().get_full_observation()
        state["scene_id"] = self.scene.scene_id
        state["rect_centers"] = np.stack([r.center for r in self.rectangles]) if self.rectangles else np.zeros((0, 2))
        state["rect_half_extents"] = np.stack([r.half_extents for r in self.rectangles]) if self.rectangles else np.zeros((0, 2))
        state["camera"] = dict(self.scene.camera)
        return state

    def max_penetration(self) -> float:
        penetration = super().max_penetration()
        for rect in getattr(self, "rectangles", []):
            low = rect.center - rect.half_extents
            high = rect.center + rect.half_extents
            closest = np.clip(self.marble.pos, low, high)
            delta = self.marble.pos - closest
            distance = float(np.linalg.norm(delta))
            if distance < self.marble.radius:
                penetration = max(penetration, self.marble.radius - distance)
        return penetration

    def nearest_geometry_context(self, max_items: int = 8) -> np.ndarray:
        """Return nearest colliders as [dx, dy, radius] triples, zero-padded."""
        if max_items <= 0:
            raise ValueError("max_items must be positive")
        items = []
        for obstacle in self.obstacles:
            delta = obstacle.center - self.marble.pos
            items.append((float(np.linalg.norm(delta)), delta, obstacle.radius))
        for rect in self.rectangles:
            delta = rect.center - self.marble.pos
            # Conservative bounding-circle radius for the model's context only.
            radius = float(np.linalg.norm(rect.half_extents))
            items.append((float(np.linalg.norm(delta)), delta, radius))
        items.sort(key=lambda item: item[0])
        context = np.zeros((max_items, 3), dtype=np.float32)
        for index, (_, delta, radius) in enumerate(items[:max_items]):
            context[index] = [delta[0], delta[1], radius]
        return context.reshape(-1)
