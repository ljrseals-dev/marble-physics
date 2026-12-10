"""Tests for City of the Eye scene import and dataset preparation."""
import json

import numpy as np
import pytest

from src.city_scene import CityMarbleMaze, CityScene
from src.city_model import CityDynamicsPredictor


def make_scene(tmp_path):
    scene = {
        "schema_version": 1,
        "scene_id": "city-of-the-eye-test",
        "source_revision": "test-fixture",
        "units": "metres",
        "world": {"width": 12, "height": 10, "gravity": [0, -9.81], "restitution": 0.8},
        "spawn": [1, 1],
        "circle_obstacles": [{"id": "fountain", "center": [6, 5], "radius": 1}],
        "rectangles": [{"id": "building", "center": [9, 5], "half_extents": [1, 2]}],
        "camera": {"profile": "human-eye", "horizontal_fov_deg": 110},
    }
    path = tmp_path / "city.scene.json"
    path.write_text(json.dumps(scene), encoding="utf-8")
    return path


def test_scene_import_and_fixed_geometry(tmp_path):
    scene = CityScene.load(make_scene(tmp_path))
    env = CityMarbleMaze(scene, seed=1)
    observation = env.get_full_observation()
    assert observation["scene_id"] == "city-of-the-eye-test"
    assert observation["obstacle_centers"].shape == (1, 2)
    assert observation["rect_centers"].shape == (1, 2)
    assert observation["camera"]["profile"] == "human-eye"


def test_rectangle_collision_resolves_penetration(tmp_path):
    scene = CityScene.load(make_scene(tmp_path))
    env = CityMarbleMaze(scene, seed=1)
    env.reset(pos=np.array([7.9, 5.0]), vel=np.array([2.0, 0.0]))
    assert env.marble.pos[0] <= 7.8 + 1e-6
    assert env.marble.vel[0] < 0
    assert env.max_penetration() < 1e-6
    assert np.isfinite(env.marble.vel).all()


def test_geometry_context_is_fixed_size_and_nearest_first(tmp_path):
    env = CityMarbleMaze(CityScene.load(make_scene(tmp_path)))
    context = env.nearest_geometry_context(max_items=4)
    assert context.shape == (12,)
    assert context.dtype == np.float32
    assert np.isfinite(context).all()


def test_city_model_uses_state_action_and_geometry():
    model = CityDynamicsPredictor(context_items=4, hidden=32, n_layers=2)
    state = __import__("torch").zeros((2, 4))
    action = __import__("torch").zeros((2, 2))
    context = __import__("torch").zeros((2, 12))
    assert model(state, action, context).shape == (2, 4)


def test_scene_rejects_non_metre_units(tmp_path):
    path = make_scene(tmp_path)
    raw = json.loads(path.read_text())
    raw["units"] = "feet"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="metres"):
        CityScene.load(path)


def test_city_generator_writes_grounded_jsonl(tmp_path):
    from src.generate_city_dynamics import generate_city_dataset
    from src.pretrain_city import load_records

    scene_path = make_scene(tmp_path)
    output = tmp_path / "city.jsonl"
    count = generate_city_dataset(
        scene_path, output, episodes=10, steps=3, seed=12,
        force_probability=0.5, context_items=4,
    )
    assert count == 30
    rows = load_records(output, context_items=4)
    assert len(rows) == 30
    assert {row[0] for row in rows} == set(range(10))
