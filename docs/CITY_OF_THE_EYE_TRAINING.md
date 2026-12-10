# Training the marbles in City of the Eye

## What this integration means

The marble world model is conditioned on a City of the Eye scene export. The training pipeline uses the city's collision geometry and authored spawn point rather than generating random maze obstacles. It learns a numeric next-state predictor for that scene; it is not an LLM and it does not learn from screenshots in this milestone.

The scene is represented in a 2D ground-plane coordinate system (X/Z from a 3D engine, exported as X/Y here). This first adapter supports:
- world bounds and gravity;
- circular static colliders;
- axis-aligned rectangular building/structure footprints;
- marble spawn position;
- optional human-eye camera metadata for provenance and future visibility-aware perception.

A game-engine exporter must bake the playable collision/navmesh geometry into these primitives and explicitly convert world units to metres. Decorative meshes, occlusion, stairs, slopes, ramps, moving platforms, dynamic actors, and arbitrary polygon/mesh colliders are not silently approximated. Those require additional collider types before they are valid training inputs.

## Scene export contract

Start from [the scene template](../examples/city_of_the_eye_scene.template.json). Replace all example geometry and the placeholder source revision with actual City of the Eye collision data. Do not train against the example geometry and call it the real city.

Important fields:
- `scene_id`: stable scene/map identifier.
- `source_revision`: game commit or scene asset revision.
- `units`: must be `metres`; convert engine units before export.
- `world`: width, height, gravity and restitution.
- `spawn`: playable marble spawn in the exported ground plane.
- `circle_obstacles`: unique ID, center and radius.
- `rectangles`: unique ID, center and half extents.
- `camera`: optional metadata from the human-eye camera rig. Metadata only; no rendered pixels are consumed by this numeric trainer.

## Reproducible pipeline

Install the core project and the optional safe-checkpoint dependency:

```bash
python -m pip install -e '.[city-training]'
```

Validate the scene by importing it through the Python API:

```python
from src.city_scene import CityScene, CityMarbleMaze

scene = CityScene.load("city_of_the_eye.scene.json")
env = CityMarbleMaze(scene, seed=42)
print(env.get_full_observation())
```

Generate deterministic simulator-grounded training transitions:

```bash
marble-city-generate \
  --scene city_of_the_eye.scene.json \
  --out data/city_of_the_eye.jsonl \
  --episodes 1000 --steps 200 --seed 42
```

Train the scene-conditioned numeric world model:

```bash
marble-city-pretrain \
  --data data/city_of_the_eye.jsonl \
  --out checkpoints/city-of-the-eye \
  --epochs 30 --device cpu
```

The trainer writes `model.safetensors` and `training_manifest.json`; it does not write a pickle checkpoint. Train/validation/test partitions are grouped by complete episode ID (modulo 10), so adjacent transitions from one rollout cannot leak across partitions.

## What the model learns

Inputs are:
- current marble position and velocity;
- applied 2D force action;
- the eight nearest static colliders, represented as relative X/Y offsets and conservative bounding radii.

Output is the next position and velocity. The deterministic simulator remains the source of truth for collision response and evaluation. The learned model is a surrogate for prediction, not the authority for game physics.

The training manifest explicitly records that the current test partition holds out episode seeds within one scene, not unseen city geometry. Generalization to another district/map requires a multi-scene dataset and splits grouped by scene revision/layout, not only episode ID.

## Relation to the Human-Eye camera

Camera metadata is attached to generated records so the exact game camera profile and scene revision are traceable. This does not mean the world model sees the camera image or models visual perception. A later multimodal stage can pair synchronized camera frames/depth/segmentation with simulator states and gaze/FOV metadata, provided the game project exports those records with timestamps and consent/licensing provenance.

The intended future interaction is:
1. the camera/scene adapter supplies a timestamped view and calibration;
2. perception extracts visible geometry with confidence and occlusion information;
3. the physics tool compares visible geometry with the authoritative collision scene;
4. the simulator runs a bounded experiment;
5. the language model explains measured results and cites the simulation run.

Never infer hidden collision geometry from an image as if it were ground truth.

## Current boundaries

- No actual City of the Eye game scene export was found in the connected game-engine documentation repository during this implementation.
- The template is illustrative only. No actual city geometry has been imported.
- No City dataset has been generated and no training run has been executed.
- This milestone trains the numeric world model only. The LLM SFT/LoRA stage still needs a verified base model and licensed language corpus.
- The current simulator uses a simplified 2D Euler integrator. Slopes, full 3D dynamics, frictional contact, moving colliders and mesh collision are future physics work, not silently supported features.
