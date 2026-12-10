# Verified City of the Eye source-repository audit

**Source repository:** https://github.com/ljrseals-dev/The-City-of-the-Eye  
**Inspected ref:** `main`  
**Inspected tree revision:** `cd0ea7680af75ad1c0056d6f098e9d9de15545ac`

## What is present

- Narrative source of truth: `narrative/WORLD_BIBLE.md`, plot cards, roles and enemy cards.
- Six world modules and seven parallax layers: `parallax/MODULES.md`, `parallax/LAYERS.md`, `parallax/SEQUENCING.md`.
- Concept-art inventory and engine integration notes.
- C++20 system header stubs for reciprocal damage, algebraic embedding, scriptural resonance, Sphinx music and Porch Circuit.
- A minimal compile smoke executable.

## Training-relevant findings

The design establishes six named regions/modules: Outer Circuit Gate, Solomon's Porch, Embedded Kernel Fields, Optical Canal / Brain-House Approach, Interer Architect District and Fracture Zone. The world bible and plot cards also establish the reciprocal host/player damage model, optical recursion, algebraic structures and the Throne/Interer hierarchy.

## Geometry/export gap

The inspected repository tree contains no authored level-coordinate export, collision mesh, terrain file, navigation graph or scene JSON with metric dimensions. The CMake target is an interface library plus a header-compilation smoke executable; the README describes engine integration and the first playable module as future work.

Therefore the current `marble-physics` City importer and trainer are implementation-ready scaffolding, but **no authentic City scene dataset can yet be generated and no City-specific training run is claimed**. The illustrative scene template must not be used as if it were source-game geometry.

## Required next source artifact

Add a versioned, deterministic scene export from the game project. At minimum it must declare coordinate system and units, scene/module ID and revision, world bounds, gravity, spawn, and actual collider geometry with stable IDs. For geometry beyond circles and axis-aligned rectangles, extend the importer to preserve the source representation rather than silently approximating it. Then generate episode-grouped trajectories from that export, record its revision and dataset hash, train, and evaluate on held-out episodes.

Camera/parallax metadata can be carried as context, but this numeric dynamics model does not learn visual perception from concept art or parallax descriptions.
