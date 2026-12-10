# Marble Physics Domain LLM: Architecture and Training Plan

Status: design and training specification. No language model has been trained, no base-model weights have been downloaded, and no training run or evaluation is claimed by this commit.

## 1. What the repository is today

The current project is a physics-learning pipeline, not a language model:
- `MarbleMaze` generates 2D simulated states and trajectories.
- `generate_dynamics` creates numeric transitions.
- `DynamicsPredictor` is a residual MLP that predicts the next numeric state.
- `pretrain` minimizes one-step transition MSE.
- `posttrain_agent` and `preference` rank/control candidate trajectories using physics gates.

Those numeric state transitions are valuable training signals, but they are not natural-language pretraining data. They cannot, by themselves, teach a decoder-only model general language, broad knowledge, or ordinary instruction following.

## 2. Target: a hybrid physics-specialist assistant

Build a domain LLM system, not a misleading relabeling of the MLP. Keep two independently evaluated models:

1. **Language model**: a small, openly licensed pretrained decoder-only base model, adapted with LoRA/QLoRA on curated marble-physics instruction data. It interprets requests, explains mechanics, proposes experiments, writes simulation configurations, and calls typed tools.
2. **Dynamics/world model**: the existing `DynamicsPredictor`, improved to consume actions and scene geometry and to predict multi-step distributions/uncertainty. It predicts physical state; it does not generate prose.

A deterministic tool layer connects them:
- `simulate`: execute a bounded simulation with explicit configuration.
- `predict`: call the dynamics model and return structured states.
- `evaluate`: run energy, penetration, jerk, stability and held-out prediction gates.
- `compare`: compare candidate trajectories with a fixed evaluation protocol.
- `explain`: turn measured tool results into a sourced natural-language explanation.

The LLM must never invent simulation results. Numeric claims about trajectories, collisions, energy, or stability must cite a tool result/run ID. If tools fail or data are missing, it must say so.

## 3. Base model selection and licensing

Use a compact base model that fits the intended hardware and whose license explicitly permits the intended use. Candidate families to evaluate include Qwen2.5-0.5B-Instruct, SmolLM2-360M-Instruct, or another permissively licensed small instruction model. This is a shortlist, not an automatic download or endorsement. Verify the exact model card, license, tokenizer license, provenance, revision, and weight format before selecting it.

Do not train a general-purpose LLM from random initialization using only marble trajectories. That would require a much larger, diverse text corpus and substantial compute, and would not produce a competent general assistant. Domain adaptation of an existing base model is the practical path.

Prefer safetensors. Pin model revisions and SHA-256 hashes. Do not load untrusted pickle checkpoints or enable arbitrary remote model code. Keep downloaded weights outside Git unless deliberately approved; publish adapter metadata and checksums, not large binary weights or credentials.

## 4. Training data design

Create a versioned, reproducible dataset pipeline with separate partitions:

### A. Domain instruction corpus
Curated and licensed material about:
- classical mechanics, rigid-body dynamics and collision response;
- numerical integration, stability, error propagation and conservation laws;
- geometry, vectors, coordinate frames and constraint systems;
- simulation design, testing, debugging and reproducibility;
- this repository's actual API, CLI, schemas and documented limitations.

Every source record carries source URL or local provenance, license, retrieval date, content hash, and transformation history. Do not scrape paywalled or license-restricted material. Keep generated examples clearly marked as synthetic.

### B. Simulator-grounded examples
Generate scenarios from the simulator and serialize them as structured JSONL records:
- scene configuration and geometry;
- initial state and action sequence;
- measured next states and trajectory;
- collision events and contact normals where available;
- energy, penetration, jerk and numerical diagnostics;
- simulator version, seed, timestep, integration method and units.

Create paired tasks such as:
- explain why a marble bounced from a wall;
- predict the effect of changing restitution;
- identify a collision or numerical-instability condition;
- propose an experiment to distinguish friction from damping;
- summarize measured energy drift from a particular run;
- generate a valid simulator configuration from a natural-language request.

Answers about outcomes must be generated from simulator outputs, not hand-authored guesses. Include counterexamples and "insufficient evidence" cases.

### C. Tool-use traces
Train the assistant to emit strict typed tool calls and then summarize returned JSON. Tool-call targets must be validated against JSON Schema. Never execute arbitrary Python, shell, filesystem, network, or hardware instructions emitted by the model.

### D. Preference data
Construct chosen/rejected answer pairs from objective checks:
- chosen answer matches the simulator result and units;
- rejected answer invents values, violates mechanics, misreads coordinates, or overstates certainty.
Use DPO/IPO only after a stable supervised fine-tune baseline. Physics gates are evaluation criteria; they are not a substitute for language-model validation.

## 5. Split discipline and leakage controls

Split by complete maze layouts, episode seeds and configuration families, not randomly by adjacent transitions. Keep held-out geometry families and parameter ranges to test generalization. Ensure no trajectory from a held-out episode appears in training, validation or preference data. Deduplicate source documents and generated prompts before splitting.

Maintain immutable dataset manifests with:
- dataset version and content hashes;
- source/license manifest;
- generator and simulator commit;
- seeds and parameter ranges;
- train/validation/test group IDs;
- tokenizer/base model ID and revision.

## 6. Training stages

1. **Baseline**: select and pin the base model; record unmodified baseline scores.
2. **SFT**: supervised LoRA/QLoRA instruction tuning on licensed domain text and simulator-grounded examples.
3. **Tool-use tuning**: teach typed `simulate`, `predict`, `evaluate`, and `compare` calls using validated traces.
4. **Preference tuning**: DPO/IPO on factuality, tool discipline, calibrated uncertainty and physics-grounded explanations.
5. **World-model upgrade**: separately train the numeric predictor with action inputs and obstacle/scene geometry. Use multi-step rollout losses and uncertainty calibration; compare against the simulator baseline.
6. **Integration**: local inference service orchestrates the LLM and deterministic tools. Keep the system usable offline after weights and dependencies are staged.
7. **Release**: publish model card, dataset card, licenses, hashes, exact training config, evaluation results, limitations and rollback path.

Suggested optional training stack: PyTorch, Transformers, PEFT, TRL, Accelerate and bitsandbytes where the platform supports it. Pin compatible versions in a separate optional dependency group; do not burden the core simulator install or silently install CUDA-specific wheels.

## 7. Evaluation gates

A release cannot be called trained/ready until it reports all of the following:

### Language and instruction quality
- held-out domain QA exactness / rubric score;
- instruction-following and schema-valid tool-call rate;
- hallucinated numeric-claim rate;
- abstention quality on unknown or unsupported questions;
- retrieval/source attribution accuracy;
- regression against the untouched base model.

### Physics grounding
- next-state one-step and multi-step errors by horizon;
- energy drift and collision plausibility on held-out geometries;
- maximum penetration and trajectory jerk;
- uncertainty calibration and out-of-distribution detection;
- tool result consistency: every numeric answer matches the referenced run.

### Operational quality
- peak RAM/VRAM, tokens/sec, first-token latency and context length;
- offline-only test after staging all required assets;
- deterministic dataset build and reproducible evaluation;
- checkpoint integrity and safetensors-only release artifact;
- no network/tool execution outside explicit allowlisted interfaces.

Do not claim a language model passes the existing 13 physics gates simply because its separate dynamics predictor does. Report LLM and world-model gates separately.

## 8. Suggested CLI target

These are proposed commands, not implemented commands:

```text
marble-llm data build --config configs/llm_data.yaml
marble-llm data validate --manifest data/manifest.json
marble-llm base inspect --model MODEL_ID --revision REVISION
marble-llm train sft --config configs/llm_sft.yaml
marble-llm train preference --config configs/llm_dpo.yaml
marble-llm evaluate --suite all --checkpoint checkpoints/adapter
marble-llm serve --model local-model --tools local
marble-llm export --format gguf --quantization Q4_K_M
```

The export step is optional and only valid after checking the base model license, tokenizer compatibility and conversion support. Keep the canonical training checkpoint in safetensors.

## 9. First milestone and compute expectations

Start with a small base model (roughly 0.3B–1B parameters) and a small LoRA adapter. Run a short pilot to validate data quality and tool correctness before scaling. Actual memory and runtime depend on model, sequence length, quantization, batch size and accelerator; measure them on the target machine instead of promising a fixed hardware requirement.

The current repository's synthetic simulator data is suitable for the world-model track. It is not a substitute for the licensed natural-language corpus required by the LLM track. No base-model weights, language dataset, training artifacts or hardware capacity are assumed to exist.

## 10. Security and checkpoint handling

The existing `src/marbles_model.py` loader calls `torch.load(..., weights_only=False)`. Treat existing checkpoints as trusted local artifacts only; do not load user-supplied or downloaded checkpoints through that path. Before introducing language-model checkpoints, use safetensors and validate metadata/configuration. Do not use pickle for new dataset interchange: replace or supplement the current pickle trajectory container with schema-validated JSONL/NPZ/Parquet data and explicit array bounds. Keep training-data parsing non-executable.

## Definition of done

- A selected, license-verified base model is pinned by immutable revision and hash.
- A provenance-complete domain dataset is built and split without episode/layout leakage.
- SFT and preference training scripts run and save reproducible adapter checkpoints.
- The LLM calls only typed, bounded local simulation tools.
- The separate world model improves or documents its measured limitations on held-out physics tests.
- All language, physics and operational gates are reported with exact run IDs and artifacts.
- A local offline inference workflow is documented and exercised.
- No claim of training, model quality, or release readiness is made without recorded runs.
