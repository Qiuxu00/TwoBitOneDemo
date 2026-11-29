# Evaluation and inference

Install the [runtime dependencies](install.md) and [prepare the checkpoint](checkpoints.md) first. Commands below use `BUNDLE` for the extracted model directory and `local/assets.json` for the generated runtime configuration.

## One observation to an action chunk

Supply a JSON object with two RGB image paths, a task instruction, the LIBERO suite, and the eight proprioceptive values used by OFT:

```json
{
  "suite": "libero_spatial",
  "task_description": "the task instruction from the environment",
  "full_image": "images/front.png",
  "wrist_image": "images/wrist.png",
  "state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
}
```

This illustrates the input schema; replace the instruction, images, and state with one real observation. Image paths are relative to the JSON file. The images must have the same orientation as the official OFT policy input; `state` contains end-effector position (3), axis-angle orientation (3), and gripper positions (2). Task statistics are selected by the supplied suite.

```bash
python scripts/infer.py --assets local/assets.json --bundle "$BUNDLE" \
  --observation observation.json --output outputs/actions.json
```

The policy produces an eight-action chunk with seven values per action. The output is for inspection or use by a compatible controller. LIBERO evaluation uses the official gripper postprocessing and action-chunk execution.

If the original sample archive is available, extract a real development observation with its provenance:

```bash
python scripts/prepare_observation.py --samples data/samples/samples.npz \
  --manifest data/samples/manifest.json --output local/observation.json
```

Use `local/observation.json` as the inference input. This command checks the archive's SHA256 and exports one development row with its two images.

## The 600-episode paper protocol

The checked-in [evaluation plan](../configs/evaluation_plan_600.json) specifies four suites, ten tasks per suite, and 15 initial states per task. Each episode's initial-state index and step limit are explicit. The evaluator records the plan hash, model-manifest hash, source definitions, actions, and episode outcomes.

Check the plan without loading a model or simulator:

```bash
python scripts/evaluate.py --assets local/assets.json --bundle "$BUNDLE" \
  --plan configs/evaluation_plan_600.json --output outputs/libero1280 \
  --validate-only
```

Run the complete evaluation:

```bash
export MUJOCO_GL=egl
python scripts/evaluate.py --assets local/assets.json --bundle "$BUNDLE" \
  --plan configs/evaluation_plan_600.json --output outputs/libero1280
```

Use an empty output directory for each run. `summary.json` is updated after every episode and reports completion separately from success among the episodes completed so far. The final paper metric uses all 600 episodes. `protocol.json` fixes seed 7, ten settling steps, action-chunk shape, runtime mode, and the model identity.

For an installation check, save one episode from the plan to a separate JSON file and use it with `--plan`. Keep its results separate from the full 600-episode result.

## Runtime benchmark

Store a list of real observations in `observations.json`, using the same fields as the single-observation example. Then run:

```bash
python scripts/benchmark.py --assets local/assets.json --bundle "$BUNDLE" \
  --observations observations.json --output outputs/latency-packed \
  --mode packed --repeats 2
```

The benchmark measures complete official preprocessing and action prediction after model loading, kernel compilation, graph preparation, and warmup. It records mean latency, individual timings, peak allocated and reserved CUDA memory, GPU model, and PyTorch version. Environment execution is outside the timed scope.

| Mode | Weight path | Purpose |
|---|---|---|
| `packed` | Packed W2 plus a reused reconstruction workspace and fused A4 | Default compact inference |
| `matrix` | Reference weight reconstruction and A4 operations, without vision graphs | Numerical reference |
| `cached` | BF16 matrices reconstructed once and kept resident | Speed/memory comparison |

Vision CUDA graphs are enabled by default for `packed` and `cached`; use `--no-vision-graph` to measure those paths without them. The `matrix` reference runs without vision graphs. Use identical observations and separate output directories when comparing modes, and retain the effective graph setting with each result. The [paper's runtime results](results.md#runtime-ablation) were measured on an RTX 3090; the benchmark reports the values measured on the current machine.
