"""Time full official policy calls on explicitly supplied observations.

JSON input rows contain suite, task_description, full_image, wrist_image and
state (8 floats). Image paths are relative to the observations JSON file.
Stable inference excludes loading, JIT, explicit graph preparation and warmup.
"""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import statistics
import time

from w2a4_vla.artifacts import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--observations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=("matrix", "packed", "cached"), default="packed")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--no-vision-graph", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    from w2a4_vla.evaluation.policy import load_policy, predict_observation
    import numpy as np
    import torch
    from PIL import Image
    source = Path(args.observations).resolve()
    rows = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("At least one real observation is required")
    observations = []
    for row in rows:
        obs = {name: np.asarray(Image.open(source.parent / row[name]).convert("RGB"))
               for name in ("full_image", "wrist_image")}
        obs["state"] = np.asarray(row["state"], dtype=np.float32)
        if obs["state"].shape != (8,) or not np.isfinite(obs["state"]).all():
            raise ValueError("Each observation must have eight finite proprioceptive values")
        observations.append((obs, row["suite"], row["task_description"]))
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty benchmark output directory")
    output.mkdir(parents=True, exist_ok=True)
    context, controller, _ = load_policy(args.assets, args.bundle, output, args.mode, not args.no_vision_graph)
    timings, actions = [], []
    try:
        with torch.inference_mode():
            with controller.preparing() if hasattr(controller, "preparing") else nullcontext():
                for observation in observations:
                    predict_observation(context, *observation)
            for observation in observations:
                predict_observation(context, *observation)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            for _ in range(args.repeats):
                for observation in observations:
                    torch.cuda.synchronize()
                    begin = time.perf_counter_ns()
                    action = predict_observation(context, *observation)
                    torch.cuda.synchronize()
                    timings.append((time.perf_counter_ns() - begin) / 1e6)
                    action = np.asarray(action)
                    if action.shape != (8, 7) or not np.isfinite(action).all():
                        raise ValueError("Prediction must be a finite 8x7 action chunk")
                    actions.append(action.tolist())
            report = {"observations_sha256": sha256(source), "mode": args.mode,
                "vision_graph": args.mode != "matrix" and not args.no_vision_graph,
                "scope": "official_preprocessing_and_action_prediction_without_environment_execution",
                "count": len(timings), "wall_ms": timings, "mean_ms": statistics.mean(timings),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "native_integer_gemm": False, "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(), "training_performed": False}
            if hasattr(controller, "stats"):
                report["controller"] = controller.stats()
            write_json(output / "summary.json", report)
            write_json(output / "actions.json", actions)
    finally:
        controller.close()

if __name__ == "__main__":
    main()
