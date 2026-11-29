"""Predict one 8x7 action chunk from a two-camera observation JSON.

The object contains suite, task_description, full_image, wrist_image and state
(eight values). Image paths are resolved relative to the JSON file.
"""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

from w2a4_vla.artifacts import write_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--observation", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=("matrix", "packed", "cached"), default="packed")
    parser.add_argument("--no-vision-graph", action="store_true")
    args = parser.parse_args()
    from w2a4_vla.evaluation.policy import load_policy, predict_observation
    import numpy as np
    import torch
    from PIL import Image
    source = Path(args.observation).resolve()
    row = json.loads(source.read_text(encoding="utf-8"))
    observation = {name: np.asarray(Image.open(source.parent / row[name]).convert("RGB"))
                   for name in ("full_image", "wrist_image")}
    observation["state"] = np.asarray(row["state"], dtype=np.float32)
    if observation["state"].shape != (8,) or not np.isfinite(observation["state"]).all():
        raise ValueError("state must contain eight finite proprioception values")
    context, controller, _ = load_policy(args.assets, args.bundle, None, args.mode, not args.no_vision_graph)
    try:
        with torch.inference_mode():
            if not args.no_vision_graph and hasattr(controller, "preparing"):
                with controller.preparing():
                    predict_observation(context, observation, row["suite"], row["task_description"])
            actions = np.asarray(predict_observation(context, observation, row["suite"], row["task_description"]))
        if actions.shape != (8, 7) or not np.isfinite(actions).all():
            raise ValueError("Expected a finite 8x7 action chunk")
        write_json(args.output, {"actions": actions.tolist(), "suite": row["suite"],
                                "observation_sha256": sha256(source), "mode": args.mode,
                                "vision_graph": args.mode != "matrix" and not args.no_vision_graph})
        print(json.dumps({"output": str(Path(args.output).resolve()), "shape": list(actions.shape)}))
    finally:
        controller.close()


if __name__ == "__main__":
    main()
