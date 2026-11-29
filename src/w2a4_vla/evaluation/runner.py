"""Reproduce explicit LIBERO episodes with pinned official action processing."""
import argparse
import json
from pathlib import Path
import time
import math
from contextlib import nullcontext

from w2a4_vla.artifacts import sha256, write_json
from w2a4_vla.runtime.checks import LIBERO_SUITES, observation_normalization


def validate_plan(plan):
    if not isinstance(plan, list) or not plan:
        raise ValueError("An explicit nonempty episode plan is required")
    seen = set()
    for row in plan:
        key = (row.get("suite"), row.get("task_id"), row.get("initial_state_index"))
        if key[0] not in LIBERO_SUITES or any(type(v) is not int or v < 0 for v in key[1:]):
            raise ValueError("Invalid suite/task/initial state in episode plan")
        if key in seen:
            raise ValueError("Duplicate episode in evaluation plan")
        if type(row.get("max_steps")) is not int or row["max_steps"] < 1:
            raise ValueError("A positive max_steps is required for every episode")
        seen.add(key)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=("matrix", "packed", "cached"), default="packed")
    parser.add_argument("--no-vision-graph", action="store_true")
    parser.add_argument("--validate-only", action="store_true", help="Validate the plan without importing GPU/simulator dependencies")
    args = parser.parse_args()
    plan = validate_plan(json.loads(Path(args.plan).read_text(encoding="utf-8")))
    if args.validate_only:
        print(json.dumps({"episodes": len(plan), "plan_sha256": sha256(args.plan), "valid": True}))
        return
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty output directory so results cannot mix models or protocols")
    output.mkdir(parents=True, exist_ok=True)
    from .policy import load_policy
    context, controller, assets = load_policy(args.assets, args.bundle, output, args.mode, not args.no_vision_graph)
    import numpy as np
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from .episodes import compile_official_runtime, initial_state_digest, EpisodeLog, ActionTrace, TracedEnvironment
    cfg, model, head, proprio, processor, predict, metadata = context
    official, sources = compile_official_runtime(Path(assets["oft_repo"]), predict,
        {"get_libero_path": get_libero_path, "OffScreenRenderEnv": OffScreenRenderEnv}, np, torch)
    write_json(output / "protocol.json", {"plan": plan, "plan_sha256": sha256(args.plan),
        "artifact_manifest_sha256": sha256(Path(args.bundle) / "artifact_manifest.json"),
        "seed": 7, "wait_steps": 10, "action_chunk": [8, 7], "mode": args.mode,
        "vision_graph": args.mode != "matrix" and not args.no_vision_graph, "official_sources": sources})
    results = []
    try:
        for row in plan:
            suite, task_id, initial = row["suite"], row["task_id"], row["initial_state_index"]
            if official.TASK_MAX_STEPS[suite] != row["max_steps"]:
                raise ValueError("Episode step budget differs from the pinned official evaluator")
            cfg.task_suite_name, cfg.unnorm_key = observation_normalization(model.norm_stats, {"suite": suite})
            tasks = benchmark.get_benchmark_dict()[suite]()
            task, state = tasks.get_task(task_id), tasks.get_task_init_states(task_id)[initial]
            official.set_seed_everywhere(7)
            env, description = official.get_libero_env(task, cfg.model_family, resolution=256)
            start = time.perf_counter()
            try:
                folder = output / f"{suite}_task{task_id:02d}_initial{initial:02d}"
                folder.mkdir()
                with (folder / "episode.log").open("w", encoding="utf-8") as stream:
                    log = EpisodeLog(stream)
                    with ActionTrace(official, folder / "actions.jsonl", np) as trace:
                        with torch.inference_mode(), controller.preparing() if hasattr(controller, "preparing") else nullcontext():
                            success, frames = official.run_episode(cfg, TracedEnvironment(env, trace), description, model,
                                official.get_image_resize_size(cfg), processor=processor,
                                action_head=head, proprio_projector=proprio, noisy_action_projector=None,
                                initial_state=state, log_file=log)
                        if log.errors:
                            raise RuntimeError("; ".join(log.errors))
                        if (trace.wait_steps != 10 or not 1 <= trace.policy_steps <= row["max_steps"]
                                or len(frames) != trace.policy_steps
                                or trace.policy_calls != math.ceil(trace.policy_steps / 8)
                                or bool(success) != trace.last_done):
                            raise RuntimeError("Official episode violated action/step trace invariants")
                results.append({**row, "success": bool(success), "initial_state_sha256": initial_state_digest(state),
                                "seconds": time.perf_counter() - start, "policy_steps": len(frames)})
            finally:
                env.close()
            successes = sum(int(r["success"]) for r in results)
            write_json(output / "summary.json", {"complete": len(results) == len(plan), "requested": len(plan),
                "completed": len(results), "successes": successes,
                "success_fraction_among_completed": successes / len(results), "episodes": results})
    finally:
        controller.close()


if __name__ == "__main__":
    main()
