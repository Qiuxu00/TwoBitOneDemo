"""Extract one real validation observation from the project's samples.npz format."""
import argparse
import json
from pathlib import Path
from w2a4_vla.artifacts import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="Dataset manifest containing samples_sha256")
    parser.add_argument("--index", type=int, help="Validation observation index; default is first validation row")
    parser.add_argument("--output", type=Path, required=True, help="Observation JSON; two PNG files are written beside it")
    args = parser.parse_args()
    import numpy as np
    from PIL import Image
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    digest = sha256(args.samples)
    if digest != manifest.get("samples_sha256"):
        raise ValueError("Dataset bytes differ from their provenance manifest")
    with np.load(args.samples, allow_pickle=False) as samples:
        selected = np.flatnonzero(samples["split"] == "validation")
        if not len(selected):
            raise ValueError("Dataset has no validation observations")
        index = int(selected[0]) if args.index is None else args.index
        if index not in selected:
            raise ValueError("The selected row must belong to the validation split")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        value = {"suite": str(samples["suite"][index]), "task_description": str(samples["task_description"][index]),
                 "state": samples["state"][index].tolist(), "source_index": index,
                 "samples_sha256": digest, "split": "validation"}
        for name in ("full_image", "wrist_image"):
            target = args.output.with_name(args.output.stem + "_" + name + ".png")
            pixels = samples[name][index]
            if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[-1] != 3:
                raise ValueError("Expected uint8 RGB observation images")
            Image.fromarray(pixels).save(target)
            value[name] = target.name
        write_json(args.output, value)
    print(json.dumps({"output": str(args.output), "source_index": index, "suite": value["suite"]}))


if __name__ == "__main__":
    main()
