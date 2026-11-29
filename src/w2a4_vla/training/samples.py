"""Load prepared observations without TensorFlow or pickle."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def load_samples(directory, split="calibration"):
    """Return fresh OFT observation dictionaries and corresponding provenance.

    Images are already in the orientation expected by get_vla_action. Do not
    call get_libero_image on these arrays. get_vla_action mutates state, so use
    a fresh state.copy() when reusing an observation for another policy.
    """
    if split not in {"calibration", "validation"}:
        raise ValueError("split must be calibration or validation")
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    path = directory / manifest["samples_file"]
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != manifest["samples_sha256"]:
        raise ValueError("Prepared sample checksum mismatch")
    result = []
    with np.load(path, allow_pickle=False) as arrays:
        # Materialize each compressed array once, not once per sample.
        fields = {name: arrays[name] for name in arrays.files}
        for index, row in enumerate(manifest["selection"]):
            if row["split"] != split:
                continue
            observation = {"full_image": fields["full_image"][index].copy(),
                           "wrist_image": fields["wrist_image"][index].copy(),
                           "state": fields["state"][index].copy(),
                           "task_description": str(fields["task_description"][index])}
            result.append((observation, dict(row)))
    return result
