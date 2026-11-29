"""Portable checkpoint manifests, integrity checks and explicit downloads.

This module uses only Python's standard library. Manifests are trusted inputs:
hashes establish byte identity, not authorship. No checkpoint pickle is loaded.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from urllib.parse import urlsplit
from urllib.request import urlopen


FORMAT = "w2a4-vla-packed"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     delete=False, suffix=".tmp") as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def safe_path(root, relative):
    if not isinstance(relative, str) or not relative or "\\" in relative or ":" in relative:
        raise ValueError("Manifest paths must be nonempty portable relative POSIX paths")
    pure = PurePosixPath(relative)
    if pure.is_absolute() or any(x in (".", "..", "") for x in relative.split("/")):
        raise ValueError(f"Unsafe manifest path: {relative!r}")
    root = Path(root).resolve()
    target = root.joinpath(*pure.parts).resolve()
    if not target.is_relative_to(root):
        raise ValueError("Manifest path escapes the checkpoint directory")
    return target


def load_manifest(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("schema_version") != 1 or value.get("format") != FORMAT:
        raise ValueError("Unsupported artifact manifest schema or format")
    if not isinstance(value.get("model_id"), str) or not value["model_id"]:
        raise ValueError("A model_id is required")
    if not isinstance(value.get("files"), list) or not value["files"]:
        raise ValueError("Manifest has no files; this model has not been exported/published")
    seen = set()
    for entry in value["files"]:
        name = entry.get("path")
        safe_path(Path(path).parent, name)
        if name.casefold() in seen:
            raise ValueError(f"Duplicate manifest path: {name}")
        seen.add(name.casefold())
        if not re.fullmatch(r"[0-9a-f]{64}", entry.get("sha256", "")):
            raise ValueError(f"Invalid SHA256: {name}")
        if type(entry.get("size_bytes")) is not int or entry["size_bytes"] < 0:
            raise ValueError(f"Invalid file length: {name}")
        url = entry.get("url")
        if url is not None:
            parsed = urlsplit(url)
            if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
                raise ValueError("Artifact URLs must use HTTPS without embedded credentials")
    return value


def verify_file(path, entry):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing artifact: {entry['path']}")
    if path.stat().st_size != entry["size_bytes"]:
        raise ValueError(f"Artifact length mismatch: {entry['path']}")
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"Artifact SHA256 mismatch: {entry['path']}")


def verify(manifest, root):
    manifest = load_manifest(manifest)
    for entry in manifest["files"]:
        verify_file(safe_path(root, entry["path"]), entry)
    return {"model_id": manifest["model_id"], "verified_files": len(manifest["files"]),
            "verified_bytes": sum(e["size_bytes"] for e in manifest["files"]), "passed": True}


def download(manifest_path, destination, source_directory=None):
    """Download published HTTPS files, or register/copy a verified local bundle.

    An unpublished manifest has no implicit remote fallback. Existing valid
    files are reused; invalid files are atomically replaced after verification.
    """
    manifest = load_manifest(manifest_path)
    if source_directory is None and any(not e.get("url") for e in manifest["files"]):
        raise ValueError("Weights are not hosted: provide --source-directory for the local bundle")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for entry in manifest["files"]:
        target = safe_path(destination, entry["path"])
        if target.is_file():
            try:
                verify_file(target, entry)
                continue
            except ValueError:
                pass
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False, suffix=".partial") as stream:
            partial = Path(stream.name)
        try:
            if source_directory is not None:
                source = safe_path(source_directory, entry["path"])
                verify_file(source, entry)
                shutil.copyfile(source, partial)
            else:
                with urlopen(entry["url"], timeout=60) as response, partial.open("wb") as stream:
                    if urlsplit(response.geturl()).scheme != "https":
                        raise ValueError("Refused non-HTTPS artifact redirect")
                    count = 0
                    while chunk := response.read(8 * 1024 * 1024):
                        count += len(chunk)
                        if count > entry["size_bytes"]:
                            raise ValueError("Download exceeds declared artifact length")
                        stream.write(chunk)
            verify_file(partial, entry)
            os.replace(partial, target)
        finally:
            partial.unlink(missing_ok=True)
    write_json(destination / "artifact_manifest.json", manifest)
    return verify(destination / "artifact_manifest.json", destination)


def export_checkpoint(source, output, model_id, shared=None, checkpoint=None, template=None):
    """Export exactly 32 completed packed blocks, optionally shared/auxiliary data.

    Original experiment reports may contain private paths, so only packed bytes
    and sanitized completion markers enter a release. The returned manifest has
    no URLs until an owner publishes the files and supplies actual HTTPS URLs.
    """
    source, output = Path(source).resolve(), Path(output).resolve()
    if template is not None and (shared is not None or checkpoint is not None):
        raise ValueError("Use either --template or explicit --shared/--checkpoint")
    if source == output or source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError("Export destination must be separate from the source tree")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Export destination must be empty")
    inputs = []
    for index in range(32):
        path = source / "blocks" / f"{index:02d}" / "packed.pt"
        marker = json.loads(path.with_name("complete.json").read_text(encoding="utf-8"))
        if not path.is_file() or sha256(path) != marker.get("packed_sha256"):
            raise ValueError(f"Block {index} is absent or differs from its completed export")
        inputs.append((path, f"blocks/{index:02d}/packed.pt", "packed_block"))
    if shared is not None:
        inputs.append((Path(shared), "shared_unquantized.pt", "shared_unquantized"))
    if checkpoint is not None:
        required = ("config.json", "dataset_statistics.json", "preprocessor_config.json",
                    "processor_config.json", "tokenizer_config.json", "tokenizer.json",
                    "tokenizer.model", "special_tokens_map.json", "model.safetensors.index.json",
                    "download_manifest.json")
        for name in required:
            inputs.append((Path(checkpoint) / name, "checkpoint/" + name, "upstream_auxiliary"))
        for name in ("added_tokens.json", "generation_config.json"):
            if (Path(checkpoint) / name).is_file():
                inputs.append((Path(checkpoint) / name, "checkpoint/" + name, "upstream_auxiliary"))
    for path, _, _ in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    if template is not None:
        template = Path(template).resolve()
        verify(template / "artifact_manifest.json", template)
        template_manifest = load_manifest(template / "artifact_manifest.json")
        reusable = [entry for entry in template_manifest["files"]
                    if entry["path"] == "shared_unquantized.pt"
                    or entry["path"].startswith(("checkpoint/", "licenses/"))]
        required = {"shared_unquantized.pt", "checkpoint/download_manifest.json", "checkpoint/config.json",
                    "checkpoint/dataset_statistics.json", "checkpoint/model.safetensors.index.json",
                    "checkpoint/tokenizer.json", "checkpoint/tokenizer.model", "checkpoint/tokenizer_config.json",
                    "checkpoint/preprocessor_config.json", "checkpoint/processor_config.json",
                    "checkpoint/special_tokens_map.json"}
        if not required.issubset({entry["path"] for entry in reusable}):
            raise ValueError("Template lacks compact-model shared weights or pinned tokenizer/config files")
        for entry in reusable:
            inputs.append((safe_path(template, entry["path"]), entry["path"], entry.get("role", "upstream_auxiliary")))
    output.mkdir(parents=True, exist_ok=True)
    files = []
    for source_path, name, role in inputs:
        target = safe_path(output, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, target)
        entry = {"path": name, "role": role, "size_bytes": target.stat().st_size, "sha256": sha256(target)}
        files.append(entry)
        if role == "packed_block":
            marker_path = target.with_name("complete.json")
            write_json(marker_path, {"complete": True, "packed_sha256": entry["sha256"],
                                     "packed_bytes": entry["size_bytes"]})
            files.append({"path": marker_path.relative_to(output).as_posix(), "role": "completion_marker",
                          "size_bytes": marker_path.stat().st_size, "sha256": sha256(marker_path)})
    manifest = {"schema_version": 1, "format": FORMAT, "model_id": model_id,
                "publication_status": "not_hosted", "files": files,
                "metadata": {"block_count": 32, "projection_count": 224,
                             "shared_included": shared is not None or template is not None,
                             "auxiliary_included": checkpoint is not None or template is not None,
                             "weight_bits": 2, "activation_bits": 4, "compute_dtype": "bfloat16",
                             "native_integer_gemm": False}}
    if template is not None:
        manifest["metadata"]["shared_auxiliary_template_manifest_sha256"] = sha256(template / "artifact_manifest.json")
    for name in ("configuration.json", "summary.json"):
        if (source / name).is_file():
            manifest["metadata"]["source_" + name.removesuffix(".json") + "_sha256"] = sha256(source / name)
    write_json(output / "artifact_manifest.json", manifest)
    return verify(output / "artifact_manifest.json", output)
