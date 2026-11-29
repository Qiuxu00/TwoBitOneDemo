import json
from pathlib import Path
import pytest
from w2a4_vla.artifacts import download, export_checkpoint, load_manifest, safe_path, sha256, verify, write_json


def manifest(tmp_path, name="model.pt", data=b"verified packed data"):
    source = tmp_path / "source"
    source.mkdir()
    (source / name).write_bytes(data)
    value = {"schema_version": 1, "format": "w2a4-vla-packed", "model_id": "test",
             "files": [{"path": name, "size_bytes": len(data), "sha256": sha256(source / name)}]}
    path = tmp_path / "manifest.json"
    write_json(path, value)
    return path, source


def test_local_copy_and_corruption_detection(tmp_path):
    path, source = manifest(tmp_path)
    destination = tmp_path / "out"
    assert download(path, destination, source)["passed"]
    (destination / "model.pt").write_bytes(b"x" * len((source / "model.pt").read_bytes()))
    with pytest.raises(ValueError, match="SHA256"):
        verify(path, destination)
    assert download(path, destination, source)["passed"]


def test_unpublished_manifest_never_invents_download_url(tmp_path):
    path, _ = manifest(tmp_path)
    with pytest.raises(ValueError, match="not hosted"):
        download(path, tmp_path / "out")


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a/../b", "C:/absolute", "a\\b", "a//b"])
def test_reject_path_escape(tmp_path, name):
    with pytest.raises(ValueError):
        safe_path(tmp_path, name)


def test_duplicate_names_and_invalid_hash_rejected(tmp_path):
    path, _ = manifest(tmp_path)
    value = json.loads(path.read_text())
    value["files"].append(dict(value["files"][0]))
    write_json(path, value)
    with pytest.raises(ValueError, match="Duplicate"):
        load_manifest(path)
    value["files"] = value["files"][:1]
    value["files"][0]["sha256"] = "placeholder"
    write_json(path, value)
    with pytest.raises(ValueError, match="SHA256"):
        load_manifest(path)


def test_corrupt_local_source_leaves_no_partial_file(tmp_path):
    path, source = manifest(tmp_path)
    (source / "model.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        download(path, tmp_path / "out", source)
    assert not list((tmp_path / "out").glob("*.partial"))
    assert not (tmp_path / "out/model.pt").exists()


def test_export_keeps_packed_bytes_and_sanitizes_completion_markers(tmp_path):
    source = tmp_path / "experiment"
    for index in range(32):
        directory = source / "blocks" / f"{index:02d}"
        directory.mkdir(parents=True)
        packed = directory / "packed.pt"
        packed.write_bytes(f"test export {index}".encode())
        write_json(directory / "complete.json", {"packed_sha256": sha256(packed),
                                                  "private_runtime_path": "not-for-publication"})
    target = tmp_path / "bundle"
    assert export_checkpoint(source, target, "test")["verified_files"] == 64
    for index in range(32):
        relative = Path("blocks") / f"{index:02d}"
        assert (target / relative / "packed.pt").read_bytes() == (source / relative / "packed.pt").read_bytes()
        assert "private_runtime_path" not in json.loads((target / relative / "complete.json").read_text())
    assert not any("url" in entry for entry in load_manifest(target / "artifact_manifest.json")["files"])


def test_export_reuses_template_components_without_inheriting_old_result(tmp_path):
    source = tmp_path / "new_training"
    for index in range(32):
        packed = source / "blocks" / f"{index:02d}" / "packed.pt"
        packed.parent.mkdir(parents=True)
        packed.write_bytes(bytes([index]))
        write_json(packed.with_name("complete.json"), {"packed_sha256": sha256(packed)})
    template = tmp_path / "previous_bundle"
    names = ["shared_unquantized.pt", "licenses/NOTICE.txt", "config.json", "MODEL_CARD.md"]
    names += ["checkpoint/" + name for name in (
        "download_manifest.json", "config.json", "dataset_statistics.json", "model.safetensors.index.json",
        "tokenizer.json", "tokenizer.model", "tokenizer_config.json", "preprocessor_config.json",
        "processor_config.json", "special_tokens_map.json")]
    files = []
    for name in names:
        path = template / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test template component")
        files.append({"path": name, "size_bytes": path.stat().st_size, "sha256": sha256(path)})
    write_json(template / "artifact_manifest.json", {"schema_version": 1, "format": "w2a4-vla-packed",
        "model_id": "old-result", "files": files, "metadata": {"historical_successes": 518}})
    output = tmp_path / "new_bundle"
    export_checkpoint(source, output, "new-model", template=template)
    result = load_manifest(output / "artifact_manifest.json")
    assert result["model_id"] == "new-model"
    assert "historical_successes" not in result["metadata"]
    assert (output / "checkpoint/download_manifest.json").is_file()
    assert (output / "licenses/NOTICE.txt").is_file()
    assert (output / "shared_unquantized.pt").read_bytes() == (template / "shared_unquantized.pt").read_bytes()
    assert not (output / "MODEL_CARD.md").exists()
    assert not (output / "config.json").exists()
