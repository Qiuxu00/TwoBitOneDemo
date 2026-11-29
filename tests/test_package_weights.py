import json
from pathlib import Path
import runpy
import zipfile

import pytest

from w2a4_vla.artifacts import sha256, write_json


package_weights = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/package_weights.py"))["package_weights"]


def make_bundle(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    packed = bundle / "packed.pt"
    packed.write_bytes(b"known packed payload")
    manifest = bundle / "artifact_manifest.json"
    write_json(manifest, {"schema_version": 1, "format": "w2a4-vla-packed", "model_id": "test-model",
                         "publication_status": "prepared_local_not_hosted", "files": [
                             {"path": "packed.pt", "size_bytes": packed.stat().st_size,
                              "sha256": sha256(packed), "role": "packed_block"}]})
    (bundle / "SHA256SUMS").write_text(
        f"{sha256(packed)}  packed.pt\n{sha256(manifest)}  artifact_manifest.json\n", encoding="utf-8")
    return bundle


def test_weight_archive_roundtrip_and_no_overwrite(tmp_path):
    bundle = make_bundle(tmp_path)
    output = tmp_path / "model.zip"
    report = package_weights(bundle, output)
    with zipfile.ZipFile(output) as archive:
        assert set(archive.namelist()) == {
            "test-model/packed.pt", "test-model/artifact_manifest.json", "test-model/SHA256SUMS"}
        assert archive.read("test-model/packed.pt") == (bundle / "packed.pt").read_bytes()
        assert archive.testzip() is None
    assert report["sha256"] == sha256(output)
    assert json.loads(output.with_suffix(".archive.json").read_text()) == report
    assert output.with_suffix(".zip.sha256").read_text() == f"{report['sha256']}  model.zip\n"
    with pytest.raises(FileExistsError):
        package_weights(bundle, output)


@pytest.mark.parametrize("damage, message", [
    ("extra", "inventory"), ("missing", "inventory"),
    ("payload", "SHA256"), ("sums", "SHA256SUMS"),
])
def test_rejects_unlisted_missing_or_corrupt_bundle(tmp_path, damage, message):
    bundle = make_bundle(tmp_path)
    if damage == "extra":
        (bundle / "private_paths.json").write_text("{}")
    elif damage == "missing":
        (bundle / "packed.pt").unlink()
    elif damage == "payload":
        packed = bundle / "packed.pt"
        packed.write_bytes(b"x" * packed.stat().st_size)
    else:
        (bundle / "SHA256SUMS").write_text("0" * 64 + "  packed.pt\n")
    output = tmp_path / "model.zip"
    with pytest.raises(ValueError, match=message):
        package_weights(bundle, output)
    assert not output.exists()
