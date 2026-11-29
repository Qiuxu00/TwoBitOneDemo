"""Archive an explicitly manifested weight bundle and verify its ZIP and SHA256."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from w2a4_vla.artifacts import load_manifest, sha256, verify, write_json  # noqa: E402


def validate_bundle(bundle):
    """Require complete file coverage, valid payloads and a current SHA256SUMS."""
    bundle = Path(bundle).resolve()
    manifest_path = bundle / "artifact_manifest.json"
    manifest = load_manifest(manifest_path)
    model_id = manifest["model_id"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", model_id):
        raise ValueError("Model identity must be a portable archive directory name")
    entries = {entry["path"]: entry for entry in manifest["files"]}
    if {"artifact_manifest.json", "SHA256SUMS"}.intersection(entries):
        raise ValueError("Manifest must exclude itself and SHA256SUMS")
    expected = set(entries) | {"artifact_manifest.json", "SHA256SUMS"}
    actual = set()
    for path in bundle.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Bundle contains a symbolic link: {path.relative_to(bundle)}")
        if path.is_file():
            actual.add(path.relative_to(bundle).as_posix())
    if actual != expected:
        raise ValueError(f"Bundle inventory differs: missing={sorted(expected - actual)}, "
                         f"unlisted={sorted(actual - expected)}")
    report = verify(manifest_path, bundle)
    checksums = {}
    for line in (bundle / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, separator, name = line.partition("  ")
        if not separator or not re.fullmatch(r"[0-9a-f]{64}", digest) or name in checksums:
            raise ValueError("Invalid or duplicate SHA256SUMS entry")
        checksums[name] = digest
    desired = {name: entry["sha256"] for name, entry in entries.items()}
    desired["artifact_manifest.json"] = sha256(manifest_path)
    if checksums != desired:
        raise ValueError("SHA256SUMS differs from the verified payload/manifest hashes")
    return manifest, sorted(expected), report


def package_weights(bundle, output, compression_level=1):
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    if output.suffix.lower() != ".zip" or output.is_relative_to(bundle):
        raise ValueError("Archive output must be a .zip outside the bundle")
    if type(compression_level) is not int or not 0 <= compression_level <= 9:
        raise ValueError("Compression level must be between 0 and 9")
    record_path = output.with_suffix(".archive.json")
    checksum_path = output.with_suffix(output.suffix + ".sha256")
    for path in (output, record_path, checksum_path):
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}")
    manifest, members, report = validate_bundle(bundle)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".zip.partial", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED,
                             compresslevel=compression_level, allowZip64=True) as archive:
            for relative in members:
                archive.write(bundle / relative, f"{manifest['model_id']}/{relative}")
        with zipfile.ZipFile(temporary) as archive:
            if len(archive.infolist()) != len(members) or archive.testzip() is not None:
                raise ValueError("Weight ZIP member count or CRC verification failed")
        record = {"file": output.name, "bytes": temporary.stat().st_size,
                  "sha256": sha256(temporary), "member_count": len(members),
                  "crc_verified": True, "model_id": manifest["model_id"],
                  "manifest_sha256": sha256(bundle / "artifact_manifest.json"),
                  "publication_status": manifest.get("publication_status", "not_hosted"),
                  "verified_payload_files": report["verified_files"],
                  "verified_payload_bytes": report["verified_bytes"]}
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    write_json(record_path, record)
    checksum_path.write_text(f"{record['sha256']}  {output.name}\n", encoding="utf-8")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compression-level", type=int, choices=range(10), default=1)
    args = parser.parse_args()
    print(json.dumps(package_weights(args.bundle, args.output, args.compression_level), indent=2))


if __name__ == "__main__":
    main()
