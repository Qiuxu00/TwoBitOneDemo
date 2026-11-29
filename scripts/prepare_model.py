"""Verify a compact bundle and prepare its OpenVLA-OFT inference assets.

Only packed/shared weights and tokenizer/config files are used. With
--fetch-oft, download the pinned upstream source into a new checkout.
"""
import argparse
import json
from pathlib import Path
import io
import shutil
import tempfile
from urllib.request import urlopen
import zipfile

from w2a4_vla.artifacts import verify, write_json, safe_path
from w2a4_vla.models.oft import _verify_auxiliary
from w2a4_vla.runtime.checks import JOINT_MODEL, MODEL_SPECS, verify_pinned_oft_sources

REVISION = "e4287e94541f459edc4feabc4e181f537cd569a8"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--oft-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Destination assets.json")
    parser.add_argument("--fetch-oft", action="store_true", help="Download pinned upstream sources if --oft-repo does not exist")
    parser.add_argument("--custom-llama", type=Path,
        default=Path(__file__).resolve().parents[1] / "third_party/transformers-openvla-oft/custom_modeling_llama.py")
    args = parser.parse_args()
    bundle, repo, custom = args.bundle.resolve(), args.oft_repo.resolve(), args.custom_llama.resolve()
    report = verify(bundle / "artifact_manifest.json", bundle)
    if not (bundle / "shared_unquantized.pt").is_file():
        raise ValueError("Compact bundle must include shared_unquantized.pt")
    if args.fetch_oft and not repo.exists():
        url = f"https://codeload.github.com/moojink/openvla-oft/zip/{REVISION}"
        with urlopen(url, timeout=60) as response:
            payload = response.read(128 * 1024 * 1024 + 1)
        if len(payload) > 128 * 1024 * 1024:
            raise ValueError("Upstream source archive exceeds expected size")
        repo.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=repo.parent) as temporary:
            source_root = Path(temporary)
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                if sum(member.file_size for member in archive.infolist()) > 512 * 1024 * 1024:
                    raise ValueError("Upstream extracted source exceeds expected size")
                for member in archive.infolist():
                    relative = member.filename.split("/", 1)[-1].rstrip("/")
                    if not relative:
                        continue
                    destination = safe_path(source_root, relative)
                    if member.is_dir():
                        destination.mkdir(parents=True, exist_ok=True)
                    else:
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(member) as incoming, destination.open("wb") as outgoing:
                            shutil.copyfileobj(incoming, outgoing)
            verify_pinned_oft_sources(source_root, custom)
            source_root.rename(repo)
    sources = verify_pinned_oft_sources(repo, custom)
    assets = {"model_id": JOINT_MODEL, "model_revision": MODEL_SPECS[JOINT_MODEL]["revision"],
              "checkpoint": str(bundle / "checkpoint"),
              "checkpoint_manifest": str(bundle / "checkpoint/download_manifest.json"),
              "oft_repo": str(repo), "custom_llama_path": str(custom)}
    auxiliary = _verify_auxiliary(bundle / "checkpoint", assets, MODEL_SPECS[JOINT_MODEL])
    write_json(args.output, assets)
    print(json.dumps({"assets": str(args.output.resolve()), "bundle": report,
                      "runtime_revision": sources["source_revision"],
                      "auxiliary_files": len(auxiliary["verified_files"])}, indent=2))


if __name__ == "__main__":
    main()
