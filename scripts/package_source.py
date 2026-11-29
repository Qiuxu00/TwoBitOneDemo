"""Build a source ZIP from the explicit public-file list, excluding local data."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from check_release import ROOT, check, public_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = check(allow_unpublished=True)
    if not result["passed"]:
        raise SystemExit(json.dumps(result, indent=2))
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = []
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in public_files():
            relative = path.relative_to(ROOT).as_posix()
            content = path.read_bytes()
            manifest.append({"path": relative, "bytes": len(content),
                             "sha256": hashlib.sha256(content).hexdigest()})
            archive.writestr("TwoBitOneDemo/" + relative, content)
        archive.writestr("TwoBitOneDemo/SOURCE_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Source ZIP CRC check failed")
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix + ".sha256").write_text(f"{digest}  {output.name}\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "files": len(manifest),
                      "bytes": output.stat().st_size, "sha256": digest}, indent=2))


if __name__ == "__main__":
    main()
