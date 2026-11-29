"""Check source syntax, local documentation links, figures and model records."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from w2a4_vla.artifacts import load_manifest  # noqa: E402

PUBLIC_DIRS = ("src", "scripts", "tests", "configs", "model_zoo", "docs", "provenance", "licenses", ".github")
TOP_LEVEL = ("README.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "CONTRIBUTING.md",
             "pyproject.toml", "MANIFEST.in", ".gitignore", ".gitattributes")
EXCLUDED_PARTS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".git", "build", "dist"}


def public_files(root=ROOT):
    files = [root / name for name in TOP_LEVEL if (root / name).is_file()]
    for name in PUBLIC_DIRS:
        files.extend(p for p in (root / name).rglob("*")
                     if p.is_file() and not EXCLUDED_PARTS.intersection(p.relative_to(root).parts)
                     and not any(part.endswith((".egg-info", ".dist-info")) for part in p.parts)
                     and p.suffix not in (".pyc", ".pyo"))
    # Only the attributed noncausal Llama file is vendored; checkouts stay local.
    vendor = root / "third_party" / "transformers-openvla-oft"
    if vendor.exists():
        files.extend(p for p in vendor.rglob("*") if p.is_file()
                     and not EXCLUDED_PARTS.intersection(p.relative_to(root).parts)
                     and p.suffix not in (".pyc", ".pyo"))
    return sorted(set(files))


def check(allow_unpublished=False):
    errors, pending = [], []
    paths = public_files()
    required = (*TOP_LEVEL, "docs/checkpoints.md", "docs/evaluation.md", "docs/reproduce.md",
                "configs/evaluation_plan_600.json", ".github/workflows/tests.yml")
    for name in required:
        if not (ROOT / name).is_file():
            errors.append(f"Missing release file: {name}")
    for path in paths:
        relative = path.relative_to(ROOT).as_posix()
        if path.suffix == ".py":
            try:
                ast.parse(path.read_text(encoding="utf-8"), filename=relative)
            except (SyntaxError, UnicodeError) as error:
                errors.append(f"{relative}: {error}")
        elif path.suffix == ".json":
            try:
                json.loads(path.read_text(encoding="utf-8"),
                           parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            except (ValueError, UnicodeError) as error:
                errors.append(f"{relative}: {error}")
        if path.suffix == ".md":
            content = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
            targets = re.findall(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+[^)]*)?\)", content)
            targets += re.findall(r'(?:src|href)="([^"]+)"', content)
            for target in targets:
                parsed = urlsplit(target.strip("<>"))
                if parsed.scheme or parsed.netloc or not parsed.path:
                    continue
                resolved = (path.parent / unquote(parsed.path)).resolve()
                if not resolved.is_relative_to(ROOT) or not resolved.exists():
                    errors.append(f"Broken local link in {relative}: {target}")
    for name in ("overview", "recovery", "runtime"):
        for suffix in ("svg", "png"):
            path = ROOT / "docs" / "assets" / f"{name}.{suffix}"
            if not path.is_file() or path.stat().st_size < 100:
                errors.append(f"Missing figure export: {path.name}")
        path = ROOT / "docs" / "assets" / "source" / f"{name}.drawio"
        try:
            tree = ET.parse(path)
            if tree.getroot().tag != "mxfile":
                raise ValueError("expected a draw.io mxfile")
        except (OSError, ET.ParseError, ValueError) as error:
            errors.append(f"Invalid editable figure {name}: {error}")
    catalog = json.loads((ROOT / "model_zoo" / "catalog.json").read_text(encoding="utf-8"))
    for record in catalog["models"]:
        name = record.get("manifest")
        if name is None:
            if record.get("download_url") is not None:
                errors.append(f"Download present without a manifest: {record['model_id']}")
            pending.append(record["model_id"])
            continue
        try:
            manifest = load_manifest(ROOT / "model_zoo" / name)
            if manifest["model_id"] != record["model_id"]:
                raise ValueError("catalog/manifest model identity differs")
            if any(not entry.get("url") for entry in manifest["files"]):
                pending.append(record["model_id"])
                if not allow_unpublished:
                    errors.append(f"Upload URLs not set: {record['model_id']} (use --allow-unpublished for local preparation)")
        except (ValueError, OSError) as error:
            errors.append(f"{record['model_id']}: {error}")
    return {"passed": not errors, "source_files": len(paths),
            "unpublished_models": pending, "errors": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-unpublished", action="store_true")
    args = parser.parse_args()
    result = check(args.allow_unpublished)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
