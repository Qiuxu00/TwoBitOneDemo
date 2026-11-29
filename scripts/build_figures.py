"""Export the paper-consistent editable draw.io sources without changing them."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets"


def export_figures(binary, names=("overview", "recovery", "runtime")):
    for name in names:
        source = ASSETS / "source" / f"{name}.drawio"
        if not source.is_file():
            raise FileNotFoundError(source)
        for fmt in ("svg", "png"):
            with tempfile.TemporaryDirectory(prefix="twobitonedemo-drawio-") as profile:
                border = "4" if name == "overview" else "2"
                cmd = [binary, "--export", "--format", fmt, "--crop", "--border", border,
                       "--theme", "light", "--disable-update", "--embed-svg-images",
                       "--embed-svg-fonts", "false", f"--user-data-dir={profile}",
                       "--output", str(ASSETS / f"{name}.{fmt}"), str(source)]
                if fmt == "png":
                    cmd[1:1] = ["--scale", "1.5"]
                subprocess.run(cmd, check=True, timeout=120,
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    sources = sorted((ASSETS / "source").glob("*.drawio"))
    metadata = {"generator": "draw.io desktop CLI", "editable": True,
                "reference": "Submitted manuscript: 4871_file_Paper (1).pdf",
                "style": "Paper figures: Times New Roman, original method colors, black axes and original series colors",
                "sources": [{"path": p.relative_to(ASSETS).as_posix(),
                             "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources]}
    (ASSETS / "figure_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Retained for the documented export command")
    parser.add_argument("--drawio", default=os.getenv("DRAWIO_BIN", "drawio"))
    parser.add_argument("--figure", choices=("overview", "recovery", "runtime"))
    args = parser.parse_args()
    export_figures(args.drawio, (args.figure,) if args.figure else ("overview", "recovery", "runtime"))
