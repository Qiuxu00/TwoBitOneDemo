"""Verify every artifact byte against an explicit manifest (no torch required)."""
import argparse
import json
from w2a4_vla.artifacts import verify

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.manifest, args.root), indent=2))

if __name__ == "__main__":
    main()
