"""Fetch an explicitly published artifact or copy a verified local bundle."""
import argparse
import json
from w2a4_vla.artifacts import download

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-directory", help="Use local artifacts when weights are not publicly hosted")
    args = parser.parse_args()
    print(json.dumps(download(args.manifest, args.output, args.source_directory), indent=2))

if __name__ == "__main__":
    main()
