"""Create a sanitized portable artifact from 32 existing completed exports."""
import argparse
import json
from w2a4_vla.artifacts import export_checkpoint

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--shared")
    parser.add_argument("--checkpoint", help="Pinned upstream tokenizer/config auxiliary directory")
    parser.add_argument("--template", help="Verified bundle supplying shared weights, pinned auxiliary files and licenses")
    args = parser.parse_args()
    print(json.dumps(export_checkpoint(args.source, args.output, args.model_id, args.shared, args.checkpoint, args.template), indent=2))

if __name__ == "__main__":
    main()
