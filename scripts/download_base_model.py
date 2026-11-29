"""Download and hash the pinned original BF16 OpenVLA-OFT checkpoint.

Transport and per-file checksum logic are retained from the executed project
downloader. This does not download the paper's trained W2 checkpoints.
"""
import argparse
import concurrent.futures
import hashlib
import json
import pathlib
import threading
import time

MODEL_ID = 'moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10'
REVISION = '638918f3d1c2e43a39a8a20772bdb8b91835e4b7'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", help="Optional pinned Hugging Face metadata JSON; fetched automatically when omitted")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    import requests
    if args.metadata:
        meta = json.loads(pathlib.Path(args.metadata).read_text(encoding='utf-8'))
    else:
        response = requests.get(f'https://huggingface.co/api/models/{MODEL_ID}/revision/{REVISION}', params={'blobs': 'true'}, timeout=(15, 60))
        response.raise_for_status()
        meta = response.json()
    if meta.get('id') != MODEL_ID or meta.get('sha') != REVISION:
        raise ValueError('Metadata identity must match the paper model and fixed revision')
    root = pathlib.Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    revision = meta["sha"]
    repo = meta["id"]
    lock = threading.Lock()
    completed = {}

    def emit(**entry):
        with lock:
            print(json.dumps(entry), flush=True)

    def sha256(path):
        value = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                value.update(chunk)
        return value.hexdigest()

    def download(item):
        name = item["rfilename"]
        destination = root / name
        expected = item.get("size")
        expected_hash = item.get("lfs", {}).get("sha256")
        if destination.is_file() and destination.stat().st_size == expected:
            digest = sha256(destination)
            if expected_hash and digest != expected_hash:
                raise RuntimeError("Existing checkpoint checksum mismatch: " + name)
        else:
            part = destination.with_name(destination.name + ".partial")
            url = "https://huggingface.co/" + repo + "/resolve/" + revision + "/" + name
            for attempt in range(1, 6):
                offset = part.stat().st_size if part.exists() else 0
                if expected is not None and offset > expected:
                    raise RuntimeError("Oversized partial file: " + name)
                if expected is not None and offset == expected:
                    break
                try:
                    headers = {"Range": "bytes=" + str(offset) + "-"} if offset else {}
                    with requests.get(url, headers=headers, stream=True, timeout=(30, 90)) as response:
                        response.raise_for_status()
                        if offset and response.status_code == 206:
                            if not response.headers.get("Content-Range", "").startswith("bytes " + str(offset) + "-"):
                                raise RuntimeError("Unexpected Content-Range")
                            mode = "ab"
                        else:
                            mode = "wb"
                        with part.open(mode) as stream:
                            for chunk in response.iter_content(8 * 1024 * 1024):
                                if chunk:
                                    stream.write(chunk)
                    if expected is not None and part.stat().st_size != expected:
                        raise RuntimeError("Incomplete download")
                    break
                except Exception as error:
                    emit(file=name, attempt=attempt, error_type=type(error).__name__,
                         http_status=getattr(getattr(error, "response", None), "status_code", None))
                    if attempt == 5:
                        raise RuntimeError("Download failed: " + name) from None
                    time.sleep(min(5 * attempt, 20))
            digest = sha256(part)
            if expected_hash and digest != expected_hash:
                raise RuntimeError("Downloaded checkpoint checksum mismatch: " + name)
            part.replace(destination)
        entry = {"bytes": destination.stat().st_size, "sha256": digest}
        with lock:
            completed[name] = entry
            manifest = {"repo": repo, "revision": revision, "files": completed}
            temporary = root / "download_manifest.json.tmp"
            temporary.write_text(json.dumps(manifest, indent=2) + "\n")
            temporary.replace(root / "download_manifest.json")
        emit(file=name, status="verified", bytes=entry["bytes"])

    items = [item for item in meta["siblings"]
             if "/" not in item["rfilename"] and item["rfilename"] not in {".gitattributes", "README.md"}]
    items.sort(key=lambda item: item.get("size", 0))
    emit(status="started", repo=repo, revision=revision,
         total_bytes=sum(item.get("size", 0) for item in items), files=len(items))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, items))
    emit(status="complete", files=len(items))


if __name__ == "__main__":
    main()
