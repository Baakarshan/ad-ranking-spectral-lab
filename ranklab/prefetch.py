"""Download only the pinned official KuaiRand blocks and verify their published digests."""
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from .io import atomic_json

ROOT = Path("work/data/KuaiRand")
MANIFEST = json.loads(Path("config/assets.json").read_text())
STAMP = Path("work/assets.json")


def digest(path, entry):
    if path.stat().st_size != entry["size"]:
        return False
    if len(entry["digest"]) == 64:
        state = hashlib.sha256()
    else:
        state = hashlib.sha1(f"blob {entry['size']}\0".encode())
    with path.open("rb") as f:
        while chunk := f.read(4 << 20):
            state.update(chunk)
    return state.hexdigest() == entry["digest"]


def fetch(entry):
    target = ROOT / entry["path"]
    if target.is_file() and digest(target, entry):
        return entry["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix+".part")
    urls = [f"{base}/datasets/{MANIFEST['repository']}/resolve/{MANIFEST['revision']}/{entry['path']}"
            for base in dict.fromkeys([os.getenv("HF_ENDPOINT","https://hf-mirror.com").rstrip("/"), "https://huggingface.co", "https://hf-mirror.com"])]
    for attempt in range(5):
        for url in urls:
            # A cache-busting query prevents expired signed redirects returned by intermediary caches.
            command = ["curl", "--fail", "--silent", "--show-error", "--location", "--connect-timeout", "12", "--speed-time", "50", "--speed-limit", "2048", "--continue-at", "-", "-o", str(part), url + "?download=true&v=" + str(int(time.time()//600))]
            if part.exists() and part.stat().st_size >= entry["size"]:
                if digest(part, entry):
                    part.replace(target)
                    return entry["path"]
                part.unlink()
            proc = subprocess.run(command)
            if proc.returncode == 33:
                part.unlink(missing_ok=True)
            if proc.returncode == 0 and digest(part, entry):
                part.replace(target)
                return entry["path"]
        time.sleep(min(30, 2**attempt))
    raise RuntimeError(f"failed to fetch or verify {target}")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    files = MANIFEST["files"]
    remaining = sum(max(0, f["size"] - ((ROOT / f["path"]).stat().st_size if (ROOT / f["path"]).exists() else 0)) for f in files)
    if shutil.disk_usage(ROOT).free < remaining + 4 * 2**30:
        raise RuntimeError("insufficient free space for published blocks")
    sizes = {f["path"]: f["size"] for f in files}
    total_bytes = sum(sizes.values())
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(os.getenv("RANKLAB_DOWNLOAD_WORKERS", "4"))) as pool:
        futures = [pool.submit(fetch, f) for f in files]
        count = 0
        nbytes = 0
        for future in concurrent.futures.as_completed(futures):
            nbytes += sizes[future.result()]
            count += 1
            atomic_json("work/download-progress.json", {"stage":"download-verified", "done":count,"total":len(files),"bytes":nbytes,"total_bytes":total_bytes})
    atomic_json(STAMP, {"revision":MANIFEST["revision"],"files":len(files),"bytes":total_bytes})


if __name__ == "__main__":
    main()
