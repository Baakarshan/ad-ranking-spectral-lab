"""Fetch only the two pinned RecZoo ZIPs and validate publisher checksums."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import urllib.request
import time
import zipfile
from .io import atomic_json

SOURCES = json.loads(Path("config/assets.json").read_text())
BASE = Path("work/ctr")
CHUNK = 8 << 20


def download(name, spec, path):
    size = spec["size"]
    parts = path.parent / "ranges"
    parts.mkdir(exist_ok=True)
    def chunk_path(start):
        return parts / str(start)

    # Import complete contiguous ranges from the previous single-stream downloader.
    if path.exists() and path.stat().st_size == size:
        return
    if path.exists():
        with path.open("rb") as old:
            for start in range(0, path.stat().st_size - CHUNK + 1, CHUNK):
                data = old.read(CHUNK)
                if not chunk_path(start).exists():
                    tmp = parts / (str(start) + ".import")
                    tmp.write_bytes(data)
                    tmp.replace(chunk_path(start))
        path.unlink()

    def one(start):
        stop = min(size, start + CHUNK) - 1
        target = chunk_path(start)
        length = stop - start + 1
        if target.exists() and target.stat().st_size == length:
            return
        hosts = (os.getenv("HF_ENDPOINT","https://hf-mirror.com").rstrip("/"), "https://huggingface.co")
        for attempt in range(10):
            url = (f"{hosts[attempt % 2]}/datasets/reczoo/{name}/resolve/"
                   f"{spec['revision']}/{name}.zip?part={start}&retry={attempt}&v={int(time.time()//900)}")
            req = urllib.request.Request(url, headers={"Range":f"bytes={start}-{stop}","Accept-Encoding":"identity"})
            try:
                with urllib.request.urlopen(req,timeout=45) as resp:
                    if resp.status != 206 or resp.headers.get("Content-Range") != f"bytes {start}-{stop}/{size}":
                        raise IOError("unexpected range response")
                    data = resp.read(length+1)
                if len(data) != length:
                    raise IOError("incomplete range")
                tmp = parts / (str(start) + ".tmp")
                tmp.write_bytes(data)
                tmp.replace(target)
                return
            except (OSError,TimeoutError) as exc:
                if attempt == 9:
                    raise IOError(f"range {name} {start} failed") from exc
                time.sleep(min(attempt+1,5))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(one,range(0,size,CHUNK)))
    tmp = path.with_suffix(".joining")
    with tmp.open("wb") as out:
        for start in range(0,size,CHUNK):
            with chunk_path(start).open("rb") as inp:
                shutil.copyfileobj(inp,out,1<<20)
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)

def fetch(name):
    spec = SOURCES[name]
    dest = BASE / name
    dest.mkdir(parents=True, exist_ok=True)
    stamp = dest / "verified.json"
    if stamp.exists():
        record = json.loads(stamp.read_text())
        if record["revision"] == spec["revision"] and all((dest / k).is_file() and (dest / k).stat().st_size == v for k,v in record["sizes"].items()):
            return name
    path = dest / (name + ".zip.part")
    download(name,spec,path)
    with path.open("rb") as inp:
        if hashlib.file_digest(inp,"sha256").hexdigest() != spec["digest"]:
            path.unlink()
            shutil.rmtree(dest/"ranges",ignore_errors=True)
            raise ValueError(f"SHA256 mismatch on {name}")
    shutil.rmtree(dest/"ranges",ignore_errors=True)
    sizes = {}
    with zipfile.ZipFile(path) as archive:
        wanted = set(spec["md5"])
        if name == "KuaiVideo_x1": wanted.add("item_visual_emb_dim64.h5")
        for entry in archive.infolist():
            field = Path(entry.filename).name
            if field not in wanted or "__MACOSX" in entry.filename: continue
            if field in sizes:raise ValueError(f"Duplicate archive member {field}")
            tmp = dest / (field + ".building")
            digest = hashlib.md5()
            with archive.open(entry) as inp, tmp.open("wb") as out:
                while block := inp.read(4<<20):
                    digest.update(block)
                    out.write(block)
            if field in spec["md5"] and digest.hexdigest() != spec["md5"][field]:raise ValueError(f"MD5 mismatch on {field}")
            tmp.replace(dest / field)
            sizes[field]=entry.file_size
        if wanted != set(sizes):raise ValueError(f"Missing {wanted-set(sizes)} in {archive.namelist()}")
    atomic_json(stamp, {"revision":spec["revision"],"sizes":sizes,"sha256":spec["digest"]})
    path.unlink()
    return name

def main():
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for name in pool.map(fetch,SOURCES): print("verified",name,flush=True)
    atomic_json("work/ctr/assets.json",{n:s["revision"] for n,s in SOURCES.items()})

if __name__=="__main__":main()
