"""Fetch only the two pinned RecZoo ZIPs and validate publisher checksums."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import zipfile
from .io import atomic_json

SOURCES = json.loads(Path("config/assets.json").read_text())
BASE = Path("work/ctr")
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
    if not path.exists() or path.stat().st_size < spec["size"]:
        for endpoint in dict.fromkeys((os.getenv("HF_ENDPOINT","https://hf-mirror.com"),"https://huggingface.co","https://hf-mirror.com")):
            url = f"{endpoint.rstrip('/')}/datasets/reczoo/{name}/resolve/{spec['revision']}/{name}.zip?download=true&v={int(time.time()//120)}"
            code = subprocess.run(["curl","-fsSL","--connect-timeout","15","--speed-limit","2048","--speed-time","45","--retry","2","-C","-","-o",str(path),url]).returncode
            if code == 33: path.unlink(missing_ok=True)
            if code == 0: break
    if not path.exists() or path.stat().st_size < spec["size"]:raise IOError(f"Incomplete {name}")
    with path.open("rb") as inp:
        if hashlib.file_digest(inp,"sha256").hexdigest() != spec["digest"]:
            path.unlink()
            raise ValueError(f"SHA256 mismatch on {name}")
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
