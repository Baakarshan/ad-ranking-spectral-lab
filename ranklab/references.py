"""Fetched upstream code stays in ignored work/references; Git objects pin the version."""
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

ROOT = Path(os.environ.get("RANKLAB_REFS","work/references")).resolve()
SOURCES = json.loads(Path("config/references.json").read_text())


def prepare():
    for name, (repo, revision) in SOURCES.items():
        path = ROOT/name
        if not (path/".git").exists():
            path.mkdir(exist_ok=True,parents=True)
            subprocess.run(["git","init","-q",str(path)],check=True)
        head = subprocess.run(["git","-C",str(path),"rev-parse","HEAD"],capture_output=True,text=True)
        if head.stdout.strip() != revision:
            subprocess.run(["git","-C",str(path),"fetch","--depth=1","https://github.com/"+repo+".git",revision],check=True)
            subprocess.run(["git","-C",str(path),"checkout","-q","--detach",revision],check=True)
        clean = subprocess.check_output(["git","-C",str(path),"status","--porcelain","--untracked-files=no"],text=True)
        if clean.strip():
            raise RuntimeError(f"Reference tree has local modifications: {name}")


def module(name, file):
    spec = importlib.util.spec_from_file_location(name,ROOT/file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def activate():
    sys.path.insert(0,str(ROOT/"FuxiCTR"))
    sys.path.insert(0,str(ROOT/"RankElastor"))
    # Load just upstream layers. The preprocessing package initializer eagerly
    # imports Ray's offline CSV conversion service, unused by panel-based runs.
    for name,path in (("fuxictr.preprocess",ROOT/"FuxiCTR/fuxictr/preprocess"),
                      ("src",ROOT/"RankElastor/src")):
        if name not in sys.modules:
            pkg=types.ModuleType(name)
            pkg.__path__=[str(path)]
            sys.modules[name]=pkg


if __name__=="__main__":
    prepare()
