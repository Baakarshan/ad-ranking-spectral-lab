"""Resume complete recipes and select equivalent CPU/GPU batch plans by measured throughput."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from .io import atomic_json
from .plan import BASES, TAOBAO, TOTAL, PHASE_ENDS, jobs


def verified(path,cfg):
    if not path.exists(): return False
    value=json.loads(path.read_text())
    return value.get("complete") is True and value["config"]==cfg


def launch(cfg,kind,micro,workers,out):
    spec=Path("work/spec.json")
    atomic_json(spec,cfg)
    log=Path("work/logs")/f"{cfg['name']}-{kind}-{micro}-{workers}.log"
    log.parent.mkdir(parents=True,exist_ok=True)
    command=[sys.executable,"-m","torch.distributed.run","--standalone","--nproc_per_node=2",
             "-m","ranklab.train",str(spec),"--mode",kind,"--micro",str(micro),"--workers",str(workers),"--out",str(out)]
    with log.open("w") as f:
        proc=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
    if proc.returncode:
        message=log.read_text(errors="replace")[-120000:]
        if "out of memory" in message.lower() or "OutOfMemoryError" in message:
            return False
        raise RuntimeError(f"{kind} failed; see {log}\n{message[-4200:]}")
    return True


def determine(cfg,key):
    target=Path("work/calibration")/(key+".json")
    if target.exists(): return json.loads(target.read_text())
    tests=[]
    for physical,workers in ((4096,2),(1024,4),(256,4),(64,2),(16,1),(4,1)):
        out=Path("work/trial.json")
        ok=launch(cfg,"trial",physical,workers,out)
        if ok:
            v=json.loads(out.read_text())
            tests.append(dict(v,rate=v["rows"]/v["seconds"]))
        else:
            tests.append(dict(micro=physical,workers=workers,status="oom"))
        if len([v for v in tests if "rate" in v])>=2:
            break
    successes=[v for v in tests if "rate" in v]
    if not successes: raise RuntimeError("unable to fit effective global batch 8192 with microbatch 4")
    selected=max(successes,key=lambda v:v["rate"])
    result=dict(selected=selected,trials=tests)
    atomic_json(target,result)
    return result


def main():
    from .report import publish
    folders=[Path("work"),Path("experiments/runs"),Path("work/smoke")]
    for folder in folders: folder.mkdir(exist_ok=True,parents=True)
    code=hashlib.sha256(b"".join(Path(p).read_bytes() for p in ("ranklab/models.py","ranklab/train.py","ranklab/dataset.py","ranklab/metrics.py"))).hexdigest()[:12]
    configs=jobs()
    winners={}
    index=0
    while index<len(configs):
        cfg=configs[index]
        name=cfg["name"]
        result=Path("experiments/runs")/(name+".json")
        atomic_json("work/progress.json",dict(stage=cfg["family"],name=name,done=index,total=TOTAL))
        if not verified(result,cfg):
            key=f"{cfg['domain']}-{cfg['model']}-{cfg['scale']}-{cfg['variant']}-{code}"
            smoke=Path("work/smoke")/(key+".json")
            if not smoke.exists():
                if not launch(cfg,"smoke",16,2,smoke): raise RuntimeError("smoke OOM")
            plan=determine(cfg,key)
            micro=plan["selected"]["micro"]
            workers=plan["selected"]["workers"]
            while not launch(cfg,"train",micro,workers,result):
                if micro<=1: raise RuntimeError("single-example OOM")
                micro//=2
                atomic_json("work/recovery.json",dict(name=name,micro=micro,reason="observed training memory exhaustion"))
            assert verified(result,cfg)
        index+=1
        if index==PHASE_ENDS[0]:
            base=[json.loads((Path("experiments/runs")/(c["name"]+".json")).read_text())
                  for c in configs[:index] if c["model"] in BASES]
            winners[TAOBAO]=max(base,key=lambda row:row["best_validation_auc"])["config"]["model"]
            atomic_json("experiments/validation-selection.json",winners)
            configs=jobs(winners)
        if index in PHASE_ENDS:
            publish(index,configs)
    atomic_json("work/progress.json",dict(stage="complete",done=TOTAL,total=TOTAL))


if __name__=="__main__":
    main()
