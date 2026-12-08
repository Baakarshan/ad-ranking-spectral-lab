"""Schedule the fixed ranking matrix with train-only operator and throughput trials."""
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

from .io import atomic_json
from .plan import BASES, TAOBAO, TOTAL, PHASE_ENDS, jobs

OPERATORS = ("sequence-gram","pool-sdpa")


def load(path):
    return json.loads(path.read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


class RunFailure(Exception):
    def __init__(self,record):
        self.record=record
        self.kind=record["error_kind"]
        super().__init__(record.get("error","child process failed"))


class PolicyChanged(Exception):
    pass


def verified(path,cfg,key):
    if not path.exists():return False
    value=load(path)
    return value.get("complete") is True and value["config"]==cfg and value.get("protocol_sha256")==key


def environment_key(cfg):
    import torch
    from .dataset import default_root
    paths=[*sorted(Path("ranklab").glob("*.py")),Path("config/references.json"),Path("config/assets.json"),
           default_root()/cfg["domain"]/"manifest.json"]
    files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return digest({"files":files,"torch":str(torch.__version__),"cuda":torch.version.cuda,
                   "device":[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                   "python":platform.python_version()})


def launch(cfg,kind,micro,workers,out,*,operator,key,policy_hash="",threads=4):
    root=Path("work/launches")/key
    root.mkdir(parents=True,exist_ok=True)
    spec=root/"spec.json"
    atomic_json(spec,cfg)
    log=root/f"{kind}-{operator}-{micro}-{workers}-{threads}.log"
    errors=[Path(str(out)+f".rank{i}.error.json") for i in range(2)]
    for file in errors:file.unlink(missing_ok=True)
    command=[sys.executable,"-m","torch.distributed.run","--standalone","--monitor-interval=1","--nproc_per_node=2",
             "-m","ranklab.train",str(spec),"--mode",kind,"--micro",str(micro),"--workers",str(workers),
             "--out",str(out),"--fingerprint",key,"--policy-hash",policy_hash]
    if operator:command+=["--operator",operator]
    env=dict(os.environ,TORCH_NCCL_ASYNC_ERROR_HANDLING="1",OMP_NUM_THREADS=str(threads),RANKLAB_CPU_THREADS=str(threads))
    with log.open("a") as f:
        f.write(" ".join(command)+"\n");f.flush()
        proc=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,env=env)
    if proc.returncode:
        receipts=[load(file) for file in errors if file.exists()]
        # The second worker may report a peer transport failure after torchrun has stopped the first.
        record=next((r for r in receipts if r["error_kind"] in ("oom","spectral_numerics")),None)
        if record is None:
            record=receipts[0] if receipts else {"error_kind":"execution_error","error":f"launcher exited {proc.returncode}"}
        raise RunFailure(dict(record,log=str(log),retryable=True))
    return load(out)


def choose_operator(trials,excluded=()):
    viable=[r for r in trials if r.get("status")=="stable" and r["operator"] not in excluded]
    if not viable:raise RuntimeError("No stable spectral operator remains for this panel; inspect policy receipts")
    paired={(r["micro"],r["seed"],r["panel_order_sha256"]) for r in viable}
    if len(paired)!=1:raise ValueError("Operator measurements are not paired by microbatch and request order")
    return max(viable,key=lambda r:r["rows_per_second"])["operator"]


def policy_path(cfg):
    return Path("experiments/operator-policy")/f"{cfg['domain']}-{cfg['scale']}.json"


def operator_policy(cfg,code):
    path=policy_path(cfg)
    probe=dict(cfg,model="Spectral",variant="full",family="operator",seed=2026,
               name=f"operator-{cfg['domain']}-{cfg['scale']}")
    key=digest([probe,code])
    if path.exists():
        previously=load(path)
        if previously["fingerprint"]==key:
            if previously.get("exhausted"):raise RuntimeError(f"Both operators failed; inspect {path}")
            if previously.get("selected"):return previously
    trials=[]
    for micro in (16,8,4,2,1):
        paired=[]
        for op in OPERATORS:
            out=Path("work/operator-trials")/key/f"{op}-{micro}.json"
            if out.exists():row=load(out)
            else:
                try:row=launch(probe,"operator",micro,2,out,operator=op,key=key)
                except RunFailure as exc:
                    row=dict(exc.record,operator=op,micro=micro,status="failed")
                    trials.append(row)
                    atomic_json(path,dict(domain=cfg["domain"],scale=cfg["scale"],fingerprint=key,trials=trials))
                    if exc.kind not in ("oom","spectral_numerics"):raise
                    paired.append(row)
                    continue
            trials.append(row)
            paired.append(row)
        if any(r.get("error_kind")=="oom" for r in paired) and micro>1:continue
        try:selected=choose_operator(paired)
        except RuntimeError:
            atomic_json(path,dict(domain=cfg["domain"],scale=cfg["scale"],fingerprint=key,
                                  selected=None,exhausted=True,trials=trials))
            raise
        result=dict(domain=cfg["domain"],scale=cfg["scale"],fingerprint=key,selected=selected,
                    selected_micro=micro,trials=trials,excluded=[])
        atomic_json(path,result)
        return result
    raise RuntimeError("No stable pair at a common microbatch")


def fallback(cfg,policy,exc):
    if not policy or exc.kind!="spectral_numerics":raise exc
    excluded=sorted(set([*policy["excluded"],policy["selected"]]))
    trials=[r for r in policy["trials"] if r["micro"]==policy["selected_micro"]]
    history=[*policy.get("failures",[]),{"run":cfg["name"],"operator":policy["selected"],**exc.record}]
    changed=dict(policy,excluded=excluded,failures=history)
    try:changed["selected"]=choose_operator(trials,excluded)
    except RuntimeError:
        changed.update(selected=None,exhausted=True)
        atomic_json(policy_path(cfg),changed)
        raise exc
    atomic_json(policy_path(cfg),changed)
    raise PolicyChanged


def determine(cfg,operator,key,policy_hash):
    target=Path("work/calibration")/(key+".json")
    if target.exists():return load(target)
    out=target.with_suffix(".trial.json")
    tests=[]
    def measure(micro,workers,threads):
        try:
            v=launch(cfg,"trial",micro,workers,out,operator=operator,key=key,policy_hash=policy_hash,threads=threads)
            row=dict(v,rate=v["rows"]/v["seconds"],micro=micro,workers=workers,cpu_threads=threads)
        except RunFailure as exc:
            if exc.kind!="oom":raise
            row=dict(micro=micro,workers=workers,cpu_threads=threads,status="oom")
        tests.append(row)
    for physical in (4096,1024,256,64,16,4,1):
        measure(physical,2,4)
        if sum("rate" in v for v in tests)>=2:break
    successes=[r for r in tests if "rate" in r]
    if not successes:raise RuntimeError("Even a one-example physical microbatch did not fit")
    best=max(successes,key=lambda x:x["rate"])["micro"]
    # Resolve the factor-of-four gaps around the measured winner.
    measured={t["micro"] for t in tests}
    for neighbor in (best*2,best//2):
        if 1 <= neighbor <= cfg["global_batch"]//2 and neighbor not in measured:
            measure(neighbor,2,4)
    best=max((v for v in tests if "rate" in v),key=lambda v:v["rate"])["micro"]
    for workers,threads in ((1,2),(4,8)):
        measure(best,workers,threads)
    result=dict(selected=max((v for v in tests if "rate" in v),key=lambda v:v["rate"]),trials=tests)
    atomic_json(target,result)
    return result


def execute(cfg,code):
    policy=operator_policy(cfg,code) if cfg["model"]=="Spectral" else None
    operator=policy["selected"] if policy else None
    policy_hash=digest(policy) if policy else ""
    key=digest([cfg,code,policy_hash])
    result=Path("experiments/runs")/(cfg["name"]+".json")
    if verified(result,cfg,key):return
    smoke=Path("work/smoke")/(key+".json")
    try:
        if not smoke.exists():
            for physical in (16,8,4,2,1):
                try:
                    launch(cfg,"smoke",physical,2,smoke,operator=operator,key=key,policy_hash=policy_hash)
                    break
                except RunFailure as exc:
                    if exc.kind!="oom" or physical==1:raise
        plan=determine(cfg,operator,key,policy_hash)["selected"]
        micro=plan["micro"]
        while True:
            try:
                launch(cfg,"train",micro,plan["workers"],result,operator=operator,key=key,
                       policy_hash=policy_hash,threads=plan["cpu_threads"])
                break
            except RunFailure as exc:
                if exc.kind!="oom" or micro<=1:raise
                micro=max(1,micro//2)
                atomic_json("work/recovery.json",dict(name=cfg["name"],micro=micro,reason="training memory exhaustion"))
    except RunFailure as exc:fallback(cfg,policy,exc)
    if not verified(result,cfg,key):raise ValueError("Training receipt identity mismatch")


def main():
    from .report import publish
    for folder in ("work","experiments/runs","work/smoke"):Path(folder).mkdir(exist_ok=True,parents=True)
    codes={}
    for cfg in jobs():
        if cfg["domain"] not in codes:
            codes[cfg["domain"]]=environment_key(cfg)
        if cfg["model"]=="Spectral" and cfg["variant"]=="full":
            atomic_json("work/progress.json",dict(stage="operator-stability",name=cfg["name"],done=0,total=TOTAL))
            operator_policy(cfg,codes[cfg["domain"]])
    # Revisit earlier matched arms after changing the shared operator; their old hashes cannot pass.
    while True:
        configs=jobs()
        try:
            index=0
            while index<len(configs):
                cfg=configs[index]
                atomic_json("work/progress.json",dict(stage=cfg["family"],name=cfg["name"],done=index,total=TOTAL))
                execute(cfg,codes[cfg["domain"]])
                index+=1
                if index==PHASE_ENDS[0]:
                    base=[load(Path("experiments/runs")/(c["name"]+".json")) for c in configs[:index] if c["model"] in BASES]
                    winners={TAOBAO:max(base,key=lambda row:row["best_validation_auc"])["config"]["model"]}
                    atomic_json("experiments/validation-selection.json",winners)
                    configs=jobs(winners)
                if index in PHASE_ENDS:publish(index,configs)
        except PolicyChanged:continue
        break
    atomic_json("work/progress.json",dict(stage="complete",done=TOTAL,total=TOTAL))


if __name__=="__main__":main()
