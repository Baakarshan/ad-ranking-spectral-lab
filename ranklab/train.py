"""Two-card training at a fixed global batch with validation-only checkpoint selection."""
import argparse
import concurrent.futures
import contextlib
import gc
import json
import math
import os
import subprocess
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score

from .io import atomic_json
from .metrics import one_task
from .models import Ranker


def atomic_save(path, value):
    tmp = path.with_suffix(".writing")
    with tmp.open("wb") as f:
        torch.save(value,f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


def move(batch, device):
    return {k:torch.as_tensor(v).to(device,non_blocking=True) for k,v in batch.items()}


def load_batches(panel,split,indices,size,workers):
    def load(i):
        return panel.batch(split,indices[i:i+size])
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        positions = iter(range(0,len(indices),size))
        pending = []
        for _ in range(workers):
            i=next(positions,None)
            if i is not None:
                pending.append(pool.submit(load,i))
        while pending:
            future = pending.pop(0)
            i=next(positions,None)
            if i is not None:
                pending.append(pool.submit(load,i))
            yield future.result()


def cosine(step,total):
    warm = max(1,math.ceil(total*.05))
    if step < warm:
        return (step+1)/warm
    return (1+math.cos(math.pi*(step-warm)/max(1,total-warm)))/2


def evaluate(model,panel,cfg,split,rank,world,device,micro,workers,folder,smoke=False):
    count = min(512,panel.sizes[split]) if smoke else panel.sizes[split]
    start = count*rank//world
    stop = count*(rank+1)//world
    indices = np.arange(start,stop) if not smoke else np.random.default_rng(2026).choice(panel.sizes[split],count,replace=False)[start:stop]
    dtype = np.dtype([("p","<f4"),("y","u1"),("u","<i8")])
    shard = folder/f"{split}-{rank}.npy"
    output = np.lib.format.open_memmap(shard,mode="w+",shape=(len(indices),),dtype=dtype)
    cur = 0
    model.eval()
    with torch.inference_mode():
        for cpu in load_batches(panel,split,indices,micro,workers):
            batch = move(cpu,device)
            with torch.autocast("cuda",torch.bfloat16,enabled=device.type=="cuda"):
                pred = model(batch)
            prob = torch.sigmoid(pred.float()).cpu().numpy().reshape(-1)
            n = len(prob)
            output["p"][cur:cur+n] = prob
            output["u"][cur:cur+n] = torch.as_tensor(cpu["user"]).reshape(-1).numpy()
            output["y"][cur:cur+n] = torch.as_tensor(cpu["label"]).reshape(-1).numpy()
            cur += n
    if cur!=len(indices):
        raise RuntimeError("evaluation shard coverage mismatch")
    output.flush()
    del output
    if world>1:
        dist.barrier()
    metrics = None
    if rank==0:
        merged = np.concatenate([np.load(folder/f"{split}-{r}.npy",mmap_mode="r") for r in range(world)])
        if len(merged)!=count:
            raise RuntimeError("evaluation count differs from official split")
        if split=="valid":
            metrics = {"auc":float(roc_auc_score(merged["y"],merged["p"])),"rows":count}
        else:
            metrics = one_task(merged["y"],merged["p"],merged["u"])
        for r in range(world):
            (folder/f"{split}-{r}.npy").unlink()
    shared = [metrics]
    if world>1:
        dist.broadcast_object_list(shared,src=0)
    return shared[0]


def audit(model,panel,cfg,micro,device):
    n=min(64,panel.sizes["test"])
    # Identical label-blind audit sample for every model.
    idx=np.random.default_rng(765).choice(panel.sizes["test"],n,replace=False)
    results=[]
    with torch.inference_mode():
        for start in range(0,n,8):
            b=move(panel.batch("test",idx[start:start+8]),device)
            values=[]
            with torch.autocast("cuda",torch.bfloat16,enabled=device.type=="cuda"):
                model(b,diagnostics=values)
            results.append(values)
    traces = []
    for layer in range(len(results[0])):
        e,f = zip(*(row[layer] for row in results))
        traces.append({"layer":layer+1,"erank":float(np.mean(e)),"ferank":None if f[0] is None else float(np.mean(f))})
    return {"rows":n,"seed":765,"layers":traces}


def bench(model,panel,device):
    records=[]
    model.eval()
    with torch.inference_mode():
        for mode in ("eager","compiled"):
            net = model if mode=="eager" else torch.compile(model,dynamic=False)
            for size in (1,64,512):
                b=move(panel.batch("test",np.arange(size)%panel.sizes["test"]),device)
                try:
                    with torch.autocast("cuda",torch.bfloat16):
                        for _ in range(4):
                            net(b)
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        times=[]
                        for _ in range(20):
                            begin=time.perf_counter()
                            net(b)
                            torch.cuda.synchronize()
                            times.append((time.perf_counter()-begin)*1000)
                    records.append({"batch":size,"mode":mode,"p50_ms":float(np.median(times)),
                                    "p95_ms":float(np.percentile(times,95)),"peak_bytes":torch.cuda.max_memory_allocated()})
                except (torch.OutOfMemoryError,torch._dynamo.exc.BackendCompilerFailed) as exc:
                    torch.cuda.empty_cache()
                    records.append({"batch":size,"mode":mode,"error":type(exc).__name__})
    # count supported forward operators; decomposition and elementwise ops may be uncounted
    batch=move(panel.batch("test",np.array([0])),device)
    with torch.inference_mode(),torch.autocast("cuda",torch.bfloat16),torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as prof:
        model(batch)
    return {"latency":records,"profiled_flops_per_request":sum(e.flops for e in prof.key_averages()),"flop_scope":"PyTorch profiler supported operators"}


def main():
    from .dataset import Panel
    parser=argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--mode",choices=["smoke","trial","train"],default="train")
    parser.add_argument("--micro",type=int,required=True)
    parser.add_argument("--workers",type=int,required=True)
    parser.add_argument("--out",required=True)
    args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    rank=int(os.environ.get("LOCAL_RANK",0))
    world=int(os.environ.get("WORLD_SIZE",1))
    device=torch.device("cuda",rank)
    torch.cuda.set_device(device)
    if world>1:
        dist.init_process_group("nccl",device_id=device,timeout=timedelta(hours=2))
    try:
        run(args,cfg,Panel(cfg["domain"]),rank,world,device)
    finally:
        if world>1:
            dist.destroy_process_group()


def run(args,cfg,panel,rank,world,device):
    torch.set_num_threads(max(1,int(os.getenv("RANKLAB_CPU_THREADS","4"))))
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed(cfg["seed"])
    torch.set_float32_matmul_precision("high")
    mode=args.mode
    folder=Path("work/runs")/cfg["name"]/mode
    folder.mkdir(parents=True,exist_ok=True)
    model=Ranker(panel,cfg).to(device)
    net=DistributedDataParallel(model,device_ids=[rank],gradient_as_bucket_view=True,find_unused_parameters=True) if world>1 else model
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=1e-5,fused=True)
    total=panel.sizes["train"]
    global_bs=cfg["global_batch"] if mode!="smoke" else 64
    # Smoke checks optimizer/backprop on a real, reproducible 4096-row split.
    size = min(total,4096) if mode=="smoke" else total
    steps = math.ceil(size/global_bs)
    if mode=="trial":
        steps=min(steps,8)
    begin_epoch=begin_step=0
    best=-1.
    stale=0
    history=[]
    train_time=0.
    current=folder/"resume.pt"
    if mode=="train" and current.exists():
        state=torch.load(current,map_location="cpu",weights_only=False)
        if state["config"]!=cfg:
            raise RuntimeError("checkpoint configuration mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["opt"])
        begin_epoch,begin_step=state["next"]
        best,stale,history,train_time=state["stats"]
        del state
    fixed_signal = None
    def fixed_train_loss():
        model.eval()
        chosen = np.random.default_rng(2026).choice(size,min(128,size),replace=False)
        losses = []
        with torch.inference_mode(), torch.autocast("cuda",torch.bfloat16):
            for j in range(0,len(chosen),args.micro):
                sample=move(panel.batch("train",chosen[j:j+args.micro]),device)
                z=model(sample)
                losses.extend(F.binary_cross_entropy_with_logits(z.float(),sample["label"].reshape(-1).float(),reduction="none").tolist())
        return float(np.mean(losses))
    if mode=="smoke":
        fixed_signal=fixed_train_loss()
    iterations=0
    losses=[]
    measured_rows=0
    measure_start=None
    smoke_epochs=math.ceil(100/steps)
    for epoch in range(begin_epoch,cfg["max_epochs"] if mode=="train" else (smoke_epochs if mode=="smoke" else 1)):
        if stale>=cfg["patience"]:
            break
        net.train()
        order=np.random.default_rng(np.random.SeedSequence([cfg["seed"],epoch])).permutation(size)
        first=begin_step if epoch==begin_epoch else 0
        global_order=order[first*global_bs:steps*global_bs]
        # Each rank sees every 'world'-th row of the global batch. The final tail
        # pads only numerical work with zero weight; no extra row contributes.
        local=global_order[rank::world]
        if len(global_order)%global_bs and len(global_order)%global_bs<=rank:
            local=np.append(local,order[0])
        cpu_stream=load_batches(panel,"train",local,global_bs//world,args.workers)
        segment=time.perf_counter()
        for step,cpu in enumerate(cpu_stream,first):
            count=min(global_bs,size-step*global_bs)
            n=max(0,(count-1-rank)//world+1)
            physical=math.ceil(count/world)
            b=move(cpu,device)
            optimizer.zero_grad(set_to_none=True)
            loss_sum=0.
            for start in range(0,physical,args.micro):
                stop=min(n,start+args.micro)
                used=max(0,stop-start)
                sl=slice(start,stop) if used else slice(0,1)
                part={k:v[sl] for k,v in b.items()}
                sync=start+args.micro>=physical
                ctx=contextlib.nullcontext() if world==1 or sync else net.no_sync()
                with ctx:
                    with torch.autocast("cuda",torch.bfloat16):
                        logits=net(part)
                    loss=F.binary_cross_entropy_with_logits(logits.float(),part["label"].reshape(-1).float(),reduction="sum")
                    (loss*(world/count if used else 0.)).backward()
                    loss_sum += float(loss.detach()) if used else 0.
            # Smoke checks whether the chosen architecture can learn on a fixed minibatch panel.
            lr=cfg["lr"]*(cosine(epoch*steps+step,cfg["max_epochs"]*steps) if mode=="train" else 1.)
            for group in optimizer.param_groups:
                group["lr"]=lr
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            if mode=="smoke":
                losses.append(loss_sum/max(1,n))
            iterations+=1
            if mode=="trial" and iterations==2:
                torch.cuda.synchronize()
                if world>1: dist.barrier()
                measure_start=time.perf_counter()
            elif mode=="trial" and iterations>2:
                measured_rows+=count
            if rank==0 and (step%20==0 or step+1==steps):
                atomic_json("work/current.json",{"stage":mode,"name":cfg["name"],"epoch":epoch+1,"done":step+1,"total":steps,"global_batch":global_bs,"physical_batch":args.micro,"cpu_prefetch_workers_per_rank":args.workers,"cards":world})
            if mode=="train" and (step+1)%400==0 and step+1<steps:
                if rank==0:
                    atomic_save(current,{"config":cfg,"model":model.state_dict(),"opt":optimizer.state_dict(),"next":[epoch,step+1],
                                         "stats":[best,stale,history,train_time+time.perf_counter()-segment]})
                if world>1: dist.barrier()
            if mode=="smoke" and iterations>=100: break
        torch.cuda.synchronize()
        if world>1: dist.barrier()
        train_time+=time.perf_counter()-segment
        if mode=="trial":
            if rank==0:
                atomic_json(args.out,{"rows":measured_rows,"seconds":time.perf_counter()-measure_start,"micro":args.micro,"workers":args.workers,"cards":world})
            return
        if mode=="smoke":
            if iterations<100: continue
            stats=evaluate(model,panel,cfg,"valid",rank,world,device,args.micro,args.workers,folder,smoke=True)
            final_signal=fixed_train_loss()
            if not np.isfinite(final_signal) or final_signal>=fixed_signal:
                raise RuntimeError(f"smoke did not reduce fixed-panel training loss: {fixed_signal} -> {final_signal}")
            if rank==0:
                trace=audit(model,panel,cfg,args.micro,device)
                if not np.isfinite(losses).all():
                    raise RuntimeError("nonfinite smoke loss")
                atomic_json(args.out,{"steps":iterations,"fixed_panel_initial_bce":fixed_signal,"fixed_panel_final_bce":final_signal,"initial_mean_loss":float(np.mean(losses[:10])),"final_mean_loss":float(np.mean(losses[-10:])),"validation":stats,"rank_trace":trace})
            return
        validation=evaluate(model,panel,cfg,"valid",rank,world,device,args.micro,args.workers,folder)
        improved=validation["auc"]>best
        stale=0 if improved else stale+1
        best=max(best,validation["auc"])
        history.append(dict(epoch=epoch+1,validation=validation,cumulative_training_seconds=train_time))
        if rank==0:
            if improved: atomic_save(folder/"best.pt",model.state_dict())
            atomic_save(current,{"config":cfg,"model":model.state_dict(),"opt":optimizer.state_dict(),"next":[epoch+1,0],"stats":[best,stale,history,train_time]})
        if world>1: dist.barrier()
    # Release references to the last training graph, data and DDP buckets.
    if iterations:
        del b, part, cpu, logits, loss
    del net, optimizer
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    model.load_state_dict(torch.load(folder/"best.pt",map_location="cpu",weights_only=True))
    test=evaluate(model,panel,cfg,"test",rank,world,device,args.micro,args.workers,folder)
    if rank==0:
        trace=audit(model,panel,cfg,args.micro,device)
        latency=bench(model,panel,device) if cfg["seed"]==2026 else None
        params=sum(p.numel() for p in model.parameters())
        emb=sum(p.numel() for p in model.emb.parameters())
        rec={"config":cfg,"commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"data_rows":panel.sizes,
             "best_validation_auc":best,"history":history,"test":test,"rank_trace":trace,"efficiency":latency,
             "training_seconds":train_time,"parameters":params,"dense_parameters":params-emb,
             "micro":args.micro,"cpu_workers":args.workers,"cards":world,"precision":"bf16 forward, fp32 BCE and SVD",
             "torch":torch.__version__,"gpu":torch.cuda.get_device_name(device),"complete":True}
        atomic_json(args.out,rec)
        (folder/"best.pt").unlink()
        current.unlink()
    if world>1: dist.barrier()


if __name__=="__main__":
    main()
