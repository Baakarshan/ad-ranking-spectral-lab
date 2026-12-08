"""Two-card training at a fixed global batch with validation-only checkpoint selection."""
import argparse
import concurrent.futures
import contextlib
import gc
import hashlib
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
    dtype = np.dtype([("logit","<f4"),("y","u1"),("u","<i8")])
    shard = folder/f"{split}-{rank}.npy"
    output = np.lib.format.open_memmap(shard,mode="w+",shape=(len(indices),),dtype=dtype)
    cur = 0
    model.eval()
    with torch.inference_mode():
        for cpu in load_batches(panel,split,indices,micro,workers):
            batch = move(cpu,device)
            with torch.autocast("cuda",torch.bfloat16,enabled=device.type=="cuda"):
                pred = model(batch)
            logits = pred.float().cpu().numpy().reshape(-1)
            n = len(logits)
            output["logit"][cur:cur+n] = logits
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
            metrics = {"auc":float(roc_auc_score(merged["y"],merged["logit"])),"rows":count}
        else:
            metrics = one_task(merged["y"],merged["logit"],merged["u"],from_logits=True)
        for r in range(world):
            (folder/f"{split}-{r}.npy").unlink()
    shared = [metrics]
    if world>1:
        dist.broadcast_object_list(shared,src=0)
    return shared[0]


def audit(model,panel,cfg,micro,device,split="test"):
    n=min(64,panel.sizes[split])
    # Identical label-blind audit sample for every model.
    idx=np.random.default_rng(765).choice(panel.sizes[split],n,replace=False)
    results=[]
    with torch.inference_mode():
        # A missing history spectrum is an item-level observation. Aggregate only observed rows.
        for start in range(n):
            b=move(panel.batch(split,idx[start:start+1]),device)
            values=[]
            with torch.autocast("cuda",torch.bfloat16,enabled=device.type=="cuda"):
                model(b,diagnostics=values)
            results.append(values)
    traces = []
    for layer in range(len(results[0])):
        e,f = zip(*(row[layer] for row in results))
        observed=[v for v in f if v is not None]
        traces.append({"layer":layer+1,"erank":float(np.mean(e)),"ferank":float(np.mean(observed)) if observed else None,
                       "ferank_rows":len(observed)})
    scope="history" if cfg["model"]=="Spectral" else "model-specific"
    return {"rows":n,"seed":765,"layers":traces,"score_scope":scope,"split":split}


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


class SpectralNumerics(RuntimeError):
    pass


def failure_kind(exc):
    if isinstance(exc,torch.OutOfMemoryError):
        return "oom"
    if isinstance(exc,(SpectralNumerics,torch.linalg.LinAlgError)):
        return "spectral_numerics"
    if "failed to converge" in str(exc).lower() and any(s in str(exc).lower() for s in ("svd","eig","linalg")):
        return "spectral_numerics"
    return "execution_error"


def gradient_check(model):
    missing=[]
    parameters=[]
    for name,param in model.named_parameters():
        if param.requires_grad:
            if param.grad is None:missing.append(name)
            else:parameters.append((name,param.grad))
    if missing:raise RuntimeError("Unused trainable parameters: "+", ".join(missing))
    # One scalar norm per parameter avoids duplicating giant embedding tables on the GPU.
    values=torch.stack(torch._foreach_norm([g for _,g in parameters],float("inf")))
    bad=~torch.isfinite(values)
    if bool(bad.any()):
        names=[parameters[i][0] for i in bad.nonzero().flatten().tolist()]
        raise SpectralNumerics("Nonfinite gradients: "+", ".join(names))


def padding_mask(history,domain):
    if domain=="KuaiVideo_x1":
        # The two histories are concatenated as separate token sequences in the model.
        return history.eq(0).transpose(1,2).flatten(1)
    return ~history.ne(0).any(-1)


def padding_order(panel,seed,micro,world,domain=None):
    """Deterministic train-only panel; at least one natural padded row in every rank's update."""
    rng=np.random.default_rng(seed)
    n=panel.sizes["train"]
    total=100*micro*world
    order=rng.choice(n,total,replace=total>n).reshape(100,world,micro)
    padded=[]
    for offset in range(0,n,256):
        # Blocks span a permutation of row indices without a full panel materialization.
        ids=(np.arange(offset,min(n,offset+256))+seed)%n
        histories=panel.batch("train",ids)["history"]
        if panel.seq_fields and getattr(panel,"fields",None):
            mask=padding_mask(histories,domain).any(1)
        else:
            raise ValueError("Missing history feature declarations")
        padded.extend(ids[mask.numpy()].tolist())
        if len(padded)>=100*world:break
    if not padded:raise ValueError("Train split has no naturally padded history")
    order[:,:,0]=rng.choice(padded,100*world,replace=len(padded)<100*world).reshape(100,world)
    return order


def operator_probe(model,net,optimizer,panel,args,cfg,rank,world,device):
    order=padding_order(panel,cfg["seed"],args.micro,world,cfg.get("domain"))
    local=order[:,rank,:].reshape(-1)
    digest=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()
    expected=100*args.micro*world
    record={"operator":args.operator,"seed":cfg["seed"],"micro":args.micro,"workers":args.workers,
            "cpu_threads":torch.get_num_threads(),"global_batch":args.micro*world,"formal_global_batch":cfg["global_batch"],
            "panel_order_sha256":digest,"steps":0,"rows":0,"steps_with_padding":0,"pad_positions":0}
    cuda=device.type=="cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    if world>1:dist.barrier()
    begin=time.perf_counter()
    try:
        for batch in load_batches(panel,"train",local,args.micro,args.workers):
            values=move(batch,device)
            pad=int(padding_mask(batch["history"],cfg.get("domain")).sum())
            if not pad:raise ValueError("Operator audit batch lost natural padding")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type,torch.bfloat16,enabled=cuda):
                preds=net(values)
            loss=F.binary_cross_entropy_with_logits(preds.float(),values["label"].float().reshape(-1))
            if not bool(torch.isfinite(loss)):raise SpectralNumerics("Nonfinite operator training loss")
            loss.backward()
            gradient_check(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            record["steps"]+=1
            record["pad_positions"]+=pad
            record["steps_with_padding"]+=1
            record["rows"]+=len(preds)
            if rank==0 and record["steps"]%10==0 and device.type=="cuda":
                atomic_json("work/current.json",dict(stage="operator-stability",name=cfg["name"],
                           operator=args.operator,done=record["steps"],total=100,physical_batch=args.micro,cards=world))
        if cuda:torch.cuda.synchronize(device)
        seconds=time.perf_counter()-begin
        measure=torch.tensor([seconds,torch.cuda.max_memory_allocated(device) if cuda else 0],device=device,dtype=torch.float64)
        counts=torch.tensor([record["rows"],record["pad_positions"]],device=device,dtype=torch.long)
        if world>1:
            dist.all_reduce(measure,op=dist.ReduceOp.MAX)
            dist.all_reduce(counts)
        if record["steps"]!=100 or int(counts[0])!=expected:raise ValueError("Incomplete paired stability trial")
        record.update(status="stable",rows=int(counts[0]),pad_positions=int(counts[1]),seconds=float(measure[0]),
                      peak_bytes=int(measure[1]),rows_per_second=expected/float(measure[0]),cards=world,
                      checked_trainable_parameters=sum(p.requires_grad for p in model.parameters()))
        if rank==0:atomic_json(args.out,record)
    except Exception as exc:
        record.update(status="failed",error_kind=failure_kind(exc),error=str(exc),rank=rank,
                      seconds=time.perf_counter()-begin,peak_bytes=torch.cuda.max_memory_allocated(device) if cuda else 0)
        atomic_json(str(args.out)+f".rank{rank}.error.json",record)
        raise


def main():
    from .dataset import Panel
    parser=argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--mode",choices=["smoke","trial","train","operator"],default="train")
    parser.add_argument("--micro",type=int,required=True)
    parser.add_argument("--workers",type=int,required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--operator",choices=("sequence-gram","pool-sdpa"))
    parser.add_argument("--fingerprint",required=True)
    parser.add_argument("--policy-hash",default="")
    args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    rank=int(os.environ.get("LOCAL_RANK",0))
    world=int(os.environ.get("WORLD_SIZE",1))
    device=torch.device("cuda",rank)
    torch.cuda.set_device(device)
    if world>1:
        dist.init_process_group("nccl",device_id=device,timeout=timedelta(minutes=10))
    try:
        run(args,cfg,Panel(cfg["domain"]),rank,world,device)
    except Exception as exc:
        path=Path(str(args.out)+f".rank{rank}.error.json")
        if not path.exists():
            atomic_json(path,dict(status="failed",rank=rank,error_kind=failure_kind(exc),error=str(exc),
                                  operator=args.operator,mode=args.mode))
        raise
    else:
        if world>1 and dist.is_initialized():dist.destroy_process_group()


def run(args,cfg,panel,rank,world,device):
    torch.set_num_threads(max(1,int(os.getenv("RANKLAB_CPU_THREADS","4"))))
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed(cfg["seed"])
    torch.set_float32_matmul_precision("high")
    mode=args.mode
    folder=Path("work/runs")/cfg["name"]/args.fingerprint/mode
    folder.mkdir(parents=True,exist_ok=True)
    model_cfg=dict(cfg,operator=args.operator) if args.operator else cfg
    model=Ranker(panel,model_cfg).to(device)
    net=DistributedDataParallel(model,device_ids=[rank],gradient_as_bucket_view=True,find_unused_parameters=True) if world>1 else model
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=1e-5,fused=True)
    if mode=="operator":
        operator_probe(model,net,optimizer,panel,args,cfg,rank,world,device)
        return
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
            try:
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            except RuntimeError as exc:
                if args.operator and "non-finite" in str(exc).lower():
                    raise SpectralNumerics("Nonfinite gradient norm during "+mode) from exc
                raise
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
            seconds=time.perf_counter()-measure_start
            local=[torch.cuda.max_memory_allocated(device),torch.cuda.max_memory_reserved(device)]
            peaks=[local]
            if world>1:
                peaks=[None]*world
                dist.all_gather_object(peaks,local)
            if rank==0:
                atomic_json(args.out,{"rows":measured_rows,"seconds":seconds,"micro":args.micro,"workers":args.workers,
                                     "cards":world,"allocated_peak_bytes_by_rank":[v[0] for v in peaks],
                                     "reserved_peak_bytes_by_rank":[v[1] for v in peaks]})
            return
        if mode=="smoke":
            if iterations<100: continue
            stats=evaluate(model,panel,cfg,"valid",rank,world,device,args.micro,args.workers,folder,smoke=True)
            final_signal=fixed_train_loss()
            if not np.isfinite(final_signal) or final_signal>=fixed_signal:
                raise RuntimeError(f"smoke did not reduce fixed-panel training loss: {fixed_signal} -> {final_signal}")
            if rank==0:
                trace=audit(model,panel,cfg,args.micro,device,split="valid")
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
    # Exclusive compile/latency work can exceed the communication timeout. Both ranks have their metrics.
    if world>1:dist.destroy_process_group()
    if rank==0:
        trace=audit(model,panel,cfg,args.micro,device)
        latency=bench(model,panel,device) if cfg["seed"]==2026 else None
        params=sum(p.numel() for p in model.parameters())
        emb=sum(p.numel() for p in model.emb.parameters())
        rec={"config":cfg,"commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"data_rows":panel.sizes,
             "best_validation_auc":best,"history":history,"test":test,"rank_trace":trace,"efficiency":latency,
             "training_seconds":train_time,"parameters":params,"dense_parameters":params-emb,
             "micro":args.micro,"cpu_workers":args.workers,"cpu_threads":torch.get_num_threads(),
             "operator":args.operator,"operator_policy_sha256":args.policy_hash,"protocol_sha256":args.fingerprint,
             "cards":world,"precision":"bf16 forward, fp32 BCE and SVD",
             "torch":torch.__version__,"gpu":torch.cuda.get_device_name(device),"complete":True}
        atomic_json(args.out,rec)
        (folder/"best.pt").unlink()
        current.unlink()


if __name__=="__main__":
    main()
