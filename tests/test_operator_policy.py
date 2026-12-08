import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ranklab.run import PolicyChanged, RunFailure, choose_operator, digest, fallback, verified
from ranklab.train import SpectralNumerics, failure_kind, gradient_check, operator_probe, padding_order, padding_mask


class Panel:
    sizes = {"train": 250}
    fields = ["item"]
    seq_fields = ["item"]

    @staticmethod
    def batch(split,ids):
        assert split=="train"
        ids=torch.as_tensor(ids)
        history=torch.stack([ids%5+1,(ids%3!=0).long()],1)[:,:,None]
        return {"history":history,"label":(ids%2).float()}


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer=torch.nn.Linear(2,1)

    def forward(self,batch):
        return self.layer(batch["history"][:,:,0].float()).squeeze(1)


def test_domain_specific_history_padding():
    history=torch.tensor([[[3,0],[0,2]]])
    assert not padding_mask(history,"TaobaoAd_x1").any()
    assert int(padding_mask(history,"KuaiVideo_x1").sum())==2


def test_two_operators_use_same_order_and_check_100_steps(tmp_path):
    p=Panel()
    baseline=padding_order(p,2026,2,2)
    assert np.array_equal(baseline,padding_order(p,2026,2,2))
    assert (baseline[:,:,0]%3==0).all() and baseline.shape==(100,2,2)
    receipts=[]
    for op in ["sequence-gram","pool-sdpa"]:
        torch.manual_seed(2026)
        model=Toy()
        args=SimpleNamespace(operator=op,workers=1,micro=2,out=tmp_path/(op+".json"))
        operator_probe(model,model,torch.optim.SGD(model.parameters(),lr=.01),p,args,
                       {"seed":2026,"global_batch":8192},0,1,torch.device("cpu"))
        receipts.append(json.loads(args.out.read_text()))
    assert receipts[0]["panel_order_sha256"]==receipts[1]["panel_order_sha256"]
    assert all(s["steps"]==s["steps_with_padding"]==100 and s["rows"]==200 and s["pad_positions"]>=100
               and s["rows_per_second"]>0 and s["formal_global_batch"]==8192 for s in receipts)
    receipts[0]["rows_per_second"]=1
    receipts[1]["rows_per_second"]=2
    assert choose_operator(receipts)=="pool-sdpa"
    receipts[1]["panel_order_sha256"]="changed"
    with pytest.raises(ValueError):choose_operator(receipts)


def test_failure_class_and_shared_policy_invalidates_previous_rows(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    p=torch.nn.Linear(2,1)
    p(torch.ones(1,2)).sum().backward()
    p.weight.grad[0,0]=torch.nan
    with pytest.raises(SpectralNumerics):gradient_check(p)
    assert failure_kind(RuntimeError("missing shard"))=="execution_error"
    assert failure_kind(torch.linalg.LinAlgError("decomposition failed"))=="spectral_numerics"
    spec={"domain":"test","name":"job","scale":"base"}
    trial=dict(micro=2,seed=2026,status="stable",panel_order_sha256="abc")
    policy=dict(selected="sequence-gram",selected_micro=2,excluded=[],trials=[
        dict(trial,operator="sequence-gram",rows_per_second=5),dict(trial,operator="pool-sdpa",rows_per_second=4)])
    old=digest(policy)
    run=tmp_path/"job.json"
    run.write_text(json.dumps(dict(complete=True,config=spec,protocol_sha256=old)))
    with pytest.raises(PolicyChanged):
        fallback(spec,policy,RunFailure(dict(error_kind="spectral_numerics",error="eigh")))
    revised=json.loads((tmp_path/"experiments/operator-policy/test-base.json").read_text())
    assert revised["selected"]=="pool-sdpa" and revised["excluded"]==["sequence-gram"]
    assert not verified(run,spec,digest(revised))
    with pytest.raises(RunFailure):
        fallback(spec,revised,RunFailure(dict(error_kind="execution_error",error="network")))


def test_nonfinite_receipt_preserves_progress(tmp_path):
    model=Toy()
    model.layer.weight.data.fill_(torch.nan)
    args=SimpleNamespace(operator="sequence-gram",workers=1,micro=2,out=tmp_path/"bad.json")
    with pytest.raises(SpectralNumerics):
        operator_probe(model,model,torch.optim.SGD(model.parameters(),lr=.01),Panel(),args,
                       {"seed":2026,"global_batch":8192},0,1,torch.device("cpu"))
    failed=json.loads((tmp_path/"bad.json.rank0.error.json").read_text())
    assert failed["steps"]==0 and failed["error_kind"]=="spectral_numerics" and failed["seconds"]>0


def test_native_ranker_runs_100_optimization_steps_per_operator(tmp_path):
    from ranklab.models import Ranker
    class RealPanel(Panel):
        fields=["user_id","item_id","cate"]
        seq_fields=["item_id","item_id"]
        target_fields=["item_id","item_id"]
        max_len=4
        vocab_sizes={"user_id":17,"item_id":23,"cate":14}
        visual_dim=0
        def batch(self,split,indices):
            n=torch.as_tensor(indices)
            h=(n[:,None,None]+torch.arange(4)[None,:,None]+torch.arange(2)[None,None,:])%20+1
            h[:,-1]=0
            return dict(history=h,static=torch.stack([n%15+1,n%20+1,n%12+1],1),label=(n%2).float(),price=n.float())
    panel=RealPanel()
    for op in ("sequence-gram","pool-sdpa"):
        torch.manual_seed(2026)
        cfg=dict(model="Spectral",domain="TaobaoAd_x1",variant="full",operator=op,width=16,depth=1,
                 alpha=.0005,gamma=.5,seed=2026,global_batch=8192)
        model=Ranker(panel,cfg)
        args=SimpleNamespace(operator=op,workers=1,micro=2,out=tmp_path/(op+".json"))
        operator_probe(model,model,torch.optim.AdamW(model.parameters(),lr=.001),panel,args,
                       cfg,0,1,torch.device("cpu"))
        assert json.loads(args.out.read_text())["steps"]==100
