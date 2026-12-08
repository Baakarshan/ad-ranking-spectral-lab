"""Unified binary CTR heads with pinned upstream operators and a PyTorch spectral block."""
import math
import torch
from torch import nn
import torch.nn.functional as F

from . import references


def rank_stats(h, score=None):
    with torch.no_grad(), torch.autocast(device_type=h.device.type,enabled=False):
        s = torch.linalg.svdvals(h.detach().float())
        stable = s.square().sum(-1) / s[...,0].square().clamp_min(1e-16)
        if score is None:
            return stable.mean().item(), None
        v = torch.linalg.svdvals(score.detach().float())
        p = v/v.sum(-1,keepdim=True).clamp_min(1e-16)
        ent = -(p * p.clamp_min(1e-16).log()).sum(-1)
        entropy_rank = torch.where(v.sum(-1)>0,ent.exp()/max(score.shape[-2:]),0.)
        return stable.mean().item(),entropy_rank.mean().item()


@torch.compiler.disable
def spectral_parts(h, tau, beta):
    with torch.autocast(device_type=h.device.type,enabled=False):
        # Match the reference's stopped SVD factors; gradients still reach tau and beta.
        with torch.no_grad():
            u,s,vh = torch.linalg.svd(h.detach().float(),full_matrices=False)
        values = s.clamp_min(1e-8).pow(tau.float().sigmoid())
        softened = (u*values.unsqueeze(-2))@vh
        polynomial = beta[0]+beta[1]*values+beta[2]*values.square()
        bias_vector = (u@polynomial.unsqueeze(-1))*s[:,:1,None]
        return softened.to(h.dtype),(bias_vector@bias_vector.transpose(-1,-2)).to(h.dtype)


class SpectralBlock(nn.Module):
    def __init__(self,tokens,width,cfg):
        super().__init__()
        variant = cfg["variant"]
        self.use_spectrum = variant!="no-spectrum"
        self.norm = nn.LayerNorm(width)
        self.out_norm = nn.LayerNorm(width)
        self.q = nn.Linear(width,width)
        self.k = nn.Linear(width,width)
        self.v = nn.Linear(width,width)
        if self.use_spectrum:
            self.sq = nn.Linear(width,width)
            self.sk = nn.Linear(width,width)
            self.tau = nn.Parameter(torch.zeros(()))
            self.beta = nn.Parameter(torch.tensor([0.,1.,0.]))
        self.alpha, self.gamma = cfg["alpha"],cfg["gamma"]
        self.mix = nn.Linear(tokens*width,tokens*width) if variant!="no-fullmix" else None
        self.w1 = nn.Linear(width,2*width)
        self.w2 = nn.Linear(width,2*width) if variant!="no-glu" else None
        self.w3 = nn.Linear(2*width,width)
        self.wr = nn.Linear(width,width)

    def forward(self,x,mask,diag):
        h = self.norm(x)*mask.unsqueeze(-1)
        width = x.size(-1)
        if self.use_spectrum:
            soft,poly = spectral_parts(h,self.tau,self.beta)
            score = self.q(soft)@self.k(soft).transpose(-1,-2)/math.sqrt(width)
            score = score+self.alpha*poly+self.gamma*(self.sq(h)@self.sk(h).transpose(-1,-2))/math.sqrt(width)
        else:
            score = self.q(h)@self.k(h).transpose(-1,-2)/math.sqrt(width)
        weights = score.masked_fill(~mask[:,None,:],torch.finfo(score.dtype).min).softmax(-1)
        x = (x+weights@self.v(h))*mask.unsqueeze(-1)
        if self.mix is not None:
            x = (x+self.mix(x.flatten(1)).reshape_as(x))*mask.unsqueeze(-1)
        m = self.out_norm(x)
        feed = F.gelu(self.w1(m))
        if self.w2 is not None:
            feed = feed*self.w2(m)
        z = (x+self.w3(feed)+self.wr(m))*mask.unsqueeze(-1)
        if diag is not None:
            # Remove padding before computing matrix singular values.
            pairs = [rank_stats(z[i,ok].unsqueeze(0),score[i,ok][:,ok].unsqueeze(0)) for i,ok in enumerate(mask)]
            diag.append(tuple(sum(pair[j] for pair in pairs)/len(pairs) for j in (0,1)))
        return z


class MixerBlock(nn.Module):
    def __init__(self,t,w):
        super().__init__()
        self.norm = nn.LayerNorm(w)
        self.ff = nn.ModuleList(nn.Sequential(nn.Linear(w,2*w),nn.GELU(),nn.Linear(2*w,w)) for _ in range(t))

    def forward(self,x):
        b,t,w = x.shape
        m = x.reshape(b,t,t,w//t).transpose(1,2).reshape(b,t,w)
        m = self.norm(m+x)
        return m+torch.stack([layer(m[:,i]) for i,layer in enumerate(self.ff)],1)


class Ranker(nn.Module):
    def __init__(self,panel,cfg):
        super().__init__()
        references.activate()
        from fuxictr.pytorch.layers import CrossNetV2, DIN_Attention
        self.kind = cfg["model"]
        self.fields = tuple(panel.fields)
        self.channels = tuple(panel.seq_fields)
        self.targets = tuple(panel.target_fields)
        self.separate = cfg["domain"]=="KuaiVideo_x1"
        self.length = panel.max_len*(len(self.channels) if self.separate else 1)
        self.d = d = cfg["width"]
        self.mm = bool(panel.visual_dim)
        self.mm_cross = self.mm and cfg["variant"]!="no-mm-cross" and self.kind=="Spectral"
        self.emb = nn.ModuleDict({k:nn.Embedding(panel.vocab_sizes[k],16,padding_idx=0) for k in dict.fromkeys((*self.fields,*self.channels))})
        self.hist = nn.Linear(16 if self.separate else 16*len(self.channels),d,bias=False)
        if self.separate:
            self.polarity = nn.Parameter(torch.zeros(len(self.channels),d))
            nn.init.normal_(self.polarity,std=0.02)
        else:
            self.price = nn.Linear(1,d)
        self.target = nn.Linear(16*len(self.targets),d)
        self.static_t = 7
        permutation = torch.arange(len(self.fields))
        if self.kind=="Spectral":
            permutation = torch.randperm(len(self.fields),generator=torch.Generator().manual_seed(2026))
        self.register_buffer("perm",permutation)
        group_size = math.ceil(len(self.fields)/self.static_t)
        self.group = nn.ModuleList(nn.Linear(16*group_size,d) for _ in range(self.static_t))
        self.group_size = group_size
        self.readout = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1))
        if self.mm:
            self.visual = nn.Linear(2*panel.visual_dim,d)
        if self.mm_cross:
            self.cross_visual = nn.Linear(panel.visual_dim,d,bias=False)
        self.position = nn.Parameter(torch.zeros(self.length,d))
        nn.init.normal_(self.position,std=0.01)
        depth = cfg["depth"]
        if self.kind=="DCNv2-DIN":
            self.din = DIN_Attention(embedding_dim=d,attention_units=[2*d,d],use_softmax=False)
            self.dcn = CrossNetV2(8*d,depth)
            self.deep = nn.Sequential(nn.Linear(8*d,2*d),nn.ReLU(),nn.Linear(2*d,d))
            self.fc = nn.Linear(8*d+d,1)
        elif self.kind=="RankMixer":
            self.blocks = nn.ModuleList(MixerBlock(8,d) for _ in range(depth))
        elif self.kind=="RankElastor":
            from src.UniMixer_layer import UniMixer_layer
            self.blocks = nn.ModuleList(UniMixer_layer(8,d,mixing_type=999,
                               interaction_mlp_params={"hidden_units":[d],"dropout":0.,"activation":"swiglu"}) for _ in range(depth))
        elif self.kind=="OneTrans":
            core = references.module("pinned_onetrans","OneTrans_Pytorch/main_pytorch.py")
            self.blocks = nn.ModuleList(core.OneTransBlock(8,d,4,(2*d,d),
                                      pyramid_stack_len=8+max(1,self.length//(2**i)),mask_type="paper_causal")
                                      for i in range(depth))
        elif self.kind=="HyFormer":
            core = references.module("pinned_hyformer","Hyformer_Pytorch/main_pytorch.py")
            self.hy = core.HyFormerBackbone(depth,1,1,7,d,4,2*d,encoder_type="longer")
        else:
            self.blocks = nn.ModuleList(SpectralBlock(self.length+8+int(self.mm),d,cfg) for _ in range(depth))

    def forward(self,batch,diagnostics=None):
        ids = batch["static"].long()
        hids = batch["history"].long()
        mask = hids.ne(0).any(-1)
        fields = torch.stack([self.emb[k](ids[:,i]) for i,k in enumerate(self.fields)],1)
        padded = F.pad(fields[:,self.perm],(0,0,0,7*self.group_size-len(self.fields)))
        fs = padded.reshape(len(ids),7,-1)
        static = torch.stack([layer(fs[:,i]) for i,layer in enumerate(self.group)],1)
        channel_vectors = [self.emb[k](hids[:,:,i]) for i,k in enumerate(self.channels)]
        if self.separate:
            seq = torch.cat([self.hist(v)+self.polarity[i] for i,v in enumerate(channel_vectors)],1)
            mask = torch.cat([hids[:,:,i].ne(0) for i in range(len(self.channels))],1)
        else:
            seq = self.hist(torch.cat(channel_vectors,-1))
            price = batch["price"].float().reshape(-1,1)
            static = static+self.price(price.sign()*price.abs().log1p())[:,None]
        seq = (seq+self.position)*mask.unsqueeze(-1)
        target = self.target(torch.cat([fields[:,self.fields.index(k)] for k in self.targets],-1))
        if self.mm:
            a,b = batch["visual_target"].float(),batch["visual_history_mean"].float()
            target = target+self.visual(torch.cat([a,b],-1))

        if self.kind=="DCNv2-DIN":
            pool = self.din(target,seq,mask)
            x0 = torch.cat([static,(target+pool)[:,None]],1).flatten(1)
            if diagnostics is None:
                x = self.dcn(x0)
            else:
                x = x0
                for layer in self.dcn.cross_layers:
                    x = x+x0*layer(x)
                    diagnostics.append(rank_stats(x.reshape(len(ids),8,-1)))
            return self.fc(torch.cat([x,self.deep(x0)],-1)).squeeze(-1)
        if self.kind in ("RankMixer","RankElastor"):
            scores = (seq*target[:,None]).sum(-1)/math.sqrt(self.d)
            weights = scores.masked_fill(~mask,-1e4).softmax(-1)*mask
            pool = (weights.unsqueeze(-1)*seq).sum(1)
            x = torch.cat([static,(target+pool)[:,None]],1)
            for layer in self.blocks:
                x = layer(x)
                if diagnostics is not None:
                    diagnostics.append(rank_stats(x))
        elif self.kind=="HyFormer":
            q = target + seq.sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
            queries = [q[:,None]]
            for layer in self.hy.layers:
                queries,static,_,_,x = layer(queries,static,[seq],[mask])
                if diagnostics is not None:
                    diagnostics.append(rank_stats(x))
        else:
            components = [seq,static,target[:,None]]
            valid = F.pad(mask,(0,8),value=True)
            if self.kind=="Spectral" and self.mm:
                cross = self.cross_visual(a*b) if self.mm_cross else torch.zeros_like(target)
                components.append(cross[:,None])
                valid = F.pad(valid,(0,1),value=self.mm_cross)
            x = torch.cat(components,1)
            for layer in self.blocks:
                if self.kind=="Spectral":
                    x = layer(x,valid,diagnostics)
                else:
                    previous=x
                    x=layer(previous)
                    if diagnostics is not None:
                        cma=layer.cma
                        norm=layer.rms_0(previous)
                        query=norm[:,-x.size(1):,:]
                        k,q,_=cma.cal_mix_param_kqv((norm,query,norm))
                        score=cma.split_heads(q)@cma.split_heads(k).transpose(-1,-2)/math.sqrt(cma.depth)
                        # The normalized singular entropy is defined on the valid
                        # query-query principal square of the pyramidal score map.
                        valid_queries=valid[:,-x.size(1):]
                        square=score[:,:,:,-x.size(1):]
                        values=[rank_stats(x[i,ok].unsqueeze(0),square[i,:,ok][:,:,ok]) for i,ok in enumerate(valid_queries)]
                        diagnostics.append(tuple(sum(v[j] for v in values)/len(values) for j in (0,1)))
                        valid=valid_queries
            x = x[:,self.length:self.length+8] if self.kind=="Spectral" else x[:,-8:]
        return self.readout(x.mean(1)).squeeze(-1)
