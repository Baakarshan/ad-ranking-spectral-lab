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


@torch.compiler.disable
def gram_spectral_parts(history, mask, tau, beta):
    """FP32 EVD of the history Gram. Autograd reaches history through eigenpairs."""
    with torch.autocast(device_type=history.device.type, enabled=False):
        h = history.float().masked_fill(~mask[:, :, None], 0.)
        gram = h @ h.transpose(1, 2)
        # Isolate padding with distinct negative eigenvalues outside the PSD
        # spectrum. Every active-active entry stays the exact Gram product.
        holes = -torch.arange(1, h.size(1)+1, device=h.device, dtype=h.dtype)
        gram = gram + torch.diag_embed(holes * (~mask))
        eigenvalues, u = torch.linalg.eigh(gram)
        valid_mode = torch.arange(h.size(1), device=h.device) >= (~mask).sum(1,keepdim=True)
        sigma = eigenvalues.clamp_min(1e-12).sqrt()
        power = sigma.pow(tau.float().sigmoid())
        gain = (power / sigma) * valid_mode
        soft = ((u * gain[:,None]) @ u.transpose(1,2)) @ h

        # The reference polynomial contains cross-eigenvector terms. Orient
        # each eigenvector by its largest-magnitude entry for a fixed sign.
        anchors = u.gather(1, u.abs().argmax(1,keepdim=True)).sign()
        poly = (beta[0] + beta[1]*power + beta[2]*power.square()) * valid_mode
        vector = ((u * anchors) @ poly.unsqueeze(-1)) * sigma[:,-1:,None]
        bias = vector @ vector.transpose(1,2)
        return soft.to(history.dtype), bias.to(history.dtype)


class SlotLinear(nn.Module):
    """One affine map per fixed interaction slot, evaluated as a batched GEMM."""
    def __init__(self, slots, inputs, outputs):
        super().__init__()
        limit = 1 / math.sqrt(inputs)
        self.weight = nn.Parameter(torch.empty(slots, inputs, outputs))
        self.bias = nn.Parameter(torch.empty(slots, 1, outputs))
        nn.init.uniform_(self.weight, -limit, limit)
        nn.init.uniform_(self.bias, -limit, limit)

    def forward(self, x):
        return torch.baddbmm(self.bias, x.transpose(0, 1), self.weight).transpose(0, 1)


class SpectralBlock(nn.Module):
    """A pool of 6 field, 2 visual, and 2 readout slots exchanges data with history."""
    def __init__(self,width,cfg,has_visual):
        super().__init__()
        variant = cfg["variant"]
        self.use_spectrum = variant!="no-spectrum"
        self.legacy = variant=="legacy-joint"
        self.operator = cfg.get("operator", "sequence-gram")
        if self.operator not in ("sequence-gram","pool-sdpa"):
            raise ValueError(f"Unsupported spectral operator {self.operator!r}")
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
        active = list(range(10)) if has_visual else [0,1,2,3,4,5,8,9]
        self.register_buffer("active_slots", torch.tensor(active))
        self.mix = nn.Linear(10*width,10*width) if variant!="no-fullmix-glu" else None
        self.w1 = SlotLinear(10,width,2*width)
        self.w2 = SlotLinear(10,width,2*width) if variant!="no-fullmix-glu" else None
        self.w3 = SlotLinear(10,2*width,width)
        self.wr = SlotLinear(10,width,width)

    def _sdpa(self, queries, keys, mask):
        # Empty histories receive a zero update at the readout. Explicitly
        # allow a sentinel key in that row so every SDPA kernel has a key.
        has_key = mask.any(1,keepdim=True)
        first = torch.arange(mask.size(1),device=mask.device)==0
        safe_mask = mask | (first & ~has_key)
        update = F.scaled_dot_product_attention(
            self.q(queries).unsqueeze(1), self.k(keys).unsqueeze(1),
            self.v(keys).unsqueeze(1), attn_mask=safe_mask[:,None,None,:])
        return update.squeeze(1) * has_key.unsqueeze(-1)

    def _pool_attention(self, pool, history, mask):
        """Fallback spectral attention only decomposes the 8 or 10 live slots."""
        active = self.norm(pool.index_select(1,self.active_slots))
        soft, poly = spectral_parts(active,self.tau,self.beta)
        scale = math.sqrt(pool.size(-1))
        q = self.q(soft)
        pool_score = q @ self.k(soft).transpose(1,2)/scale
        pool_score = pool_score + self.alpha*poly + self.gamma*(self.sq(active) @ self.sk(active).transpose(1,2))/scale
        if self.legacy:
            # Joint updates from the previous state in the legacy layout.
            seq_score = q @ self.k(history).transpose(1,2)/scale
            seq_score = seq_score.masked_fill(~mask[:,None,:],torch.finfo(seq_score.dtype).min)
            score = torch.cat([pool_score,seq_score],-1)
            value = torch.cat([self.v(active),self.v(history)],1)
        else:
            score = pool_score
            value = self.v(active)
        update = score.softmax(-1) @ value
        new_pool = pool.index_add(1,self.active_slots,update.to(pool.dtype))
        return new_pool,pool_score

    def _gram_attention(self, pool, seq, pool_mask, seq_mask):
        p = self.norm(pool)
        h = self.norm(seq)
        soft, poly = gram_spectral_parts(h,seq_mask,self.tau,self.beta)
        queries = self.q(soft)
        scale = math.sqrt(seq.size(-1))
        history_score = queries @ self.k(soft).transpose(1,2)/scale
        history_score = history_score + self.alpha*poly + self.gamma*(self.sq(h) @ self.sk(h).transpose(1,2))/scale
        score = torch.cat([queries @ self.k(p).transpose(1,2)/scale,history_score],-1)
        values = torch.cat([self.v(p),self.v(h)],1)
        mask = torch.cat([pool_mask,seq_mask],1)
        score = score.masked_fill(~mask[:,None,:],torch.finfo(score.dtype).min)
        update = score.softmax(-1) @ values
        if self.legacy:
            # Pool queries attend the same old joint K/V as the history queries.
            pool_score = self.q(p) @ torch.cat([self.k(p),self.k(soft)],1).transpose(1,2)/scale
            pool_score = pool_score.masked_fill(~mask[:,None,:],torch.finfo(pool_score.dtype).min)
            pool = pool + pool_score.softmax(-1) @ values
        return pool,(seq+update)*seq_mask.unsqueeze(-1),history_score

    def reread(self,pool,seq,seq_mask):
        delta = self._sdpa(self.norm(pool[:,-2:]),self.norm(seq),seq_mask)
        return torch.cat([pool[:,:-2],pool[:,-2:]+delta],1)

    def forward(self,pool,seq,pool_mask,seq_mask,diag=None):
        pool = pool*pool_mask.unsqueeze(-1)
        seq = seq*seq_mask.unsqueeze(-1)
        score = None
        if self.use_spectrum and self.operator=="sequence-gram":
            pool,seq,score = self._gram_attention(pool,seq,pool_mask,seq_mask)
        else:
            p,h = self.norm(pool),self.norm(seq)
            keys = torch.cat([p,h],1)
            valid = torch.cat([pool_mask,seq_mask],1)
            seq = (seq+self._sdpa(h,keys,valid))*seq_mask.unsqueeze(-1)
            if self.legacy and not self.use_spectrum:
                pool = pool+self._sdpa(p,keys,valid)
            # In legacy mode the joint pool update must read the old history.
            if self.legacy and self.use_spectrum:
                pool,_ = self._pool_attention(pool,h,seq_mask)
            if diag is not None:
                # Extract the history-history submatrix of the actual SDPA
                # scores only for the fixed offline audit.
                score = self.q(h) @ self.k(h).transpose(1,2)/math.sqrt(h.size(-1))
        if not self.legacy:
            pool = self.reread(pool,seq,seq_mask)
            if self.operator=="pool-sdpa" and self.use_spectrum:
                pool,_ = self._pool_attention(pool,None,None)
        pool = pool*pool_mask.unsqueeze(-1)
        if self.mix is not None:
            pool = (pool+self.mix(pool.flatten(1)).reshape_as(pool))*pool_mask.unsqueeze(-1)
        m = self.out_norm(pool)*pool_mask.unsqueeze(-1)
        feed = F.gelu(self.w1(m))
        if self.w2 is not None:
            feed = feed*self.w2(m)
        pool = (pool+self.w3(feed)+self.wr(m))*pool_mask.unsqueeze(-1)
        if diag is not None:
            eranks,feranks = [],[]
            for i,live in enumerate(seq_mask):
                state = torch.cat([pool[i,pool_mask[i]],seq[i,live]],0).unsqueeze(0)
                if live.any():
                    scores = score[i,live][:,live].unsqueeze(0)
                else:
                    scores = None
                erank,ferank = rank_stats(state,scores)
                eranks.append(erank)
                if ferank is not None:
                    feranks.append(ferank)
            diag.append((sum(eranks)/len(eranks),sum(feranks)/len(feranks) if feranks else None))
        return pool,seq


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
        self.static_t = 6 if self.kind=="Spectral" else 7
        permutation = torch.arange(len(self.fields))
        if self.kind=="Spectral":
            permutation = torch.randperm(len(self.fields),generator=torch.Generator().manual_seed(2026))
        self.register_buffer("perm",permutation)
        group_size = math.ceil(len(self.fields)/self.static_t)
        self.group = nn.ModuleList(nn.Linear(16*group_size,d) for _ in range(self.static_t))
        self.group_size = group_size
        self.readout = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1))
        if self.kind=="Spectral":
            self.read_slots = nn.Parameter(torch.empty(2,d))
            nn.init.normal_(self.read_slots,std=0.02)
            if self.mm:
                self.visual_target = nn.Linear(panel.visual_dim,d)
                self.visual_history = nn.Linear(panel.visual_dim,d)
        elif self.mm:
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
        else:
            self.blocks = nn.ModuleList(SpectralBlock(d,cfg,self.mm) for _ in range(depth))

    def forward(self,batch,diagnostics=None):
        ids = batch["static"].long()
        hids = batch["history"].long()
        mask = hids.ne(0).any(-1)
        fields = torch.stack([self.emb[k](ids[:,i]) for i,k in enumerate(self.fields)],1)
        padded = F.pad(fields[:,self.perm],(0,0,0,self.static_t*self.group_size-len(self.fields)))
        fs = padded.reshape(len(ids),self.static_t,-1)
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
            if self.kind!="Spectral":
                target = target+self.visual(torch.cat([a,b],-1))
        if self.kind=="Spectral":
            static = torch.cat([static[:,:-1],static[:,-1:]+target[:,None]],1)
            if self.mm:
                visual_history = self.visual_history(b)
                if self.mm_cross:
                    visual_history = visual_history+self.cross_visual(a*b)
                visual = torch.stack([self.visual_target(a),visual_history],1)
            else:
                visual = torch.zeros_like(static[:,:2])
            pool = torch.cat([static,visual,self.read_slots.expand(len(ids),-1,-1)],1)
            pool_mask = torch.ones(len(ids),10,device=ids.device,dtype=torch.bool)
            if not self.mm:
                pool_mask[:,6:8] = False
            for block in self.blocks:
                pool,seq = block(pool,seq,pool_mask,mask,diagnostics)
            return self.readout(pool[:,-2:].mean(1)).squeeze(-1)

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
        else:
            components = [seq,static,target[:,None]]
            valid = F.pad(mask,(0,8),value=True)
            x = torch.cat(components,1)
            for layer in self.blocks:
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
            x = x[:,-8:]
        return self.readout(x.mean(1)).squeeze(-1)
