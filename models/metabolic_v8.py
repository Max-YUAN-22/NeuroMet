"""Target-conditioned RNA retrieval and independently supervised multimodal latent states."""
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class V8Config:
    width: int = 192
    latents: int = 96
    heads: int = 6
    gene_reads: int = 2
    latent_blocks: int = 4
    teacher_blocks: int = 2
    ffn_ratio: int = 4
    dropout: float = 0.

    def __post_init__(self):
        if (min(self.width,self.heads,self.latents,self.gene_reads,self.latent_blocks,self.teacher_blocks,self.ffn_ratio)<1
                or self.width % self.heads or not 0<=self.dropout<1):
            raise ValueError("Invalid attention configuration")


class Cross(nn.Module):
    def __init__(self, width, heads, inner=None):
        super().__init__()
        self.heads = heads
        self.inner = inner or width
        self.q = nn.Linear(width, self.inner, bias=False)
        self.kv = nn.Linear(width, 2*self.inner, bias=False)
        self.out = nn.Linear(self.inner, width, bias=False)
        self.q_norm = nn.LayerNorm(width)
        self.s_norm = nn.LayerNorm(width)

    def key_value(self, tokens):
        k, v = self.kv(self.s_norm(tokens)).chunk(2, -1)
        return self._heads(k), self._heads(v)

    def _heads(self, x):
        return x.reshape(*x.shape[:2], self.heads, -1).transpose(1, 2)

    def forward(self, query, source=None, available=None, *, kv=None):
        k, v = self.key_value(source) if kv is None else kv
        mask = available[:, None, None] if available is not None else None
        if mask is not None and mask.device.type == "cuda" and mask.shape[-1]%8:
            # CUDA memory-efficient SDPA requires an aligned storage stride for the additive bias.
            mask=F.pad(mask,(0,8-mask.shape[-1]%8))[...,:mask.shape[-1]]
        out = F.scaled_dot_product_attention(self._heads(self.q(self.q_norm(query))), k, v, attn_mask=mask)
        return self.out(out.transpose(1, 2).reshape(*query.shape[:2], self.inner))


class Block(nn.Module):
    def __init__(self, width, heads, ffn_ratio=4, dropout=0.):
        super().__init__()
        self.attention = Cross(width, heads)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width*ffn_ratio), nn.GELU(),
                                nn.Linear(width*ffn_ratio, width))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.attention(x, x))
        return x + self.dropout(self.ff(x))


class GeneStream(nn.Module):
    def __init__(self, genes, width, context_width):
        super().__init__()
        self.identities = nn.Embedding(genes, width)
        self.expression = nn.Sequential(nn.Linear(4, width), nn.GELU(), nn.Linear(width, width))
        self.upstream = nn.Linear(context_width, width, bias=False)

    def forward(self, log, rank, across, observed, context=None, indices=None):
        identity = self.identities.weight if indices is None else self.identities(indices)
        base = torch.stack((log, rank, across, observed.to(log.dtype)), -1)
        # No token normalization on the continuous residual.
        state = identity + self.expression(base)
        if context is not None:
            state = state + self.upstream(context)
        return state


class Queries(nn.Module):
    def __init__(self, genes, targets, sources, width, descriptors=0, target_types=5):
        super().__init__()
        self.private_id = nn.Embedding(targets, width)
        self.types = nn.Embedding(target_types, width)
        self.source = nn.Embedding(sources, width)
        self.descriptor = nn.Linear(descriptors, width, bias=False) if descriptors else None

    def forward(self, target, kind, domain, gene_embedding, gene_indices, known, descriptor=None):
        safe = gene_indices.clamp_min(0)
        anchor = gene_embedding(safe) * gene_indices.ge(0).unsqueeze(-1)
        anchor = anchor.sum(-2)/gene_indices.ge(0).sum(-1, keepdim=True).clamp_min(1)
        residual = self.private_id(target.clamp_min(0)) * known.unsqueeze(-1)
        q = self.types(kind) + anchor + .25*residual
        if descriptor is not None:
            if self.descriptor is None:
                raise ValueError("Chemical descriptors were supplied without a descriptor projection")
            q = q + self.descriptor(descriptor)
        condition = self.source(domain.clamp_min(0)) * domain.ge(0).unsqueeze(-1)
        return q[None] + .25 * condition[:, None]


class MetabolicStates(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(cfg.latents, cfg.width)*.02)
        self.reads = nn.ModuleList(Cross(cfg.width, cfg.heads) for _ in range(cfg.gene_reads))
        self.blocks = nn.ModuleList(Block(cfg.width,cfg.heads,cfg.ffn_ratio,cfg.dropout) for _ in range(cfg.latent_blocks))
        self.norm = nn.LayerNorm(cfg.width)

    def forward(self, tokens, observed, prior=None):
        latent = self.queries[None].expand(len(tokens), -1, -1)
        if prior is not None:
            n = prior.shape[0]
            latent = torch.cat((latent[:, :n] + .25*prior, latent[:, n:]), 1)
        for index, block in enumerate(self.blocks):
            if index < len(self.reads):
                latent = latent + self.reads[index](latent, tokens, observed)
            latent = block(latent)
        return self.norm(latent)


class MetaQuery(nn.Module):
    def __init__(self, genes, targets, domains, context_width, cfg=V8Config(), descriptors=0, direct_blocks=0, target_types=5):
        super().__init__()
        self.gene = GeneStream(genes, cfg.width, context_width)
        self.states = MetabolicStates(cfg)
        self.query = Queries(genes, targets, domains, cfg.width, descriptors, target_types)
        self.direct = Cross(cfg.width, cfg.heads, inner=cfg.heads*16)
        self.latent = Cross(cfg.width, cfg.heads)
        self.signed_weights = nn.Embedding(genes,cfg.width)
        nn.init.normal_(self.signed_weights.weight,std=.03)
        self.target_sign = nn.Linear(cfg.width,cfg.width,bias=False)
        self.cis_view = nn.Sequential(nn.Linear(4,cfg.width),nn.SiLU(),nn.Linear(cfg.width,cfg.width,bias=False))
        self.head = nn.Sequential(nn.LayerNorm(cfg.width), nn.Linear(cfg.width, cfg.width), nn.SiLU(),
                                  nn.Linear(cfg.width, 2))
        self.predict_teacher = nn.Sequential(nn.Linear(cfg.width, cfg.width*2), nn.GELU(),
                                             nn.Linear(cfg.width*2, cfg.width))
        self.teacher_queries = nn.Parameter(torch.randn(cfg.latents, cfg.width)*.02)
        self.teacher_read = Cross(cfg.width, cfg.heads)
        self.direct_refinement = nn.ModuleList(nn.Sequential(nn.LayerNorm(cfg.width),
            nn.Linear(cfg.width,cfg.width*cfg.ffn_ratio),nn.GELU(),
            nn.Linear(cfg.width*cfg.ffn_ratio,cfg.width),nn.Dropout(cfg.dropout)) for _ in range(direct_blocks))

    def representations(self, log, rank, across, valid, context, *, prior_indices=None, skip_latent=False, indices=None):
        genes = self.gene(log, rank, across, valid, context, indices)
        prior = None
        if prior_indices is not None and not skip_latent:
            prior = self.gene.identities(prior_indices.clamp_min(0)) * prior_indices.ge(0).unsqueeze(-1)
            prior = prior.sum(1)/prior_indices.ge(0).sum(1, keepdim=True).clamp_min(1)
        latent = None if skip_latent else self.states(genes, valid, prior)
        return genes, latent

    def full_expression(self, across, observed, indices):
        # Each sample projects signed, quantitatively distinct expression evidence from every observed gene.
        denominator=observed.sum(1,keepdim=True).clamp_min(1).sqrt()
        return ((across*observed) @ self.signed_weights(indices))/denominator

    def retrieve(self, query, genes, states, observed, *, gene_kv=None, state_kv=None,
                 expression=None, cis=None, route="combined"):
        if route == "gene":
            value = self.direct(query, genes, observed, kv=gene_kv)
        elif route == "latent":
            value = self.latent(query, states, kv=state_kv)
        elif route == "combined":
            value = self.direct(query, genes, observed, kv=gene_kv) + self.latent(query, states, kv=state_kv)
        else:
            raise ValueError("Unknown readout route")
        if route!="latent" and expression is not None:
            value=value+self.target_sign(query)*expression[:,None]
        if route!="latent" and cis is not None:
            value=value+self.cis_view(cis)*cis[...,3:4]
        value=query+value
        for block in self.direct_refinement:
            value=value+block(value)
        mu, log_scale = self.head(value).unbind(-1)
        return mu, log_scale.clamp(-3., 3.)

    def aligned(self, latent):
        q = self.teacher_queries[None].expand(len(latent), -1, -1)
        return self.predict_teacher(self.teacher_read(q, latent))


class PrivilegedTeacher(nn.Module):
    """Masked observed-value reconstruction trains the teacher without RNA."""
    def __init__(self, targets, domains, cfg):
        super().__init__()
        self.target = nn.Embedding(targets, cfg.width)
        self.source = nn.Embedding(domains, cfg.width)
        self.value = nn.Sequential(nn.Linear(1, cfg.width), nn.SiLU(), nn.Linear(cfg.width, cfg.width))
        self.read = Cross(cfg.width, cfg.heads)
        self.slots = nn.Parameter(torch.randn(cfg.latents, cfg.width)*.02)
        self.blocks = nn.ModuleList(Block(cfg.width,cfg.heads,cfg.ffn_ratio,cfg.dropout) for _ in range(cfg.teacher_blocks))
        self.decode = Cross(cfg.width, cfg.heads)
        self.out = nn.Sequential(nn.LayerNorm(cfg.width), nn.Linear(cfg.width, 1))

    def encode(self, ids, values, domains, observed):
        identity = self.target(ids) + .25*self.source(domains)
        token = identity + self.value(torch.where(observed, values, 0.)[..., None])
        q = self.slots[None].expand(len(ids), -1, -1)
        q = q+self.read(q, token, observed)
        for block in self.blocks:
            q = block(q)
        return F.layer_norm(q, q.shape[-1:])

    def forward(self, ids, values, domains, observed, query, query_domains):
        z = self.encode(ids, values, domains, observed)
        q = self.target(query)+.25*self.source(query_domains)
        return self.out(q+self.decode(q, z)).squeeze(-1)


class Transition(nn.Module):
    """Predict observed RNA changes in a matched, already measured human cell-line screen."""
    def __init__(self, cfg, context_dims=4, outputs=None):
        super().__init__()
        w = cfg.width
        self.condition = nn.Sequential(nn.Linear(context_dims, w), nn.SiLU(), nn.Linear(w, w))
        self.read = Cross(w, cfg.heads)
        self.transition = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w*2), nn.GELU(), nn.Linear(w*2,w))
        self.delta_mean = nn.Linear(w, outputs or w)
        self.delta_scale = nn.Linear(w, outputs or w)

    def forward(self, latent, target_query, conditions):
        query = target_query+self.condition(conditions)
        z = query+self.read(query[:, None], latent)[:, 0]
        z = z+self.transition(z)
        return self.delta_mean(z), self.delta_scale(z).clamp(-3., 3.)
