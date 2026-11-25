"""Sparse, factorized Gene–GPR–Reaction–Metabolite encoder and assay head."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class StableLayerNorm(nn.LayerNorm):
    """Explicit normalization keeps zero-input gradients exact on Metal."""
    def forward(self, x):
        centered=x-x.mean(-1,keepdim=True)
        return centered*torch.rsqrt(centered.square().mean(-1,keepdim=True)+self.eps)*self.weight+self.bias


def route(values, source, dest, size, scale=None):
    """Edge gather and indexed accumulation. There is no dense gene or graph attention."""
    b, _, k=values.shape
    weights=values.index_select(1,source)
    if scale is not None:
        weights=weights*scale[None,:,None]
    return values.new_zeros((b,size,k)).index_add(1,dest,weights)


class LogicLevel(nn.Module):
    def __init__(self, metadata, unknown):
        super().__init__()
        pairs=metadata["children"]
        width=max(map(len,pairs))
        self.register_buffer("children_",torch.tensor([j+[unknown]*(width-len(j)) for j in pairs]))
        self.register_buffer("real",torch.tensor([[True]*len(j)+[False]*(width-len(j)) for j in pairs]))
        self.register_buffer("required",torch.tensor(metadata["all_required"]))

    def forward(self, evidence, coverage):
        values=evidence[:,self.children_]
        support=coverage[:,self.children_]
        known=(support>0) & self.real
        sign=torch.where(self.required,-1.,1.)[None,:,None]
        count=known.sum(-1).clamp_min(1)
        score=(torch.logsumexp((values*sign/.12).masked_fill(~known,-1e3),dim=-1)-count.log())*.12
        score=torch.where(known.any(-1),score*sign.squeeze(-1),0)
        # A missing required subunit suppresses the support of the AND clause.
        and_known=torch.where(self.real,support,1.).amin(-1)
        or_known=torch.where(self.real,support,0.).amax(-1)
        return score,torch.where(self.required,and_known,or_known)


class Routes(nn.Module):
    def __init__(self, links, destinations):
        super().__init__()
        slots=torch.tensor(links,dtype=torch.long).reshape(-1,2)
        self.register_buffer("dst",slots[:,0])
        self.register_buffer("src",slots[:,1])
        self.register_buffer("degree",torch.bincount(slots[:,0],minlength=destinations).float().clamp_min(1))
        self.destinations=destinations

    def forward(self,x):
        return route(x,self.src,self.dst,self.destinations)/self.degree[None,:,None]


class Ports(nn.Module):
    def __init__(self, data, role, n_reaction, n_species):
        super().__init__()
        edges=[(r,s,c) for r,s,p,c in data if p==role]
        r=[x[0] for x in edges]
        s=[x[1] for x in edges]
        self.register_buffer("r",torch.tensor(r,dtype=torch.long))
        self.register_buffer("s",torch.tensor(s,dtype=torch.long))
        self.register_buffer("coef",torch.tensor([math.log1p(c) for _,_,c in edges],dtype=torch.float32))
        self.register_buffer("rxn_norm",torch.bincount(self.r,minlength=n_reaction).float().clamp_min(1).sqrt())
        self.register_buffer("met_norm",torch.bincount(self.s,minlength=n_species).float().clamp_min(1).sqrt())
        self.shape=(n_reaction,n_species)

    def to_reaction(self,x,w):
        return route(x,self.s,self.r,self.shape[0],w)/self.rxn_norm[None,:,None]

    def to_metabolite(self,x,w):
        return route(x,self.r,self.s,self.shape[1],w)/self.met_norm[None,:,None]


class Exchange(nn.Module):
    def __init__(self, rank, normalization):
        super().__init__()
        self.rx=nn.Linear(2*rank,rank)
        self.sp=nn.Linear(2*rank,rank)
        self.norm_r=normalization(rank)
        self.norm_s=normalization(rank)
        self.coefficient=nn.Parameter(torch.zeros(2,2))
        self.direction=nn.Parameter(torch.zeros(2,rank))

    def forward(self,r,m,ports,enable,mode):
        if mode=="generic":
            weight=torch.sigmoid(self.coefficient).mean(1)
            aggregate=m.mean(1,keepdim=True)
            substrate=aggregate.expand(-1,r.shape[1],-1)*weight[0]
            product=aggregate.flip(-1).expand_as(substrate)*weight[1]
        else:
            weights=[p.coef*torch.sigmoid(a*p.coef+b)*2 for p,(a,b) in zip(ports,self.coefficient,strict=True)]
            substrate,product=(p.to_reaction(m,w) for p,w in zip(ports,weights,strict=True))
        gate=torch.sigmoid(self.direction)
        edge_signal=substrate*gate[0]*enable[:,0,None]+product*gate[1]*enable[:,1,None]
        r=self.norm_r(r+.35*F.gelu(self.rx(torch.cat((r,edge_signal),dim=-1))))
        if mode=="generic":
            generic=(r*gate[0]+r.flip(-1)*gate[1]).mean(1,keepdim=True)
            chemical_msg=generic.expand_as(m)*weight.mean()
        else:
            direction=r*(gate[0]*enable[:,0,None]-gate[1]*enable[:,1,None])
            chemical_msg=ports[1].to_metabolite(direction,weights[1])-ports[0].to_metabolite(direction,weights[0])
        m=self.norm_s(m+.35*F.gelu(self.sp(torch.cat((m,chemical_msg),dim=-1))))
        return r,m


class FoundationV3(nn.Module):
    """Factorized reaction/species channels realize a full-width shared patient representation."""
    def __init__(self, graph, width=96, blocks=2, rank=12, dropout=.10, stable_norm=False):
        super().__init__()
        norm=StableLayerNorm if stable_norm else nn.LayerNorm
        self.kind=graph["kind"]
        g=len(graph["axis"]["genes"])
        r,m=len(graph["reactions"]),len(graph["species"])
        self.gene_id=nn.Parameter(torch.randn(g,width)/math.sqrt(width))
        self.gene_mask=nn.Linear(1,width)
        self.rxn_id=nn.Parameter(torch.randn(r,rank)*.05)
        self.species_id=nn.Parameter(torch.randn(m,rank)*.05)
        self.compartment=nn.Embedding(graph["compartment_count"],rank)
        self.activity=nn.Sequential(nn.Linear(5,rank),nn.GELU(),nn.Linear(rank,rank))
        self.logic=nn.ModuleList(LogicLevel(l,g) for l in graph["gpr_levels"])
        self.register_buffer("gpr_terminal",torch.tensor(graph["gpr_terminal"]))
        self.register_buffer("species_compartment",torch.tensor(graph["species_compartment"]))
        self.register_buffer("generic_input",torch.tensor(graph["generic_input"]))
        flags=torch.tensor(graph["reaction_class"],dtype=torch.float32)
        self.register_buffer("flags",flags if self.kind!="generic" else torch.zeros_like(flags))
        self.register_buffer("directions",flags[:,[2,1]] if self.kind!="generic" else torch.ones_like(flags[:,1:]))
        self.ports=nn.ModuleList(Ports(graph["edges"],k,r,m) for k in range(2))
        self.blocks=nn.ModuleList(Exchange(rank,norm) for _ in range(blocks))
        self.gene_local=Routes(graph["gene_links"],g)
        self.assay_local=Routes(graph["assay_links"],len(graph["metabolites"]))
        self.local_rna=nn.Linear(rank,1)
        self.graph_pool=nn.Linear(2*rank,width)
        self.graph_norm=norm(width)
        self.backbone=nn.Sequential(norm(width),nn.Linear(width,2*width),
                                    nn.GELU(),nn.Dropout(dropout),nn.Linear(2*width,width))
        self.rna_bias=nn.Parameter(torch.zeros(g))
        self.dropout=nn.Dropout(dropout)
        self.width=width
        self.rank=rank
        self.scale=math.sqrt(g/width)

    def evaluate_gpr(self,x,seen):
        values=torch.cat((x.sigmoid(),x.new_zeros((len(x),1))),dim=1)
        known=torch.cat((seen.to(x.dtype),x.new_zeros((len(x),1))),dim=1)
        for op in self.logic:
            data,flag=op(values,known)
            values=torch.cat((values,data),dim=1)
            known=torch.cat((known,flag),dim=1)
        score=values.index_select(1,self.gpr_terminal)
        known=known.index_select(1,self.gpr_terminal)
        return score,known

    def prefix(self,x,seen,stop=None):
        if self.kind=="generic":
            score=x.index_select(1,self.generic_input).sigmoid()
            known=seen.index_select(1,self.generic_input).to(x.dtype)
        else:
            score,known=self.evaluate_gpr(x,seen)
        score=score*known
        flags=self.flags.expand(len(x),-1,-1)
        r=self.rxn_id[None]+self.activity(torch.cat([score[...,None],known[...,None],flags],dim=-1))
        m=(self.species_id+self.compartment(self.species_compartment))[None].expand(len(x),-1,-1)
        for block in self.blocks[:stop]:
            r,m=block(r,m,self.ports,self.directions,self.kind)
        g=x @ self.gene_id/self.scale+self.gene_mask(seen.float().mean(1,keepdim=True))
        return g,r,m

    def finish(self,g,r,m):
        shared=g+self.backbone(g)
        summary=self.graph_pool(torch.cat((r.mean(1),m.mean(1)),dim=-1))
        z=self.graph_norm(shared+summary)
        return z,r,m

    def encode(self,x,seen):
        return self.finish(*self.prefix(x,seen))

    def adapt_cached(self,g,r,m):
        r,m=self.blocks[-1](r,m,self.ports,self.directions,self.kind)
        z,_,m=self.finish(g,r,m)
        return z,self.assay_local(m)

    def reconstruct(self,x,seen):
        z,r,_=self.encode(x,seen)
        global_gene=(self.dropout(z) @ self.gene_id.T)/math.sqrt(self.width)+self.rna_bias
        local=self.local_rna(self.gene_local(r)).squeeze(-1)
        return global_gene+local

    def node_embeddings(self,x,seen):
        z,r,m=self.encode(x,seen)
        left,right=self.graph_pool.weight.split(self.rank,dim=1)
        return z,F.linear(r,left),F.linear(m,right)

    def metabolite_features(self,x,seen):
        z,_,m=self.encode(x,seen)
        return z,self.assay_local(m)


class MetaboliteHead(nn.Module):
    def __init__(self,width,rank,targets,dropout=.10):
        super().__init__()
        self.shared=nn.Sequential(StableLayerNorm(width),nn.Dropout(dropout),nn.Linear(width,targets))
        self.local=nn.Parameter(torch.randn(targets,rank)*.01)
        self.local_bias=nn.Parameter(torch.zeros(targets))

    def forward(self,z,assays):
        return .5+self.shared(z)+(assays*self.local[None]).sum(-1)+self.local_bias
