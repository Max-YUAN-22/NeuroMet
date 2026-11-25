"""Parameter-budgeted raw RNA control for ProgramHub training."""
from types import SimpleNamespace

import torch
from torch import nn


class RawCapacity(nn.Module):
    def __init__(self, fit_mean, fit_std, descriptor_dim, rank, budget, panels, targets, dropout):
        super().__init__()
        self.rank = rank
        self.register_buffer("fit_mean", fit_mean)
        self.register_buffer("fit_std", fit_std)
        self.target_offsets = nn.Embedding(max(1,targets),rank)
        self.panel_offsets = nn.Embedding(panels,rank)
        self.descriptor = nn.Linear(descriptor_dim,rank)
        self.gene_query=nn.Embedding(len(fit_mean),rank)
        families=("metabolite","lipid","protein","ptm","rppa","drug","dependency","perturb")
        self.readouts=nn.ModuleDict({f:nn.Linear(rank,1) for f in families})
        self.residual_heads=nn.ModuleDict({f:nn.Linear(rank,1,bias=False) for f in families})
        for layer in self.residual_heads.values():
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(self.target_offsets.weight)
        nn.init.zeros_(self.panel_offsets.weight)
        spent=sum(p.numel() for p in self.parameters())
        width=max(rank,round((budget-spent-rank)/(len(fit_mean)+rank+1)))
        self.rna=nn.Sequential(nn.Linear(len(fit_mean),width),nn.GELU(),
                               nn.Dropout(dropout),nn.Linear(width,rank))

    def encode(self, x, observed, *, group=None):
        values=torch.where(observed,x,self.fit_mean)
        return SimpleNamespace(z=self.rna(((values-self.fit_mean)/self.fit_std).clip(-8,8)))

    def decode(self,state,descriptor,local_idx,*,family="metabolite",panel_id=None,cis_idx=None,
               ridge=None,eta=1.,target_id=None,return_features=False):
        q=self.descriptor(descriptor)
        if panel_id is not None:
            q=q+.25*self.panel_offsets(torch.as_tensor(panel_id,device=q.device))
        if target_id is not None:
            q=q+.1*self.target_offsets(target_id.clamp_min(0)).masked_fill(target_id.unsqueeze(1)<0,0)
        inter=state.z[:,None,:]*(1+torch.tanh(q[None]))
        absolute=self.readouts[family](inter).squeeze(-1)
        residual=self.residual_heads[family](inter).squeeze(-1)*eta
        return {"absolute":absolute,"residual":residual,
                "prediction":absolute if ridge is None else ridge+residual,
                "interaction":inter}

    def reconstruct(self,x,observed,reconstruct_idx,*,hidden=None,local_idx=None):
        seen=observed if hidden is None else observed&~hidden
        return self.encode(x,seen).z@self.gene_query(reconstruct_idx).T/self.rank**.5

    def forward(self,x,observed,descriptor,local_idx,*,group=None,**kwargs):
        return self.decode(self.encode(x,observed),descriptor,local_idx,**kwargs)
