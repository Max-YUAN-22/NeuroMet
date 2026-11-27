"""Target-conditioned attention over the pinned BulkFormer metabolic gene context."""
import torch
from torch import nn
from torch.nn import functional as F

from metacompass.v8_upstream import latest_context


def masked_mean(tokens, observed):
    return tokens.masked_fill(~observed[..., None], 0.).sum(1) / observed.sum(1, keepdim=True).clamp_min(1)


class MetTokenReadout(nn.Module):
    def __init__(self, token_width, targets, width=64):
        super().__init__()
        self.key = nn.Linear(token_width, width)
        self.value = nn.Linear(token_width, width)
        self.query = nn.Parameter(torch.empty(targets, width))
        nn.init.normal_(self.query, std=width ** -.5)
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, tokens, observed):
        if tokens.ndim != 3 or tokens.shape[:2] != observed.shape or observed.dtype != torch.bool:
            raise ValueError("Metabolic token and observation axes differ")
        tokens = tokens.masked_fill(~observed[..., None], 0.)
        key, value = self.key(tokens), self.value(tokens)
        query = self.query.to(key.dtype).expand(len(tokens), -1, -1)
        attended = F.scaled_dot_product_attention(
            query[:, None], key[:, None], value[:, None], attn_mask=observed[:, None, None, :]
        )[:, 0]
        if (~observed.any(1)).any():
            attended = attended.masked_fill(~observed.any(1)[:, None, None], 0.)
        return self.readout(attended).squeeze(-1), attended.mean(1)


class MetabolicContext(nn.Module):
    def __init__(self, backbone, positions):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("positions", torch.as_tensor(positions, dtype=torch.long), persistent=False)
        if not self.positions.numel():
            raise ValueError("No metabolic gene overlaps the BulkFormer RNA axis")

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, expression):
        tokens = latest_context(self.backbone, expression).index_select(1, self.positions)
        observed = expression.index_select(1, self.positions) >= 0
        return tokens.masked_fill(~observed[..., None], 0.), observed


class BulkFormerMetToken(nn.Module):
    def __init__(self, context, readout):
        super().__init__()
        self.context, self.readout = context, readout

    def forward(self, expression):
        return self.readout(*self.context(expression))
