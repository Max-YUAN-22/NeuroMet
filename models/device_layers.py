"""Device-specific implementations of numerically equivalent layers."""

import torch
from torch import nn
from torch.nn import functional as F


class FrozenInputLayerNorm(nn.LayerNorm):
    def forward(self, values):
        # PyTorch 2.10 MPS may return incorrect affine gradients for frozen inputs.
        if (values.device.type == "mps" and torch.is_grad_enabled()
                and not values.requires_grad and self.elementwise_affine):
            normalized = F.layer_norm(values, self.normalized_shape, eps=self.eps)
            output = normalized * self.weight
            return output if self.bias is None else output + self.bias
        return super().forward(values)
