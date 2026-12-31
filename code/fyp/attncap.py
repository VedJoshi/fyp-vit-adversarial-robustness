"""Attention cap: no tile may receive more than `cap` of any listener's attention, in any block."""
from __future__ import annotations

import torch
import torch.nn as nn

from . import models
from .rsa import _blocks

# correct: the derivative of the capped model. ignore: the backward pass of the uncapped block.
# weights: only the attention weights are treated as uncapped in the backward pass.
GRADS = ("correct", "ignore", "weights")


class CappedAttention(nn.Module):
    """timm attention with tile weights clipped; the removed weight goes to the mean tile value.

    `state` is shared by all blocks: {"cap": float or None, "grad": one of GRADS}. A cap of
    None is the plain model.
    """

    def __init__(self, attn: nn.Module, state: dict):
        super().__init__()
        self.attn, self.state = attn, state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, (B, N, C) = self.attn, x.shape
        qkv = a.qkv(x).reshape(B, N, 3, a.num_heads, a.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        w = ((a.q_norm(q) * a.scale) @ a.k_norm(k).transpose(-2, -1)).softmax(-1)
        cap, grad = self.state["cap"], self.state["grad"]
        if cap is None:
            out = w @ v
        else:
            kept = torch.cat([w[..., :1], w[..., 1:].clamp(max=cap)], -1)     # class token uncapped
            removed = (w - kept).sum(-1, keepdim=True)
            if grad == "weights":
                kept, removed = w + (kept - w).detach(), removed.detach()
            out = kept @ v + removed * v[:, :, 1:].mean(2, keepdim=True)
            if grad == "ignore":
                plain = w @ v
                out = plain + (out - plain).detach()
        return a.proj_drop(a.proj(out.transpose(1, 2).reshape(B, N, C)))


class enable:
    """Install the cap in every block; `with enable(clf, cap) as state` restores on exit."""

    def __init__(self, clf: nn.Module, cap: float | None, grad: str = "correct"):
        if grad not in GRADS:
            raise ValueError(f"unknown grad {grad!r}; pick from {GRADS}")
        self.blocks, self.state = _blocks(clf), {"cap": cap, "grad": grad}
        models.disable_fused_attention(clf)

    def __enter__(self) -> dict:
        for b in self.blocks:
            b.attn = CappedAttention(b.attn, self.state)
        return self.state

    def __exit__(self, *exc):
        for b in self.blocks:
            b.attn = b.attn.attn
        return False
