"""
Representation alignment loss (inspired by HunyuanVideo-Foley).

During training, decode predicted clean latent x1_hat and align its
audio embedding with frozen visual/text encoders.

  L_align = w_av * (1 - cos(ea, ev)) + w_at * (1 - cos(ea, et))

Encoders stay frozen; gradients flow through VAE decode only.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F


def cosine_alignment_loss(ea: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    ea_n = F.normalize(ea, dim=-1)
    t_n = F.normalize(target.expand_as(ea_n), dim=-1)
    return (1.0 - (ea_n * t_n).sum(dim=-1)).mean()


def representation_alignment_loss(
    ea: torch.Tensor,
    ev: torch.Tensor | None = None,
    et: torch.Tensor | None = None,
    w_av: float = 1.0,
    w_at: float = 0.5,
) -> torch.Tensor:
    loss = torch.zeros(1, device=ea.device, dtype=ea.dtype)
    n = 0
    if ev is not None and w_av > 0:
        loss = loss + w_av * cosine_alignment_loss(ea, ev)
        n += 1
    if et is not None and w_at > 0:
        loss = loss + w_at * cosine_alignment_loss(ea, et)
        n += 1
    return loss if n else loss.squeeze()
