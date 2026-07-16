"""
Contrastive audio-visual loss for training (not just inference guidance).

  L = signed_gram(ea, ev_pos) - lambda * gram_volume(ea, ev_neg)

Matches AudioGRAM_Flow_Contrastive inference objective but applied during training.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F


def _gram_volume(ea: torch.Tensor, ev: torch.Tensor) -> torch.Tensor:
    ea_n = F.normalize(ea, dim=-1)
    ev_n = F.normalize(ev.expand_as(ea_n), dim=-1)
    g_aa = (ea_n * ea_n).sum(-1)
    g_av = (ea_n * ev_n).sum(-1)
    g_vv = (ev_n * ev_n).sum(-1)
    return (g_aa * g_vv - g_av * g_av).clamp(min=1e-8).sqrt().mean()


def _cosine_loss(ea: torch.Tensor, ev: torch.Tensor) -> torch.Tensor:
    ea_n = F.normalize(ea, dim=-1)
    ev_n = F.normalize(ev.expand_as(ea_n), dim=-1)
    return -(ea_n * ev_n).sum(dim=-1).mean()


def contrastive_av_loss(
    ea: torch.Tensor,
    ev_pos: torch.Tensor,
    ev_neg: torch.Tensor,
    contrastive_lambda: float = 0.5,
) -> torch.Tensor:
    attract = _gram_volume(ea, ev_pos) - 0.5 * (-_cosine_loss(ea, ev_pos))
    repel = _gram_volume(ea, ev_neg)
    return attract - contrastive_lambda * repel
