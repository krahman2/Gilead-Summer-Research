"""
AudioGRAM_Flow_Contrastive – Contrastive GRAM guidance on MMAudio.

Novel contribution: adds a REPULSION term using a mismatched (negative) video
embedding alongside the standard ATTRACTION term.

Loss = −GRAM(ea, ev_pos) + λ · GRAM(ea, ev_neg)

  ev_pos : CAVP embedding of the TARGET video (we want audio similar to this)
  ev_neg : CAVP embedding of a DIFFERENT video (we want audio NOT like this)
  λ      : contrastive weight (default 0.5)

This is inspired by:
  - Contrastive CFG (Ahn et al., arXiv 2411.17077)
  - CGG (Contrastive Gradient Guidance, OpenReview 2025)

No V2A paper has applied contrastive visual guidance at inference time.
"""

from __future__ import annotations
import torch
import torch.nn.functional as F


# ── Base loss functions ────────────────────────────────────────────────────────

def _cosine_loss(ea: torch.Tensor, ev: torch.Tensor) -> torch.Tensor:
    ea_n = F.normalize(ea, dim=-1)
    ev_n = F.normalize(ev.expand_as(ea_n), dim=-1)
    return -(ea_n * ev_n).sum(dim=-1).mean()


def _gram_volume(ea: torch.Tensor, ev: torch.Tensor) -> torch.Tensor:
    """Gramian volume (positive scalar — minimise to align)."""
    ea_n = F.normalize(ea, dim=-1)
    ev_n = F.normalize(ev.expand_as(ea_n), dim=-1)
    g_aa = (ea_n * ea_n).sum(-1)
    g_av = (ea_n * ev_n).sum(-1)
    g_vv = (ev_n * ev_n).sum(-1)
    det  = (g_aa * g_vv - g_av * g_av).clamp(min=1e-8)
    return det.sqrt().mean()


# ── Mel format adapter ─────────────────────────────────────────────────────────

def _mmaudio_mel_to_cavp_mel(mel: torch.Tensor,
                               target_freq_bins: int = 64,
                               target_time_bins: int = 128) -> torch.Tensor:
    if mel.dim() == 3:
        mel = mel.unsqueeze(1)
    if mel.shape[2] > mel.shape[3]:
        mel = mel.permute(0, 1, 3, 2)
    return F.interpolate(mel.float(),
                         size=(target_freq_bins, target_time_bins),
                         mode="bilinear", align_corners=False)


# ── Contrastive guidance class ────────────────────────────────────────────────

class ContrastiveFlowGRAMGuidance:
    """
    GRAM guidance with positive attraction + negative repulsion.

    For ev_neg, the caller can supply:
      (a) A pre-extracted embedding from a random different video  [recommended]
      (b) A random unit vector (if no negative video available)
    """

    def __init__(self,
                 feature_utils,        # MMAudio FeaturesUtils
                 cavp_model,           # Diff-Foley CAVP stage-1 model
                 device: torch.device,
                 contrastive_lambda: float = 0.5,
                 cavp_freq_bins: int = 64,
                 cavp_time_bins: int = 128):
        self.feature_utils       = feature_utils
        self.cavp                = cavp_model
        self.device              = device
        self.contrastive_lambda  = contrastive_lambda
        self.cavp_freq_bins      = cavp_freq_bins
        self.cavp_time_bins      = cavp_time_bins

    def _decode_to_mel(self, z: torch.Tensor) -> torch.Tensor:
        """Differentiable: MMAudio latent (B, seq, dim) → mel (float32).
        Bypasses AutoEncoderModule.decode() @inference_mode decorator."""
        inner_vae = self.feature_utils.tod.vae
        vae_dtype = next(inner_vae.parameters()).dtype
        mel = inner_vae.decode(z.to(vae_dtype).transpose(1, 2))
        return mel.float()

    def _embed_audio(self, mel: torch.Tensor) -> torch.Tensor:
        """mel: (B, 128, T) — CAVP CNN14 expects (B, 128, T)."""
        if mel.dim() == 4:
            mel = mel.squeeze(1)
        ea = self.cavp.encode_spec(mel, normalize=True)
        if ea.dim() == 3:
            ea = ea.mean(dim=-1)
        return ea  # (B, 512)

    def contrastive_loss(self,
                         ea:     torch.Tensor,
                         ev_pos: torch.Tensor,
                         ev_neg: torch.Tensor,
                         mode:   str) -> torch.Tensor:
        """
        mode determines what loss is used for the ATTRACTION term:
          'cosine_contrastive'  : cosine attraction + cosine repulsion
          'gram_contrastive'    : gram  attraction + gram  repulsion
          'signed_gram_contrastive': signed_gram attraction + gram repulsion
        """
        ev_pos = ev_pos.to(ea.device)
        ev_neg = ev_neg.to(ea.device)

        if "gram" in mode:
            if "signed" in mode:
                attract = _gram_volume(ea, ev_pos) - 0.5 * (-_cosine_loss(ea, ev_pos))
            else:
                attract = _gram_volume(ea, ev_pos)
            repel   = _gram_volume(ea, ev_neg)
        else:
            # cosine mode
            attract = _cosine_loss(ea, ev_pos)        # already negative → minimise
            repel   = -_cosine_loss(ea, ev_neg)       # flip to repel

        return attract - self.contrastive_lambda * repel

    def guidance_step(self,
                      x_t:    torch.Tensor,
                      t:      float,
                      v_cfg:  torch.Tensor,
                      ev_pos: torch.Tensor,
                      ev_neg: torch.Tensor,
                      mode:   str,
                      eta:    float) -> torch.Tensor:
        x1_hat = (x_t + (1.0 - t) * v_cfg.detach()).float().detach().requires_grad_(True)

        mel  = self._decode_to_mel(x1_hat)    # (B, 128, T)
        ea   = self._embed_audio(mel)
        loss = self.contrastive_loss(ea, ev_pos, ev_neg, mode)
        grad = torch.autograd.grad(loss, x1_hat)[0]

        max_norm = grad.abs().max().clamp(min=1e-6)
        grad     = grad / max_norm
        return (-eta * grad.to(v_cfg.dtype)).detach()
