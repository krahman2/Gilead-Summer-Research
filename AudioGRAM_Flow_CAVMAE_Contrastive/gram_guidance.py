"""
AudioGRAM_Flow_CAVMAE_Contrastive - Most complex model.

Combines ALL novel contributions:
  1. CAV-MAE encoder  (stronger AV backbone than CAVP/CNN14)
  2. Signed Gram guidance (our Gramian volume objective)
  3. Contrastive term  (positive attraction + negative repulsion)

Loss = signed_gram(ea, ev_pos) - lambda * gram_volume(ea, ev_neg)

  ea     : CAV-MAE audio embedding of the decoded latent
  ev_pos : CAV-MAE video embedding of the TARGET video
  ev_neg : CAV-MAE video embedding of a DIFFERENT (negative) video
"""

from __future__ import annotations
import torch
import torch.nn.functional as F


# ---- Loss functions ----------------------------------------------------------

def _cosine_loss(ea: torch.Tensor, ev: torch.Tensor) -> torch.Tensor:
    ea_n = F.normalize(ea, dim=-1)
    ev_n = F.normalize(ev.expand_as(ea_n), dim=-1)
    return -(ea_n * ev_n).sum(dim=-1).mean()


def _gram_volume(ea: torch.Tensor, ev: torch.Tensor) -> torch.Tensor:
    """Gramian volume of the 2D parallelogram spanned by (ea, ev)."""
    ea_n = F.normalize(ea, dim=-1)
    ev_n = F.normalize(ev.expand_as(ea_n), dim=-1)
    g_aa = (ea_n * ea_n).sum(-1)
    g_av = (ea_n * ev_n).sum(-1)
    g_vv = (ev_n * ev_n).sum(-1)
    det  = (g_aa * g_vv - g_av * g_av).clamp(min=1e-8)
    return det.sqrt().mean()


# ---- Main guidance class -----------------------------------------------------

class ContrastiveFlowGRAMCAVMAE:
    """
    Contrastive GRAM guidance using CAV-MAE as the AV encoder.

    Positive: signed_gram(ea, ev_pos)   [align audio to target video]
    Negative: gram_volume(ea, ev_neg)   [push audio away from distractor]
    """

    def __init__(self,
                 feature_utils,
                 cavmae_model,
                 device: torch.device,
                 contrastive_lambda: float = 0.5):
        self.feature_utils      = feature_utils
        self.cavmae             = cavmae_model
        self.device             = device
        self.contrastive_lambda = contrastive_lambda

    # ---- Differentiable decode -----------------------------------------------

    def _decode_to_mel(self, z: torch.Tensor) -> torch.Tensor:
        """MMAudio latent (B, seq, dim) -> mel (float32), with gradient."""
        inner_vae = self.feature_utils.tod.vae
        vae_dtype = next(inner_vae.parameters()).dtype
        mel = inner_vae.decode(z.to(vae_dtype).transpose(1, 2))
        return mel.float()

    # ---- CAV-MAE audio embedding (differentiable) ----------------------------

    def _embed_audio(self, mel: torch.Tensor) -> torch.Tensor:
        """
        mel: (B, 128, T) decoded from MMAudio VAE.
        Returns (B, 768) normalised CAV-MAE audio embedding.

        Replicates 'audioonly' mode but stops before mlp_head to obtain
        the 768-d shared audio-visual feature vector.
        """
        # Resize to CAV-MAE expected input: freq=128, time=1024
        mel_4d = mel.unsqueeze(1) if mel.dim() == 3 else mel  # (B,1,128,T)
        if mel_4d.shape[2] > mel_4d.shape[3]:
            mel_4d = mel_4d.permute(0, 1, 3, 2)               # (B,1,freq,time)
        mel_r = F.interpolate(mel_4d.float(), size=(128, 1024),
                              mode="bilinear", align_corners=False)  # (B,1,128,1024)
        mel_r = mel_r.squeeze(1)   # (B, 128, 1024)

        # CAV-MAE internal encoder (audioonly, pre-head)
        a = mel_r.unsqueeze(1).transpose(2, 3)   # (B,1,1024,128)
        a = self.cavmae.patch_embed_a(a)          # (B, 512, 768)
        a = a + self.cavmae.pos_embed_a
        a = a + self.cavmae.modality_a
        for blk in self.cavmae.blocks_a:
            a = blk(a)
        for blk in self.cavmae.blocks_u:
            a = blk(a, "a")
        a = self.cavmae.norm_a(a)
        feat = a.mean(dim=1)   # (B, 768)
        return F.normalize(feat, dim=-1)

    # ---- Contrastive loss ----------------------------------------------------

    def contrastive_loss(self,
                         ea:     torch.Tensor,
                         ev_pos: torch.Tensor,
                         ev_neg: torch.Tensor) -> torch.Tensor:
        """signed_gram attraction + gram_volume repulsion."""
        ev_pos = ev_pos.to(ea.device)
        ev_neg = ev_neg.to(ea.device)

        attract = _gram_volume(ea, ev_pos) - 0.5 * (-_cosine_loss(ea, ev_pos))
        repel   = _gram_volume(ea, ev_neg)
        return attract - self.contrastive_lambda * repel

    # ---- Guidance step -------------------------------------------------------

    def guidance_step(self,
                      x_t:    torch.Tensor,
                      t:      float,
                      v_cfg:  torch.Tensor,
                      ev_pos: torch.Tensor,
                      ev_neg: torch.Tensor,
                      eta:    float) -> torch.Tensor:
        x1_hat = (x_t + (1.0 - t) * v_cfg.detach()).float().detach().requires_grad_(True)

        mel  = self._decode_to_mel(x1_hat)
        ea   = self._embed_audio(mel)
        loss = self.contrastive_loss(ea, ev_pos, ev_neg)
        grad = torch.autograd.grad(loss, x1_hat)[0]

        max_norm = grad.abs().max().clamp(min=1e-6)
        grad     = grad / max_norm
        return (-eta * grad.to(v_cfg.dtype)).detach()
