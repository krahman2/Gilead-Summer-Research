"""
AudioGRAM_Flow – GRAM guidance on MMAudio's flow-matching Euler ODE.

Guidance signal:  CAVP cosine / Gramian volume, computed on the x1-estimate
decoded from MMAudio's latent space.

Key formula (flow-matching x1 estimate):
    x1_hat  = x_t + (1 - t) * v_cfg(x_t, t)
    mel     = tod_vae.decode(x1_hat)  [differentiable - bypasses @inference_mode]
    mel_cavp = resample_to_cavp(mel)  [resize to 64 mel-bins @ 22050 Hz format]
    ea      = cavp.encode_spec(mel_cavp)
    loss    = guidance_loss(ea, ev)
    grad    = ∇_{x_t} loss  (via autograd)
    v_guided = v_cfg - eta * grad
"""

from __future__ import annotations
import torch
import torch.nn.functional as F


# ── Guidance loss functions ────────────────────────────────────────────────────

def _cosine_loss(ea: torch.Tensor, ev: torch.Tensor) -> torch.Tensor:
    """Negative cosine similarity (minimise → maximise alignment)."""
    ea_n = F.normalize(ea, dim=-1)
    ev_n = F.normalize(ev.expand_as(ea_n), dim=-1)
    return -(ea_n * ev_n).sum(dim=-1).mean()


def _gram_loss(ea: torch.Tensor, ev: torch.Tensor) -> torch.Tensor:
    """Gramian volume of the 2×512 parallelotope – minimise → collapse to a line."""
    ea_n = F.normalize(ea, dim=-1)          # (B, D)
    ev_n = F.normalize(ev.expand_as(ea_n), dim=-1)
    # G = [[ea·ea, ea·ev], [ev·ea, ev·ev]] – batch-averaged diagonal
    g_aa = (ea_n * ea_n).sum(-1)            # ~1
    g_av = (ea_n * ev_n).sum(-1)
    g_vv = (ev_n * ev_n).sum(-1)            # ~1
    det = g_aa * g_vv - g_av * g_av         # det(G)
    return det.clamp(min=1e-8).sqrt().mean()


def _signed_gram_loss(ea: torch.Tensor, ev: torch.Tensor) -> torch.Tensor:
    """Signed GRAM: Gramian volume – λ·cosine (breaks sign ambiguity)."""
    return _gram_loss(ea, ev) - 0.5 * (-_cosine_loss(ea, ev))


_LOSS_FN = {
    "cosine":      _cosine_loss,
    "gram":        _gram_loss,
    "signed_gram": _signed_gram_loss,
}


# ── Mel format adapter ─────────────────────────────────────────────────────────

def _mmaudio_mel_to_cavp_mel(mel: torch.Tensor,
                               target_freq_bins: int = 64,
                               target_time_bins: int = 128) -> torch.Tensor:
    """
    Resize MMAudio's mel spectrogram to CAVP's expected input format.

    MMAudio (44k): (B, 1, T_frames, 128_bins)  or  (B, 128_bins, T_frames)
    CAVP expects:  (B, 1, 64_bins, T_frames)

    We bilinearly interpolate – the gradient flows through F.interpolate.
    """
    # Normalise to (B, 1, freq, time)
    if mel.dim() == 3:
        mel = mel.unsqueeze(1)          # (B, 1, freq, time) if freq=128

    # MMAudio's tod vae outputs (B, 1, time, freq) — check and permute
    # Shape probe: if dim-2 > dim-3, it's (B,1,time,freq) → transpose
    if mel.shape[2] > mel.shape[3]:
        mel = mel.permute(0, 1, 3, 2)  # → (B, 1, freq, time)

    # Resize to CAVP's (B, 1, target_freq_bins, target_time_bins)
    mel_r = F.interpolate(mel.float(),
                          size=(target_freq_bins, target_time_bins),
                          mode="bilinear",
                          align_corners=False)
    return mel_r                        # (B, 1, 64, 128)


# ── Main guidance class ────────────────────────────────────────────────────────

class FlowGRAMGuidance:
    """
    Wraps CAVP + MMAudio's tod_vae to compute gradient-based guidance
    on MMAudio's flow-matching latent space.
    """

    def __init__(self,
                 feature_utils,        # mmaudio FeaturesUtils (has .tod)
                 cavp_model,           # Diff-Foley CAVP stage-1 model
                 device: torch.device,
                 cavp_freq_bins: int = 64,
                 cavp_time_bins: int = 128):
        self.feature_utils  = feature_utils
        self.cavp           = cavp_model
        self.device         = device
        self.cavp_freq_bins = cavp_freq_bins
        self.cavp_time_bins = cavp_time_bins

    # ── internal helpers ───────────────────────────────────────────────────────

    def _decode_to_mel(self, z: torch.Tensor) -> torch.Tensor:
        """
        Differentiable decode: MMAudio latent (B, seq, dim) → mel (float32).

        AutoEncoderModule.decode() is decorated @torch.inference_mode() which
        kills gradient flow.  We call the inner VAE.decode() directly — it has
        no such decorator and supports autograd.

        Shape: z (B, latent_seq, latent_dim) → mel (B, 128, T_frames)
        """
        inner_vae = self.feature_utils.tod.vae   # VAE, no @inference_mode
        vae_dtype  = next(inner_vae.parameters()).dtype    # bfloat16
        mel = inner_vae.decode(z.to(vae_dtype).transpose(1, 2))
        return mel.float()   # (B, 128, T) in float32

    def _embed_audio(self, mel: torch.Tensor) -> torch.Tensor:
        """
        mel: (B, 128, T) from MMAudio VAE — CAVP CNN14 expects (B, 128, T).
        Both use 128 mel bins, so no resizing needed.
        encode_spec adds unsqueeze(1) internally.
        """
        if mel.dim() == 4:
            mel = mel.squeeze(1)   # (B, 128, T)
        ea = self.cavp.encode_spec(mel, normalize=True)
        if ea.dim() == 3:
            ea = ea.mean(dim=-1)
        return ea  # (B, 512)

    # ── public API ─────────────────────────────────────────────────────────────

    def guidance_step(self,
                      x_t: torch.Tensor,
                      t: float,
                      v_cfg: torch.Tensor,
                      ev: torch.Tensor,
                      mode: str,
                      eta: float) -> torch.Tensor:
        """
        Compute the guidance correction to velocity.

        x_t   : (B, seq_len, latent_dim)  — current FM state
        t     : float in [0, 1]           — current flow time
        v_cfg : (B, seq_len, latent_dim)  — CFG velocity (detached)
        ev    : (512,)                    — CAVP video embedding
        mode  : 'cosine' | 'gram' | 'signed_gram'
        eta   : float                     — guidance step size

        Returns: velocity correction  (B, seq_len, latent_dim)
        """
        loss_fn = _LOSS_FN[mode]

        # Estimate clean audio latent from flow-matching formula:
        #   x1_hat = x_t + (1 - t) * v_cfg
        # Gradient flows through x1_hat → decode → ea → loss
        # Estimate clean latent; detach then re-require grad to make it a leaf
        x1_hat = (x_t + (1.0 - t) * v_cfg.detach()).float().detach().requires_grad_(True)

        # Decode → mel (MMAudio format) → resize → CAVP format
        mel  = self._decode_to_mel(x1_hat)               # (B, 128, T)
        ea   = self._embed_audio(mel)                   # (B, 512)
        ev_b = ev.to(ea.device).unsqueeze(0).expand_as(ea)  # (B, 512)

        loss = loss_fn(ea, ev_b)
        grad = torch.autograd.grad(loss, x1_hat)[0]    # (B, seq, dim)

        # Clamp gradient for stability
        max_norm = grad.abs().max().clamp(min=1e-6)
        grad = grad / max_norm

        # Subtract from velocity: lower loss ↔ better A-V alignment
        correction = -eta * grad.to(v_cfg.dtype)
        return correction.detach()
