"""
AudioGRAM_Flow_CAVMAE – GRAM guidance using CAV-MAE encoder on MMAudio.

Identical flow-matching guidance logic as AudioGRAM_Flow, but uses the
CAV-MAE-Scale+ encoder instead of CAVP for both video embeddings (ev) and
audio embeddings (ea).  This tests whether a more powerful AV encoder
produces better guidance signals.

CAV-MAE video features replace CAVP video features for ev computation.
CAV-MAE audio features (from decoded mel) replace CAVP audio features for ea.
"""

from __future__ import annotations
import torch
import torch.nn.functional as F


# ── Guidance loss functions (identical to AudioGRAM_Flow) ─────────────────────

def _cosine_loss(ea, ev):
    ea_n = F.normalize(ea, dim=-1)
    ev_n = F.normalize(ev.expand_as(ea_n), dim=-1)
    return -(ea_n * ev_n).sum(dim=-1).mean()


def _gram_loss(ea, ev):
    ea_n = F.normalize(ea, dim=-1)
    ev_n = F.normalize(ev.expand_as(ea_n), dim=-1)
    g_aa = (ea_n * ea_n).sum(-1)
    g_av = (ea_n * ev_n).sum(-1)
    g_vv = (ev_n * ev_n).sum(-1)
    det  = g_aa * g_vv - g_av * g_av
    return det.clamp(min=1e-8).sqrt().mean()


def _signed_gram_loss(ea, ev):
    return _gram_loss(ea, ev) - 0.5 * (-_cosine_loss(ea, ev))


_LOSS_FN = {
    "cosine":      _cosine_loss,
    "gram":        _gram_loss,
    "signed_gram": _signed_gram_loss,
}


# ── Mel format adapter for CAV-MAE ────────────────────────────────────────────

def _mmaudio_mel_to_cavmae_mel(mel: torch.Tensor,
                                 target_freq_bins: int = 128,
                                 target_time_bins: int = 1024) -> torch.Tensor:
    """
    Resize MMAudio's mel to CAV-MAE's expected input:
        (B, 1, 128_freq, 1024_time)

    CAV-MAE was pre-trained on AudioSet mel spectrograms with 128 bins.
    MMAudio 44k also uses 128 bins, so only the time axis may need rescaling.
    """
    if mel.dim() == 3:
        mel = mel.unsqueeze(1)

    # Ensure (B, 1, freq, time) orientation
    if mel.shape[2] > mel.shape[3]:
        mel = mel.permute(0, 1, 3, 2)

    mel_r = F.interpolate(mel.float(),
                          size=(target_freq_bins, target_time_bins),
                          mode="bilinear",
                          align_corners=False)
    return mel_r   # (B, 1, 128, 1024)


# ── CAV-MAE audio encoder wrapper ────────────────────────────────────────────

class _CAVMAEAudioBackend:
    """
    Wraps the CAV-MAE model's audio encoder to produce guidance embeddings
    from a mel spectrogram.
    """
    def __init__(self, cavmae_model, device: torch.device):
        self.model  = cavmae_model
        self.device = device

    def embed_audio(self, mel: torch.Tensor) -> torch.Tensor:
        """
        mel: (B, 1, 128, 1024)  — CAV-MAE expected input format
        Returns: (B, 512) normalised audio embeddings
        """
        # CAV-MAE's audio branch takes (B, 1, T, F) or (B, F, T)?
        # The model's forward_audio_encoder expects (B, 1, 1024, 128)
        # i.e. (batch, channel, time, freq)
        mel_in = mel.permute(0, 1, 3, 2)   # (B, 1, time, freq)
        feat = self.model.forward_audio_encoder(mel_in)  # (B, 512)
        return F.normalize(feat, dim=-1)


# ── Main guidance class ────────────────────────────────────────────────────────

class FlowGRAMGuidanceCAVMAE:
    """
    GRAM guidance on MMAudio's Euler ODE using CAV-MAE audio/video encoder.
    """

    def __init__(self,
                 feature_utils,        # MMAudio FeaturesUtils
                 cavmae_model,         # CAV-MAE model
                 device: torch.device):
        self.feature_utils = feature_utils
        self.audio_backend = _CAVMAEAudioBackend(cavmae_model, device)
        self.device        = device

    def _decode_to_mel(self, z: torch.Tensor) -> torch.Tensor:
        """Differentiable: MMAudio latent (B, seq, dim) → mel (float32).
        Bypasses AutoEncoderModule.decode() @inference_mode decorator."""
        inner_vae = self.feature_utils.tod.vae
        vae_dtype = next(inner_vae.parameters()).dtype
        mel = inner_vae.decode(z.to(vae_dtype).transpose(1, 2))
        return mel.float()

    def guidance_step(self,
                      x_t: torch.Tensor,
                      t: float,
                      v_cfg: torch.Tensor,
                      ev: torch.Tensor,
                      mode: str,
                      eta: float) -> torch.Tensor:
        loss_fn = _LOSS_FN[mode]

        x1_hat = (x_t + (1.0 - t) * v_cfg.detach()).float().detach().requires_grad_(True)

        mel_mm   = self._decode_to_mel(x1_hat)
        mel_cm   = _mmaudio_mel_to_cavmae_mel(mel_mm)
        ea       = self.audio_backend.embed_audio(mel_cm)   # (B, 512)
        ev_b     = ev.to(ea.device).unsqueeze(0).expand_as(ea)

        loss = loss_fn(ea, ev_b)
        grad = torch.autograd.grad(loss, x1_hat)[0]

        max_norm = grad.abs().max().clamp(min=1e-6)
        grad     = grad / max_norm

        return (-eta * grad.to(v_cfg.dtype)).detach()
