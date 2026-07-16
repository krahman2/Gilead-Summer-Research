"""
AudioGRAM_Flow_CLAP - Multi-modal guidance: visual (CAVP Gram) + text (CLAP cosine).

Novel contribution: First V2A paper to combine Gram-based audio-visual guidance
with semantic text guidance at inference time.

Loss = w_vis * signed_gram(ea_cavp, ev_cavp)
     + w_txt * clap_cosine(ea_clap, et_clap)

  ea_cavp : CAVP embedding of the generated audio mel  [CAVP space]
  ev_cavp : CAVP embedding of the input video          [CAVP space]
  ea_clap : CLAP embedding of the generated audio mel  [CLAP space]
  et_clap : CLAP embedding of the text prompt          [CLAP space, frozen]

Why two separate embedding spaces?
  - CAVP (CNN14) captures low-level temporal audio-visual synchrony
  - CLAP (HTSAT transformer) captures high-level semantic audio-text alignment
  - Combining both creates complementary constraints:
      - "Does the audio SOUND like what's happening in the video frame-by-frame?"  (CAVP)
      - "Does the audio DESCRIBE what the text says semantically?"                 (CLAP)

Audio-CLAP embedding path:
  latent ? VAE decode ? mel (B, 128, T)
         ? resize to CLAP format (B, 1, 64, 1024)
         ? feed to CLAP audio backbone directly (bypass processor)
         ? project to 512-d CLAP embedding space

This keeps the gradient chain differentiable through the VAE and CLAP encoder.
"""

from __future__ import annotations
import logging
import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)

# CLAP config for laion/larger_clap_general
# ClapProcessor produces (B, 1, time=1001, freq=64) for 1 second at 48kHz
_CLAP_MEL_FREQ  = 64    # mel bins
_CLAP_MEL_TIME  = 1001  # time frames


# ?? Loss functions ?????????????????????????????????????????????????????????????

def _cosine_loss(ea: torch.Tensor, ev: torch.Tensor) -> torch.Tensor:
    """Returns negative cosine similarity (minimise to align)."""
    ea_n = F.normalize(ea, dim=-1)
    ev_n = F.normalize(ev.expand_as(ea_n), dim=-1)
    return -(ea_n * ev_n).sum(dim=-1).mean()


def _gram_volume(ea: torch.Tensor, ev: torch.Tensor) -> torch.Tensor:
    ea_n = F.normalize(ea, dim=-1)
    ev_n = F.normalize(ev.expand_as(ea_n), dim=-1)
    g_aa = (ea_n * ea_n).sum(-1)
    g_av = (ea_n * ev_n).sum(-1)
    g_vv = (ev_n * ev_n).sum(-1)
    return (g_aa * g_vv - g_av * g_av).clamp(min=1e-8).sqrt().mean()


def _signed_gram(ea: torch.Tensor, ev: torch.Tensor) -> torch.Tensor:
    return _gram_volume(ea, ev) - 0.5 * (-_cosine_loss(ea, ev))


# ?? Mel adapters ???????????????????????????????????????????????????????????????

def _mel_to_clap(mel: torch.Tensor) -> torch.Tensor:
    """
    Convert MMAudio mel (B, 128, T) to CLAP expected input (B, 1, 1001, 64).
    ClapProcessor produces (B, 1, time=1001, freq=64) for laion/larger_clap_general.
    """
    if mel.dim() == 3:
        mel = mel.unsqueeze(1)              # (B, 1, 128, T)
    if mel.shape[2] > mel.shape[3]:
        mel = mel.permute(0, 1, 3, 2)      # ensure (B, 1, freq, time)
    # Resize to (B, 1, 64, 1001) first
    mel_r = F.interpolate(mel.float(),
                          size=(_CLAP_MEL_FREQ, _CLAP_MEL_TIME),
                          mode="bilinear", align_corners=False)  # (B, 1, 64, 1001)
    # CLAP expects (B, 1, time, freq)
    return mel_r.permute(0, 1, 3, 2)   # (B, 1, 1001, 64)


# ?? CLAP audio embedding (with gradient) ??????????????????????????????????????

def embed_audio_with_clap(clap_model, mel: torch.Tensor) -> torch.Tensor:
    """
    Get CLAP audio embedding with gradient flow through the mel.

    Instead of using ClapProcessor (which processes raw waveforms), we feed
    the mel spectrogram directly to the CLAP audio backbone. This preserves
    gradients from the mel all the way back to the VAE latent.

    mel: (B, 128, T) - MMAudio decoded mel
    Returns: (B, 512) normalised CLAP audio embedding
    """
    mel_clap = _mel_to_clap(mel)            # (B, 1, 64, 1024)

    # Access CLAP audio backbone directly
    # transformers.ClapModel.audio_model is a ClapAudioModel
    # its forward(input_features) takes (B, 1, freq, time) or (B, freq, time)
    audio_out = clap_model.audio_model(input_features=mel_clap)
    # pooler_output: (B, hidden_size)  -- e.g. 768 for HTSAT-base
    pooled = audio_out.pooler_output

    # Project to shared 512-d CLAP embedding space
    ea = clap_model.audio_projection(pooled)
    return F.normalize(ea, dim=-1)


# ?? Main guidance class ????????????????????????????????????????????????????????

class TextGuidedFlowGRAM:
    """
    Multi-modal inference-time guidance combining:
      - CAVP signed Gram  (audio-visual)
      - CLAP text cosine  (audio-text / semantic)

    Total loss = visual_weight * signed_gram(ea_cavp, ev)
               + text_weight   * (-cosine(ea_clap,   et))
    """

    def __init__(self,
                 feature_utils,
                 cavp_model,
                 clap_model,
                 device: torch.device,
                 visual_weight: float = 1.0,
                 text_weight:   float = 0.5):
        self.feature_utils = feature_utils
        self.cavp          = cavp_model
        self.clap          = clap_model
        self.device        = device
        self.visual_weight = visual_weight
        self.text_weight   = text_weight

    def _decode_to_mel(self, z: torch.Tensor) -> torch.Tensor:
        """Differentiable: MMAudio latent ? mel (float32)."""
        inner_vae = self.feature_utils.tod.vae
        vae_dtype = next(inner_vae.parameters()).dtype
        mel = inner_vae.decode(z.to(vae_dtype).transpose(1, 2))
        return mel.float()

    def _embed_audio_cavp(self, mel: torch.Tensor) -> torch.Tensor:
        """CAVP audio embedding (B, 512) from mel (B, 128, T)."""
        if mel.dim() == 4:
            mel = mel.squeeze(1)
        ea = self.cavp.encode_spec(mel, normalize=True)
        if ea.dim() == 3:
            ea = ea.mean(dim=-1)
        return ea

    def guidance_step(self,
                      x_t:   torch.Tensor,
                      t:     float,
                      v_cfg: torch.Tensor,
                      ev:    torch.Tensor,    # CAVP video embedding (512,)
                      et:    torch.Tensor,    # CLAP text embedding  (512,)
                      eta:   float) -> torch.Tensor:
        """
        Compute combined visual + text guidance correction.

        Gradient flows through:
          latent -> VAE -> mel -> CAVP encoder (visual loss)
                               -> CLAP encoder (text loss)
        """
        x1_hat = (x_t + (1.0 - t) * v_cfg.detach()).float().detach().requires_grad_(True)
        mel = self._decode_to_mel(x1_hat)

        loss = torch.zeros(1, device=x1_hat.device)

        # ?? Visual term: CAVP signed Gram ?????????????????????????????????????
        if self.visual_weight > 0.0:
            ea_cavp = self._embed_audio_cavp(mel)
            ev_b    = ev.to(ea_cavp.device)
            visual_loss = _signed_gram(ea_cavp, ev_b)
            loss = loss + self.visual_weight * visual_loss

        # ?? Text term: CLAP cosine ?????????????????????????????????????????????
        if self.text_weight > 0.0:
            try:
                ea_clap   = embed_audio_with_clap(self.clap, mel)
                et_b      = et.to(ea_clap.device)
                text_loss = _cosine_loss(ea_clap, et_b)    # neg cosine ? minimise
                loss = loss + self.text_weight * text_loss
            except Exception as e:
                log.warning("CLAP embedding failed (skipping text term): %s", e)

        grad = torch.autograd.grad(loss, x1_hat)[0]
        max_norm = grad.abs().max().clamp(min=1e-6)
        grad     = grad / max_norm
        return (-eta * grad.to(v_cfg.dtype)).detach()
