"""
AudioGRAM_CAVMAE — GRAM guidance using CAV-MAE as the sole AV encoder.

This is a stripped-down version of AudioGRAM/gram_guidance.py with:
  - Only the CAV-MAE backend (no CAVP fallback, no CLAP text backend).
  - The same three loss functions: cosine, gram, signed_gram.
  - The same x̂₀ DPS-x0 decoding trick and adaptive-eta support.

The only object you need from this module is GRAMGuidanceCAVMAE.
It is initialised once per 32-frame window with the window's CAV-MAE
video embedding ev, then called at every DDIM step.

Why a separate file (not just use_cavmae=True in AudioGRAM)?
-------------------------------------------------------------
Keeping this folder self-contained means the two experiments can be run,
compared, and iterated on completely independently.  If you break something
in AudioGRAM_CAVMAE, AudioGRAM still runs cleanly.
"""

from __future__ import annotations

import sys
import os
from pathlib import Path
from typing import Optional, Literal

import torch
import torch.nn.functional as F

ObjectiveType = Literal["cosine", "gram", "signed_gram"]
VALID_OBJECTIVES: tuple[str, ...] = ("cosine", "gram", "signed_gram")

_DEFAULT_CAVMAE_SRC  = str(Path(__file__).parent.parent / "Diff-Foley" / "cav-mae" / "src")
_DEFAULT_CAVMAE_CKPT = str(Path(__file__).parent.parent / "Diff-Foley" / "inference" /
                           "diff_foley_ckpt" / "cavmae_vgg.pth")


# ── Loss functions (identical to AudioGRAM) ───────────────────────────────────

def _cosine_loss(ev: torch.Tensor, ea: torch.Tensor) -> torch.Tensor:
    return (1.0 - (ev * ea).sum(dim=-1)).mean()


def _gram_loss(ev: torch.Tensor, ea: torch.Tensor) -> torch.Tensor:
    vv = (ev * ev).sum(dim=-1)
    aa = (ea * ea).sum(dim=-1)
    va = (ev * ea).sum(dim=-1)
    return torch.sqrt((vv * aa - va ** 2).abs().clamp(min=1e-8)).mean()


def _signed_gram_loss(ev: torch.Tensor, ea: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
    return _gram_loss(ev, ea) + lam * _cosine_loss(ev, ea)


# ── CAV-MAE audio embedding ───────────────────────────────────────────────────

class _CAVMAEAudioEncoder:
    """
    Wraps CAV-MAE's audio branch for differentiable mel → embedding.

    CAV-MAE expects mel spectrograms of shape (B, 1, 128, 1024).
    Diff-Foley's VAE decoder produces (B, 1, 128, 512); we pad time → 1024.
    """

    def __init__(self, model, device: torch.device):
        self.model  = model
        self.device = device

    def embed_audio(self, mel: torch.Tensor) -> torch.Tensor:
        """
        mel : (B, mel_bins, T) decoded by Diff-Foley's VAE.
        Returns (B, 512) normalised, differentiable w.r.t. mel.
        """
        B, H, W = mel.shape
        x = mel.unsqueeze(1)              # (B, 1, H, W)
        if W < 1024:
            x = F.pad(x, (0, 1024 - W))
        elif W > 1024:
            x = x[:, :, :, :1024]
        ea = self.model.forward_audio_encoder(x)   # CAV-MAE audio branch
        return F.normalize(ea, dim=-1)


# ── Main guidance class ───────────────────────────────────────────────────────

class GRAMGuidanceCAVMAE:
    """
    Latent correction using CAV-MAE audio-visual alignment.

    Parameters
    ----------
    ldm          : Diff-Foley LatentDiffusion  (frozen)
    device       : torch.device
    ev           : (512,) CAV-MAE clip-level VIDEO embedding for this window.
                   Extracted by CAVMAEVideoEncoder.extract() in run_ablation.py.
    cavmae_ckpt  : path to cavmae_vgg.pth
    cavmae_src   : path to cav-mae/src directory
    """

    def __init__(
        self,
        ldm,
        device: torch.device,
        ev: torch.Tensor,
        cavmae_ckpt: str = _DEFAULT_CAVMAE_CKPT,
        cavmae_src:  str = _DEFAULT_CAVMAE_SRC,
    ):
        self.ldm    = ldm
        self.device = device

        # Load CAV-MAE (shared between video and audio branches)
        cavmae_src = str(Path(cavmae_src).resolve())
        if cavmae_src not in sys.path:
            sys.path.insert(0, cavmae_src)

        try:
            from models import CAVMAE  # noqa: F401
        except ImportError:
            raise ImportError(
                "CAV-MAE source not found.\n"
                f"Expected path: {cavmae_src}\n"
                "Run:  python AudioGRAM_CAVMAE/setup_cavmae.py"
            )

        from models import CAVMAE

        print(f"[GRAMGuidanceCAVMAE] Loading CAV-MAE from {cavmae_ckpt}")
        model = CAVMAE()
        sd = torch.load(cavmae_ckpt, map_location="cpu")
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        model.load_state_dict(sd, strict=False)
        cavmae_model = model.to(device).eval()

        self._audio = _CAVMAEAudioEncoder(cavmae_model, device)

        # Pre-normalise video embedding
        self.ev = F.normalize(ev.to(device).view(1, -1), dim=-1)   # (1, 512)

    def guidance_step(
        self,
        z_t: torch.Tensor,
        noise_pred: Optional[torch.Tensor] = None,
        alpha_bar: Optional[float] = None,
        objective: ObjectiveType = "signed_gram",
        eta: float = 0.1,
        lam: float = 1.0,
        grad_clip: float = 1.0,
    ) -> torch.Tensor:
        """
        Apply one latent correction step using CAV-MAE alignment.

        Parameters are identical to AudioGRAM/gram_guidance.py GRAMGuidance.guidance_step().
        See that file for full documentation.

        Returns updated z_t (same shape, detached).
        """
        assert objective in VALID_OBJECTIVES, \
            f"Unknown objective {objective!r}. Choose from {VALID_OBJECTIVES}"

        ev  = self.ev
        z_u = z_t.clone().detach().requires_grad_(True)

        with torch.enable_grad():
            # DPS-x0: decode clean estimate x̂₀ if noise_pred available
            if noise_pred is not None and alpha_bar is not None:
                ab = torch.tensor(alpha_bar, device=self.device)
                x0_hat = (z_u - (1.0 - ab).sqrt() * noise_pred.detach()) / ab.sqrt()
                decode_input = x0_hat
            else:
                decode_input = z_u

            mel = self.ldm.first_stage_model.decode(decode_input)[:, 0, :, :]

            ea   = self._audio.embed_audio(mel)
            ev_n = F.normalize(ev.expand(ea.shape[0], -1), dim=-1)
            ea_n = F.normalize(ea, dim=-1)

            if objective == "cosine":
                loss = _cosine_loss(ev_n, ea_n)
            elif objective == "gram":
                loss = _gram_loss(ev_n, ea_n)
            else:
                loss = _signed_gram_loss(ev_n, ea_n, lam=lam)

        grad = torch.autograd.grad(loss, z_u)[0]

        if grad_clip > 0:
            gn = grad.norm()
            if gn > grad_clip:
                grad = grad * (grad_clip / gn)

        with torch.no_grad():
            z_u = z_u - eta * grad

        return z_u.detach()
