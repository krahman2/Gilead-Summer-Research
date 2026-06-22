"""
AudioGRAM_CAVMAE — DDIM sampler with CAV-MAE guidance.

Identical DDIM loop to AudioGRAM/sampler.py, but imports GRAMGuidanceCAVMAE
instead of GRAMGuidance.  No trained classifier modes (cg/double) are included
here — the focus is the clean ablation: CFG only vs. CAV-MAE guidance.

Modes
-----
  off          Unconditional (no guidance)
  cfg          Classifier-free guidance only
  cosine       CFG + CAV-MAE cosine alignment  (L = 1 − cos)
  gram         CFG + bi-modal CAV-MAE volume    (sign-ambiguous, comparison only)
  signed_gram  CFG + signed CAV-MAE GRAM        [recommended]
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from tqdm import tqdm
from typing import Optional

VALID_MODES = ("off", "cfg", "cosine", "gram", "signed_gram")

_NEEDS_CAVMAE = {"cosine", "gram", "signed_gram"}
_MODE_TO_OBJECTIVE = {
    "cosine":      "cosine",
    "gram":        "gram",
    "signed_gram": "signed_gram",
}

LATENT_C, LATENT_H, LATENT_W = 4, 16, 64


def _expand(t: torch.Tensor, ndim: int) -> torch.Tensor:
    while t.dim() < ndim:
        t = t.unsqueeze(-1)
    return t


class AblationSamplerCAVMAE:
    """
    DDIM sampler with CAV-MAE alignment guidance.

    Parameters
    ----------
    ldm          : Diff-Foley LatentDiffusion  (frozen)
    device       : torch.device
    ddim_steps   : number of DDIM denoising steps (default 50)
    cfg_scale    : CFG scale (Diff-Foley default 4.5)
    gram_eta     : base guidance step size η
    gram_warmup  : fraction of steps before CAV-MAE guidance activates
    gram_lam     : λ in signed_gram
    gram_grad_clip: max gradient norm
    use_x0_estimate: decode x̂₀ (DPS-x0) instead of noisy z_t
    adaptive_eta : linearly decay η_t over sampling loop
    cavmae_ckpt  : path to cavmae_vgg.pth
    cavmae_src   : path to cav-mae/src directory
    """

    def __init__(
        self,
        ldm,
        device: torch.device,
        ddim_steps: int = 50,
        cfg_scale: float = 4.5,
        gram_eta: float = 0.1,
        gram_warmup: float = 0.3,
        gram_lam: float = 1.0,
        gram_grad_clip: float = 1.0,
        use_x0_estimate: bool = True,
        adaptive_eta: bool = True,
        cavmae_ckpt: str = "./diff_foley_ckpt/cavmae_vgg.pth",
        cavmae_src: str = "../cav-mae/src",
    ):
        self.ldm             = ldm
        self.device          = device
        self.ddim_steps      = ddim_steps
        self.cfg_scale       = cfg_scale
        self.gram_eta        = gram_eta
        self.gram_warmup     = gram_warmup
        self.gram_lam        = gram_lam
        self.gram_grad_clip  = gram_grad_clip
        self.use_x0_estimate = use_x0_estimate
        self.adaptive_eta    = adaptive_eta
        self.cavmae_ckpt     = cavmae_ckpt
        self.cavmae_src      = cavmae_src

        self._build_schedule()

    def _build_schedule(self):
        alphas_cpu = self.ldm.alphas_cumprod.cpu()
        T          = len(alphas_cpu)
        step_size  = T // self.ddim_steps
        ts         = torch.arange(0, T, step_size)[:self.ddim_steps]
        ts_desc    = ts.flip(0)
        ts_prev    = torch.cat([ts[:1], ts[:-1]]).flip(0)
        self.timesteps       = ts_desc.to(self.device)
        self.alpha_bars      = alphas_cpu[ts_desc].to(self.device)
        self.alpha_bars_prev = alphas_cpu[ts_prev].to(self.device)

    def _eta_at(self, t_idx: int) -> float:
        if not self.adaptive_eta:
            return self.gram_eta
        frac = t_idx / max(self.ddim_steps - 1, 1)
        return self.gram_eta * (1.0 - frac)

    def _t_vec(self, t_idx: int, B: int) -> torch.Tensor:
        return self.timesteps[t_idx].unsqueeze(0).expand(B)

    def _noise_uncond(self, z_t, t_idx, uncond):
        t = self._t_vec(t_idx, z_t.shape[0])
        with torch.no_grad():
            return self.ldm.apply_model(z_t, t, uncond)

    def _noise_cfg(self, z_t, t_idx, cond, uncond):
        t    = self._t_vec(t_idx, z_t.shape[0])
        x_in = torch.cat([z_t] * 2)
        t_in = torch.cat([t]   * 2)
        c_in = torch.cat([uncond, cond])
        with torch.no_grad():
            out = self.ldm.apply_model(x_in, t_in, c_in)
        nu, nc = out.chunk(2)
        return nu, nc

    def _ddim_step(self, z_t, noise_pred, t_idx, eta=0.0):
        ab      = _expand(self.alpha_bars[t_idx],      z_t.dim())
        ab_prev = _expand(self.alpha_bars_prev[t_idx], z_t.dim())
        x0_pred = (z_t - (1 - ab).sqrt() * noise_pred) / ab.sqrt()
        z_prev  = ab_prev.sqrt() * x0_pred + (1 - ab_prev).sqrt() * noise_pred
        return z_prev

    @torch.no_grad()
    def sample(
        self,
        mode: str,
        cond: torch.Tensor,
        uncond: torch.Tensor,
        latent_shape: tuple,
        ev: Optional[torch.Tensor] = None,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Run DDIM denoising under the specified guidance mode.

        Parameters
        ----------
        mode         : one of VALID_MODES
        cond         : (B, T, 768) from ldm.get_learned_conditioning()
        uncond       : (B, T, 768) zeros
        latent_shape : (B, 4, 16, 64)
        ev           : (512,) CAV-MAE clip-level VIDEO embedding for this window.
                       Required for cosine / gram / signed_gram modes.
        seed         : RNG seed
        """
        assert mode in VALID_MODES, f"Unknown mode {mode!r}. Valid: {VALID_MODES}"
        if mode in _NEEDS_CAVMAE:
            assert ev is not None, f"mode={mode!r} requires ev= (CAV-MAE video embedding)."

        if seed is not None:
            torch.manual_seed(seed)

        # Build CAV-MAE guidance object once per window
        cavmae_guide = None
        if mode in _NEEDS_CAVMAE:
            from AudioGRAM_CAVMAE.gram_guidance import GRAMGuidanceCAVMAE
            cavmae_guide = GRAMGuidanceCAVMAE(
                ldm=self.ldm,
                device=self.device,
                ev=ev,
                cavmae_ckpt=self.cavmae_ckpt,
                cavmae_src=self.cavmae_src,
            )

        z_t = torch.randn(latent_shape, device=self.device)
        warmup_idx = int(self.ddim_steps * self.gram_warmup)

        for t_idx in tqdm(range(self.ddim_steps), desc=f"[{mode}]", leave=False):

            # ── Step 1: noise prediction ──────────────────────────────────────
            if mode == "off":
                noise_pred = self._noise_uncond(z_t, t_idx, uncond)
            else:   # cfg / cosine / gram / signed_gram
                nu, nc = self._noise_cfg(z_t, t_idx, cond, uncond)
                noise_pred = nu + self.cfg_scale * (nc - nu)

            # ── Step 2: DDIM update ───────────────────────────────────────────
            z_t = self._ddim_step(z_t, noise_pred, t_idx)

            # ── Step 3: CAV-MAE latent correction ─────────────────────────────
            if mode in _NEEDS_CAVMAE and t_idx >= warmup_idx:
                eta_t = self._eta_at(t_idx)
                z_t = cavmae_guide.guidance_step(
                    z_t,
                    noise_pred=noise_pred if self.use_x0_estimate else None,
                    alpha_bar=float(self.alpha_bars[t_idx].item())
                              if self.use_x0_estimate else None,
                    objective=_MODE_TO_OBJECTIVE[mode],
                    eta=eta_t,
                    lam=self.gram_lam,
                    grad_clip=self.gram_grad_clip,
                )

        return z_t
