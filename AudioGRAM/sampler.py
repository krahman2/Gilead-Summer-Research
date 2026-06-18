"""
AudioGRAM — DDIM ablation sampler  (v2, with v2 improvements).

Eight guidance conditions + three new flags:

  --use_x0_estimate   (default True)
      At each CAVP correction step, decode the DDIM clean estimate
      x̂₀ = (z_t − √(1−ᾱ)·ε̂_stopped) / √ᾱ  instead of the noisy z_t.
      More coherent at early steps → warmup can be reduced or removed.

  --adaptive_eta      (default True)
      Linearly decay the CAVP step size:  η_t = η · (1 − t/T)
      Stronger correction when z_t is far from the manifold; lighter near end.

  Per-window ev:
      If sample() receives ev of shape (512,), it is broadcast across all
      windows (clip-level; original behaviour).
      If run_ablation.py computes ev per 32-frame window and passes it each
      call, guidance is temporally resolved — each window steered by its
      own local video embedding.

Modes
-----
  off, cfg, cg, double          — unchanged from v1
  cosine, gram, signed_gram     — CFG base + CAVP correction
  double_gram                   — double base + CAVP correction

All CAVP correction modes now receive noise_pred and alpha_bar automatically.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from tqdm import tqdm
from typing import Optional

VALID_MODES = (
    "off", "cfg", "cg", "double",
    "cosine", "gram", "signed_gram", "double_gram",
)

_NEEDS_CLASSIFIER = {"cg", "double", "double_gram"}
_NEEDS_CAVP       = {"cosine", "gram", "signed_gram", "double_gram"}
_MODE_TO_OBJECTIVE = {
    "cosine":      "cosine",
    "gram":        "gram",
    "signed_gram": "signed_gram",
    "double_gram": "signed_gram",
}

LATENT_C, LATENT_H, LATENT_W = 4, 16, 64


def _expand(t: torch.Tensor, ndim: int) -> torch.Tensor:
    while t.dim() < ndim:
        t = t.unsqueeze(-1)
    return t


class AblationSampler:
    """
    DDIM sampler for the eight-condition guidance ablation.

    Parameters
    ----------
    ldm             : Diff-Foley LatentDiffusion  (frozen)
    classifier      : Alignment classifier  (frozen; None if not needed)
    device          : torch.device
    cavp_model      : CAVP_Inference  (None if only running off/cfg/cg/double)
    ddim_steps      : number of DDIM steps
    cfg_scale       : s_cfg  (Diff-Foley default 4.5)
    cg_scale        : s_cg   (Diff-Foley default 50.0)
    gram_eta        : base step size η for CAVP correction
    gram_warmup     : fraction of steps before CAVP correction activates
                      (with use_x0=True this can safely be 0.0)
    gram_lam        : λ weight in signed_gram
    gram_grad_clip  : max gradient norm before clipping
    use_x0_estimate : decode x̂₀ instead of noisy z_t  (strongly recommended)
    adaptive_eta    : linearly decay η_t = η · (1 − t/T) over the loop
    use_cavmae      : use CAV-MAE instead of CAVP as the AV encoder
    cavmae_ckpt     : path to cavmae_vgg.pth
    clap_prompt     : text description for auxiliary CLAP loss (None = disabled)
    clap_beta       : weight on CLAP loss (default 0.5)
    """

    def __init__(
        self,
        ldm,
        classifier,
        device: torch.device,
        cavp_model=None,
        ddim_steps: int = 50,
        cfg_scale: float = 4.5,
        cg_scale: float = 50.0,
        gram_eta: float = 0.1,
        gram_warmup: float = 0.3,
        gram_lam: float = 1.0,
        gram_grad_clip: float = 1.0,
        use_x0_estimate: bool = True,
        adaptive_eta: bool = True,
        use_cavmae: bool = False,
        cavmae_ckpt: str = "./diff_foley_ckpt/cavmae_vgg.pth",
        clap_prompt: Optional[str] = None,
        clap_beta: float = 0.5,
    ):
        self.ldm             = ldm
        self.classifier      = classifier
        self.cavp_model      = cavp_model
        self.device          = device
        self.ddim_steps      = ddim_steps
        self.cfg_scale       = cfg_scale
        self.cg_scale        = cg_scale
        self.gram_eta        = gram_eta
        self.gram_warmup     = gram_warmup
        self.gram_lam        = gram_lam
        self.gram_grad_clip  = gram_grad_clip
        self.use_x0_estimate = use_x0_estimate
        self.adaptive_eta    = adaptive_eta
        self.use_cavmae      = use_cavmae
        self.cavmae_ckpt     = cavmae_ckpt
        self.clap_prompt     = clap_prompt
        self.clap_beta       = clap_beta

        self._build_schedule()

    # ── DDIM schedule ─────────────────────────────────────────────────────────

    def _build_schedule(self):
        """CPU indexing prevents PyTorch ≤1.13 CUDA/CPU tensor mismatch."""
        alphas_cpu = self.ldm.alphas_cumprod.cpu()
        T          = len(alphas_cpu)
        step_size  = T // self.ddim_steps

        ts       = torch.arange(0, T, step_size)[:self.ddim_steps]
        ts_desc  = ts.flip(0)
        ts_prev  = torch.cat([ts[:1], ts[:-1]]).flip(0)

        self.timesteps       = ts_desc.to(self.device)
        self.alpha_bars      = alphas_cpu[ts_desc].to(self.device)
        self.alpha_bars_prev = alphas_cpu[ts_prev].to(self.device)

    # ── η schedule ────────────────────────────────────────────────────────────

    def _eta_at(self, t_idx: int) -> float:
        """
        Adaptive step size: linearly decays from η to 0 over the sampling loop.
        When adaptive_eta=False, returns constant η.
        """
        if not self.adaptive_eta:
            return self.gram_eta
        frac = t_idx / max(self.ddim_steps - 1, 1)
        return self.gram_eta * (1.0 - frac)

    # ── Noise predictors ──────────────────────────────────────────────────────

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

    def _classifier_grad(self, z_t, t_idx, raw_video_feat):
        """
        ∇_{z_t} log p(y|z_t)  from the alignment classifier.
        raw_video_feat: (B, T, 512) — raw CAVP features (NOT the 768-d cond).
        """
        t    = self._t_vec(t_idx, z_t.shape[0])
        z_in = z_t.detach().requires_grad_(True)
        with torch.enable_grad():
            logits   = self.classifier(z_in, raw_video_feat, t)
            log_prob = torch.log(logits)
            grad     = torch.autograd.grad(log_prob.sum(), z_in)[0]
        return grad.detach()

    # ── DDIM update ───────────────────────────────────────────────────────────

    def _ddim_step(self, z_t, noise_pred, t_idx, eta=0.0):
        ab      = _expand(self.alpha_bars[t_idx],      z_t.dim())
        ab_prev = _expand(self.alpha_bars_prev[t_idx], z_t.dim())
        x0_pred = (z_t - (1 - ab).sqrt() * noise_pred) / ab.sqrt()
        z_prev  = ab_prev.sqrt() * x0_pred + (1 - ab_prev).sqrt() * noise_pred
        if eta > 0.0:
            ab_s      = self.alpha_bars[t_idx]
            ab_prev_s = self.alpha_bars_prev[t_idx]
            sigma = eta * ((1 - ab_prev_s) / (1 - ab_s) * (1 - ab_s / ab_prev_s)).sqrt()
            z_prev = z_prev + sigma * torch.randn_like(z_t)
        return z_prev

    # ── Public interface ──────────────────────────────────────────────────────

    @torch.no_grad()
    def sample(
        self,
        mode: str,
        cond: torch.Tensor,
        uncond: torch.Tensor,
        raw_video_feat: torch.Tensor,
        latent_shape: tuple,
        ev: Optional[torch.Tensor] = None,
        seed: Optional[int] = None,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """
        Run DDIM denoising under the specified guidance mode.

        Parameters
        ----------
        mode            : one of VALID_MODES
        cond            : (B, T, 768)  from ldm.get_learned_conditioning()
        uncond          : (B, T, 768)  zeros
        raw_video_feat  : (B, T, 512)  raw CAVP features → classifier
        latent_shape    : (B, 4, 16, 64)
        ev              : (512,) clip-level CAVP video embedding for this window.
                          Per-window ev computed in run_ablation.py gives
                          temporally resolved guidance.
        seed            : RNG seed for reproducibility across modes
        eta             : DDIM stochasticity (0 = deterministic)
        """
        assert mode in VALID_MODES, f"Unknown mode {mode!r}. Valid: {VALID_MODES}"
        if mode in _NEEDS_CLASSIFIER:
            assert self.classifier is not None, \
                f"mode={mode!r} requires classifier= in AblationSampler."
        if mode in _NEEDS_CAVP:
            assert self.cavp_model is not None, \
                f"mode={mode!r} requires cavp_model= in AblationSampler."
            assert ev is not None, \
                f"mode={mode!r} requires ev= passed to sample()."

        if seed is not None:
            torch.manual_seed(seed)

        # Build CAVP guidance object once per window call
        cavp_guide = None
        if mode in _NEEDS_CAVP:
            from AudioGRAM.gram_guidance import GRAMGuidance
            cavp_guide = GRAMGuidance(
                ldm=self.ldm,
                device=self.device,
                cavp_model=self.cavp_model,
                ev=ev,
                use_cavmae=self.use_cavmae,
                cavmae_ckpt=self.cavmae_ckpt,
                clap_prompt=self.clap_prompt,
                clap_beta=self.clap_beta,
            )

        z_t = torch.randn(latent_shape, device=self.device)
        warmup_idx = int(self.ddim_steps * self.gram_warmup)

        for t_idx in tqdm(range(self.ddim_steps), desc=f"[{mode}]", leave=False):

            sigma_t = _expand((1.0 - self.alpha_bars[t_idx]).sqrt(), z_t.dim())

            # ── Step 1: Noise prediction ──────────────────────────────────────

            if mode == "off":
                noise_pred = self._noise_uncond(z_t, t_idx, uncond)

            elif mode == "cfg":
                nu, nc = self._noise_cfg(z_t, t_idx, cond, uncond)
                noise_pred = nu + self.cfg_scale * (nc - nu)

            elif mode == "cg":
                noise_pred = self._noise_uncond(z_t, t_idx, uncond)
                grad = self._classifier_grad(z_t, t_idx, raw_video_feat)
                noise_pred = noise_pred - self.cg_scale * sigma_t * grad

            elif mode == "double":
                nu, nc = self._noise_cfg(z_t, t_idx, cond, uncond)
                cfg_noise  = nu + self.cfg_scale * (nc - nu)
                grad = self._classifier_grad(z_t, t_idx, raw_video_feat)
                noise_pred = cfg_noise - self.cg_scale * sigma_t * grad

            elif mode in ("cosine", "gram", "signed_gram"):
                nu, nc = self._noise_cfg(z_t, t_idx, cond, uncond)
                noise_pred = nu + self.cfg_scale * (nc - nu)

            elif mode == "double_gram":
                nu, nc = self._noise_cfg(z_t, t_idx, cond, uncond)
                cfg_noise  = nu + self.cfg_scale * (nc - nu)
                grad = self._classifier_grad(z_t, t_idx, raw_video_feat)
                noise_pred = cfg_noise - self.cg_scale * sigma_t * grad

            # ── Step 2: DDIM update ───────────────────────────────────────────
            z_t = self._ddim_step(z_t, noise_pred, t_idx, eta=eta)

            # ── Step 3: CAVP latent correction ───────────────────────────────
            if mode in _NEEDS_CAVP and t_idx >= warmup_idx:
                eta_t = self._eta_at(t_idx)

                # Pass noise_pred + alpha_bar for x̂₀ decoding (DPS-x0 style)
                z_t = cavp_guide.guidance_step(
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
