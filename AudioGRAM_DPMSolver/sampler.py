"""
AudioGRAM_DPMSolver — DPM-Solver-2 (25 steps) + CAVP GRAM guidance.

Why this folder exists
----------------------
AudioGRAM/ uses DDIM at 50 steps.  Diff-Foley's original run_gen.py uses
DPM-Solver at 25 steps.  Our DDIM reimplementation of 'double' mode
underperforms Diff-Foley's original because the solver is different —
not because our guidance is wrong.

This folder closes that gap: it uses DPM-Solver-2 (same as Diff-Foley's
original inference) and injects CAVP guidance by modifying the model_fn.

How guidance is injected
------------------------
DPM-Solver wraps the UNet in a model_fn: x_t, t → noise_pred.
We add a CAVP gradient term to noise_pred at each call:

    noise_corrected = noise_base − η_t · (σ_t / α_t) · ∇_{x_t} L_cavp

This is the "noise-space guidance" approach, identical to how Diff-Foley's
trained Alignment Classifier is injected in model_wrapper_with_classifier.

Key formula:
    x̂₀ = (x_t − σ_t · ε̂.detach()) / α_t          [DPS-x0 clean estimate]
    grad = ∂L/∂x_t  (via autograd, ε̂ stop-gradient)
    ε_guided = ε̂ − η_t · (σ_t / α_t) · grad        [noise-space correction]

The factor (σ_t / α_t) converts the x_t-space gradient to noise space:
    ∂ε/∂x_t = 1/σ_t  (from x_t = α_t·x₀ + σ_t·ε)
    Δε = Δx_t · (∂ε/∂x_t) = (−η · grad) · (1/σ_t)
    But we want Δx_t = -η·grad, and Δε = -Δx_t/σ_t = η·grad/σ_t
    Actually: to push x_t toward lower loss, Δx_t = -η·grad,
    which in noise space becomes: Δε = -Δx_t / σ_t = η·grad/σ_t
    But the conventional guidance sign (as in classifier guidance) is:
    ε_guided = ε̂ - s · σ_t · ∇_{x_t} log p(y|x_t)
             = ε̂ + s · σ_t · ∇_{x_t} L   [since log p ~ -L]
    ... which is the same formula with s = η/σ_t² ... let's be concrete:

    In AudioGRAM (DDIM version):
        z_t ← z_t − η · ∇_{z_t} L

    In DPM-Solver (noise version), the equivalent noise correction is:
        ε̂_guided = ε̂ + (η / σ_t) · ∇_{x_t} L_on_x0_hat
        where ∇_{x_t} L = (1/α_t) · ∇_{x̂₀} L

    So: ε̂_guided = ε̂ + (η / (σ_t · α_t)) · ∇_{x̂₀} L

Modes
-----
  off          Unconditional
  cfg          CFG only (DPM-Solver, 25 steps) — matches run_gen.py quality
  double       CFG + trained classifier (DPM-Solver) — identical to run_gen.py
  cosine       CFG + frozen CAVP cosine guidance [our method]
  signed_gram  CFG + frozen CAVP signed-GRAM guidance [our method]
"""

from __future__ import annotations

import sys
import os
from typing import Optional

import torch
import torch.nn.functional as F

# DPM-Solver imports from Diff-Foley
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "Diff-Foley"))
for _p in [_REPO, os.path.join(_REPO, "inference"), os.path.dirname(_HERE)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from diff_foley.models.diffusion.dpm_solver.dpm_solver import (
    NoiseScheduleVP,
    model_wrapper,
    model_wrapper_with_classifier,
    DPM_Solver,
)
from AudioGRAM.gram_guidance import (
    _cosine_loss,
    _gram_loss,
    _signed_gram_loss,
    _CAVPBackend,
)

VALID_MODES = ("off", "cfg", "double", "cosine", "signed_gram")
_NEEDS_CLASSIFIER = {"double"}
_NEEDS_CAVP       = {"cosine", "signed_gram"}
_MODE_TO_OBJECTIVE = {"cosine": "cosine", "signed_gram": "signed_gram"}

LATENT_C, LATENT_H, LATENT_W = 4, 16, 64


class DPMSolverGuidanceSampler:
    """
    DPM-Solver-2 (25 steps) sampler with optional CAVP GRAM guidance.

    Parameters
    ----------
    ldm          : Diff-Foley LatentDiffusion  (frozen)
    classifier   : Alignment classifier  (frozen; None if not needed)
    device       : torch.device
    cavp_model   : CAVP_Inference  (None if only running off/cfg/double)
    dpm_steps    : DPM-Solver NFE (default 25, matching run_gen.py)
    cfg_scale    : CFG guidance scale (Diff-Foley default 4.5)
    cg_scale     : Classifier guidance scale (Diff-Foley default 50.0)
    gram_eta     : CAVP guidance step size η
    gram_warmup  : fraction of total steps before CAVP guidance activates
    gram_lam     : λ weight in signed_gram
    gram_grad_clip: max gradient norm
    """

    def __init__(
        self,
        ldm,
        classifier,
        device: torch.device,
        cavp_model=None,
        dpm_steps: int = 25,
        cfg_scale: float = 4.5,
        cg_scale: float = 50.0,
        gram_eta: float = 0.1,
        gram_warmup: float = 0.3,
        gram_lam: float = 1.0,
        gram_grad_clip: float = 1.0,
    ):
        self.ldm            = ldm
        self.classifier     = classifier
        self.cavp_model     = cavp_model
        self.device         = device
        self.dpm_steps      = dpm_steps
        self.cfg_scale      = cfg_scale
        self.cg_scale       = cg_scale
        self.gram_eta       = gram_eta
        self.gram_warmup    = gram_warmup
        self.gram_lam       = gram_lam
        self.gram_grad_clip = gram_grad_clip

    # ── Model-fn builders ─────────────────────────────────────────────────────

    def _make_ns(self) -> NoiseScheduleVP:
        return NoiseScheduleVP(
            "discrete",
            alphas_cumprod=self.ldm.alphas_cumprod.cpu().float(),
        )

    def _off_model_fn(self, uncond, ns):
        # guidance_type="uncond" calls model(x, t) — no condition argument.
        # We bake `uncond` into the closure so apply_model still gets its 3rd arg.
        ldm = self.ldm
        u   = uncond
        return model_wrapper(
            lambda x, t: ldm.apply_model(x, t, u),
            ns,
            model_type="noise",
            guidance_type="uncond",
        )

    def _cfg_model_fn(self, cond, uncond, ns):
        return model_wrapper(
            lambda x, t, c: self.ldm.apply_model(x, t, c),
            ns,
            model_type="noise",
            guidance_type="classifier-free",
            condition=cond,
            unconditional_condition=uncond,
            guidance_scale=self.cfg_scale,
        )

    def _double_model_fn(self, cond, uncond, raw_video_feat, ns):
        return model_wrapper_with_classifier(
            lambda x, t, c: self.ldm.apply_model(x, t, c),
            ns,
            model_type="noise",
            guidance_type="double-guide",
            condition=cond,
            origin_cond=raw_video_feat,
            unconditional_condition=uncond,
            guidance_scale=self.cfg_scale,
            classifier=self.classifier,
            classifier_guide_scale=self.cg_scale,
        )

    def _cavp_guided_model_fn(
        self,
        cond, uncond, ns,
        ev: torch.Tensor,
        objective: str,
        warmup_steps: int,
    ):
        """
        CFG model_fn wrapped with CAVP gradient correction.

        The step counter increments each time the model_fn is called.
        For DPM-Solver-2 multistep, each "denoising step" calls the model_fn once.
        """
        ldm   = self.ldm
        eta   = self.gram_eta
        lam   = self.gram_lam
        clip  = self.gram_grad_clip
        total = self.dpm_steps

        # Pre-build CFG base
        base_fn = model_wrapper(
            lambda x, t, c: ldm.apply_model(x, t, c),
            ns,
            model_type="noise",
            guidance_type="classifier-free",
            condition=cond,
            unconditional_condition=uncond,
            guidance_scale=self.cfg_scale,
        )

        # Precompute normalised video embedding
        ev_n = F.normalize(ev.to(self.device).view(1, -1), dim=-1)  # (1, 512)

        # CAVP audio embedding backend
        av_backend = _CAVPBackend(self.cavp_model, ev, self.device)

        step_counter = [0]   # mutable closure counter

        def guided_fn(x_t, t_continuous):
            # ── 1. Base CFG noise prediction ──────────────────────────────────
            with torch.no_grad():
                noise_base = base_fn(x_t, t_continuous)

            step_idx = step_counter[0]
            step_counter[0] += 1

            # Skip correction during warmup
            if step_idx < warmup_steps:
                return noise_base

            # ── 2. Get α_t and σ_t from NoiseScheduleVP ──────────────────────
            if t_continuous.dim() == 0:
                t_s = t_continuous.unsqueeze(0)
            else:
                t_s = t_continuous[:1]

            log_alpha = ns.marginal_log_mean_coeff(t_s)   # log(sqrt(alpha_bar))
            alpha_t   = torch.exp(log_alpha)               # sqrt(alpha_bar)
            sigma_t   = ns.marginal_std(t_s)               # sqrt(1 - alpha_bar)

            # ── 3. Adaptive η (linearly decay) ────────────────────────────────
            frac    = step_idx / max(total - 1, 1)
            eta_t   = eta * (1.0 - frac)

            # ── 4. Compute DPS-x0 gradient ────────────────────────────────────
            x_t_g = x_t.detach().requires_grad_(True)

            with torch.enable_grad():
                x0_hat = (x_t_g - sigma_t.view(1, 1, 1, 1) * noise_base.detach()) \
                         / alpha_t.view(1, 1, 1, 1)

                mel = ldm.first_stage_model.decode(x0_hat)[:, 0, :, :]
                ea  = av_backend.embed_audio(mel)
                ea_n = F.normalize(ea, dim=-1)
                ev_b = F.normalize(ev_n.expand(ea.shape[0], -1), dim=-1)

                if objective == "cosine":
                    loss = _cosine_loss(ev_b, ea_n)
                else:
                    loss = _signed_gram_loss(ev_b, ea_n, lam=lam)

            grad = torch.autograd.grad(loss, x_t_g)[0].detach()

            # Clip gradient
            gn = grad.norm()
            if clip > 0 and gn > clip:
                grad = grad * (clip / gn)

            # ── 5. Convert x_t-space gradient to noise space ──────────────────
            # Δx_t = -eta_t · grad  →  Δε = +eta_t · grad / σ_t
            # (see module docstring for derivation)
            a = alpha_t.view(1, 1, 1, 1)
            s = sigma_t.view(1, 1, 1, 1)
            noise_correction = (eta_t / (s * a).clamp(min=1e-6)) * grad
            return noise_base + noise_correction

        return guided_fn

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
    ) -> torch.Tensor:
        """
        Run DPM-Solver-2 denoising under the specified guidance mode.

        Parameters
        ----------
        mode           : one of VALID_MODES
        cond           : (B, T, 768)  from ldm.get_learned_conditioning()
        uncond         : (B, T, 768)  zeros
        raw_video_feat : (B, T, 512)  raw CAVP features → classifier (double only)
        latent_shape   : (B, 4, 16, 64)
        ev             : (512,) clip-level CAVP video embedding (cosine/signed_gram only)
        seed           : RNG seed
        """
        assert mode in VALID_MODES, f"Unknown mode {mode!r}. Valid: {VALID_MODES}"
        if mode in _NEEDS_CLASSIFIER:
            assert self.classifier is not None, \
                f"mode={mode!r} requires classifier= in DPMSolverGuidanceSampler."
        if mode in _NEEDS_CAVP:
            assert self.cavp_model is not None, \
                f"mode={mode!r} requires cavp_model= in DPMSolverGuidanceSampler."
            assert ev is not None, \
                f"mode={mode!r} requires ev= passed to sample()."

        if seed is not None:
            torch.manual_seed(seed)

        ns = self._make_ns()
        warmup_steps = int(self.dpm_steps * self.gram_warmup)

        # ── Build model_fn for this mode ──────────────────────────────────────
        if mode == "off":
            model_fn = self._off_model_fn(uncond, ns)
        elif mode == "cfg":
            model_fn = self._cfg_model_fn(cond, uncond, ns)
        elif mode == "double":
            model_fn = self._double_model_fn(cond, uncond, raw_video_feat, ns)
        else:   # cosine / signed_gram
            model_fn = self._cavp_guided_model_fn(
                cond, uncond, ns,
                ev=ev,
                objective=_MODE_TO_OBJECTIVE[mode],
                warmup_steps=warmup_steps,
            )

        # ── Run DPM-Solver-2 (25 steps, multistep, matches run_gen.py) ───────
        x = torch.randn(latent_shape, device=self.device)
        dpm_solver = DPM_Solver(model_fn, ns, predict_x0=True, thresholding=False)

        # torch.no_grad() is on the outer sample() — but guidance modes need
        # enable_grad inside the model_fn.  We disable no_grad here to allow that.
        with torch.enable_grad():
            x = dpm_solver.sample(
                x,
                steps=self.dpm_steps,
                skip_type="time_uniform",
                method="multistep",
                order=2,
                lower_order_final=True,
            )

        return x.detach()
