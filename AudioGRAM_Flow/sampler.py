"""
AudioGRAM_Flow – Guided Euler ODE sampler wrapping MMAudio's flow-matching.

Modes
-----
off          : pure MMAudio CFG (no GRAM guidance)
cfg          : same as off (CFG is always on, this label clarifies it)
cosine       : CAVP cosine guidance injected into velocity at every step
gram         : Gramian volume guidance
signed_gram  : Gramian + cosine anti-degeneracy term  ← recommended

The guidance correction is added to the ODE velocity at each Euler step:
    v_guided = v_cfg(x_t, t)  +  correction(x_t, t, ev, mode)
"""

from __future__ import annotations
import logging
from typing import Optional

import torch
from tqdm import tqdm

from .gram_guidance import FlowGRAMGuidance

log = logging.getLogger(__name__)

_GUIDED_MODES = {"cosine", "gram", "signed_gram"}


class FlowGuidedSampler:
    """
    Wraps MMAudio's net + FlowMatching with optional GRAM guidance.
    """

    def __init__(self,
                 net,                         # MMAudio transformer network
                 feature_utils,               # FeaturesUtils (vae + encoders)
                 gram_guidance: Optional[FlowGRAMGuidance],
                 device: torch.device,
                 num_steps: int     = 25,
                 cfg_strength: float = 4.5,
                 gram_eta: float    = 0.05,
                 gram_warmup: int   = 5,       # skip guidance in first N steps
                 adaptive_eta: bool = True):
        self.net           = net
        self.feature_utils = feature_utils
        self.gram_guidance = gram_guidance
        self.device        = device
        self.num_steps     = num_steps
        self.cfg_strength  = cfg_strength
        self.gram_eta      = gram_eta
        self.gram_warmup   = gram_warmup
        self.adaptive_eta  = adaptive_eta

    def _eta_schedule(self, step_idx: int) -> float:
        """Linearly decay eta from gram_eta → 0 over the guidance steps."""
        if not self.adaptive_eta:
            return self.gram_eta
        effective_steps = max(self.num_steps - self.gram_warmup, 1)
        progress = max(step_idx - self.gram_warmup, 0) / effective_steps
        return self.gram_eta * (1.0 - progress)

    @torch.no_grad()
    def sample(self,
               x0: torch.Tensor,
               preprocessed_conditions,
               empty_conditions,
               ev: Optional[torch.Tensor],
               mode: str = "off") -> torch.Tensor:
        """
        Run the guided Euler ODE from t=0 (noise) to t=1 (audio).

        x0              : (B, latent_seq_len, latent_dim)  — initial noise
        preprocessed_conditions: from net.preprocess_conditions()
        empty_conditions: from net.get_empty_conditions()
        ev              : (512,) CAVP video embedding  (or None for off/cfg)
        mode            : guidance mode string
        """
        use_guidance = (mode in _GUIDED_MODES) and (self.gram_guidance is not None) and (ev is not None)

        steps = torch.linspace(0.0, 1.0, self.num_steps + 1, device=self.device)
        x = x0.clone()

        for ti in tqdm(range(self.num_steps), desc=f"[{mode}]", leave=False):
            t      = steps[ti].item()
            next_t = steps[ti + 1].item()
            dt     = next_t - t
            t_ten  = torch.tensor(t, device=self.device)

            # Always compute v_cfg in the model's native dtype (bfloat16)
            v_cfg = self.net.ode_wrapper(
                t_ten, x, preprocessed_conditions, empty_conditions, self.cfg_strength,
            )

            if use_guidance and ti >= self.gram_warmup:
                # Guidance correction: entirely in float32 for numerical stability.
                # x1_hat = x_t + (1-t)*v_cfg  (both converted to float)
                # Gradient flows through the decode + CAVP path only, not through net.
                with torch.enable_grad():
                    eta = self._eta_schedule(ti)
                    correction = self.gram_guidance.guidance_step(
                        x.float(), t, v_cfg.float(), ev, mode, eta
                    )
                v_guided = v_cfg + correction.to(x.dtype)
            else:
                v_guided = v_cfg

            x = x + dt * v_guided.detach()

        return x   # (B, latent_seq_len, latent_dim) — clean audio latent
