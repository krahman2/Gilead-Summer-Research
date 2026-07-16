"""
AudioGRAM_Flow_CAVMAE_Contrastive - Guided Euler sampler.
Uses CAV-MAE contrastive GRAM guidance on MMAudio's Euler ODE.
"""

from __future__ import annotations
import logging
from typing import Optional

import torch
from tqdm import tqdm

from .gram_guidance import ContrastiveFlowGRAMCAVMAE

log = logging.getLogger(__name__)

_GUIDED_MODES = {"off", "contrastive"}   # off = no guidance; contrastive = full


class ContrastiveFlowSamplerCAVMAE:

    def __init__(self,
                 net,
                 feature_utils,
                 gram_guidance: Optional[ContrastiveFlowGRAMCAVMAE],
                 device: torch.device,
                 num_steps: int      = 25,
                 cfg_strength: float = 4.5,
                 gram_eta: float     = 0.05,
                 gram_warmup: int    = 5,
                 adaptive_eta: bool  = True):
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
        if not self.adaptive_eta:
            return self.gram_eta
        eff      = max(self.num_steps - self.gram_warmup, 1)
        progress = max(step_idx - self.gram_warmup, 0) / eff
        return self.gram_eta * (1.0 - progress)

    @torch.no_grad()
    def sample(self,
               x0: torch.Tensor,
               preprocessed_conditions,
               empty_conditions,
               ev_pos: Optional[torch.Tensor],
               ev_neg: Optional[torch.Tensor],
               mode: str = "off") -> torch.Tensor:

        use_guidance = (
            mode == "contrastive"
            and self.gram_guidance is not None
            and ev_pos is not None
            and ev_neg is not None
        )
        steps = torch.linspace(0.0, 1.0, self.num_steps + 1, device=self.device)
        x = x0.clone()

        for ti in tqdm(range(self.num_steps), desc=f"[{mode}]", leave=False):
            t      = steps[ti].item()
            next_t = steps[ti + 1].item()
            dt     = next_t - t
            t_ten  = torch.tensor(t, device=self.device)

            v_cfg = self.net.ode_wrapper(
                t_ten, x, preprocessed_conditions, empty_conditions, self.cfg_strength,
            )

            if use_guidance and ti >= self.gram_warmup:
                with torch.enable_grad():
                    eta        = self._eta_schedule(ti)
                    correction = self.gram_guidance.guidance_step(
                        x.float(), t, v_cfg.float(), ev_pos, ev_neg, eta
                    )
                v_guided = v_cfg + correction.to(x.dtype)
            else:
                v_guided = v_cfg

            x = x + dt * v_guided.detach()

        return x
