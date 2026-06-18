"""
AudioGRAM — guidance objectives and latent correction step.

Three guidance objectives, all in differentiable embedding spaces:

  "cosine"      L = 1 − (ev · ea)
  "gram"        L = √(1 − (ev·ea)²)          [sign-ambiguous — comparison only]
  "signed_gram" L = √(1 − (ev·ea)²) + λ·(1−ev·ea)   [recommended]

These are applied in two optional CAVP embedding backends:

  _CAVPBackend   — Diff-Foley's existing CAVP encoder (default, no download)
  _CAVMAEBackend — CAV-MAE (contrastive + masked AE; better AV alignment)
                   Checkpoint: see CAVMAE_CHECKPOINT below

And one CLAP text backend for auxiliary text-audio guidance:
  _CLAPTextBackend — LAION CLAP; text embedding is frozen at startup
                     HF model: "laion/larger_clap_general"

─────────────────────────────────────────────────────────
Improvement 1: x̂₀ guidance  (DPS-x0 / FreeDoM style)
─────────────────────────────────────────────────────────
By default (use_x0=True) the guidance step decodes the DDIM clean estimate
x̂₀ instead of the noisy z_t:

    x̂₀ = (z_t − √(1−ᾱ_t) · ε̂_stopped) / √ᾱ_t

ε̂ is stop-gradient so the only path from L back to z_t goes through x̂₀:
    ∂L/∂z_t = (∂L/∂x̂₀) · (1/√ᾱ_t)

Benefits over decoding noisy z_t:
  • x̂₀ is coherent from the very first step — the warmup skip becomes optional
  • Gradient magnitude is stable (amplified by 1/√ᾱ_t which shrinks as t→0)
  • Matches what FreeDoM (2023) and DPS-x0 (Chung et al., 2023) do

─────────────────────────────────────────────────────────
Improvement 2: Adaptive η schedule
─────────────────────────────────────────────────────────
Instead of constant step size, linearly decay η with sampling progress:

    η_t = η_base · (1 − t_idx / T)

Stronger correction early (when the latent is still far from the manifold)
and lighter near the end (when the structure is mostly formed).

─────────────────────────────────────────────────────────
Checkpoint downloads
─────────────────────────────────────────────────────────
CAV-MAE-Scale+  (VGGSound-fine-tuned, best for our domain):
  wget -O diff_foley_ckpt/cavmae_vgg.pth \\
    "https://www.dropbox.com/s/q66s3mu526mj2x6/vgg_66.0.pth?dl=1"
  GitHub: https://github.com/YuanGongND/cav-mae

LAION CLAP (larger_clap_general):
  pip install transformers
  # Downloaded automatically by from_pretrained("laion/larger_clap_general")

References
----------
  DPS-x0:   Chung et al., arXiv:2209.14687
  FreeDoM:  Yu et al., arXiv:2303.09833
  CAV-MAE:  Gong et al., ICLR 2023, arXiv:2210.07839
  CLAP:     Wu et al., arXiv:2211.06687, HF laion/larger_clap_general
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import Optional, Literal

ObjectiveType = Literal["cosine", "gram", "signed_gram"]
VALID_OBJECTIVES: tuple[str, ...] = ("cosine", "gram", "signed_gram")

# ── Checkpoint paths (edit to match your layout) ─────────────────────────────
CAVMAE_CHECKPOINT  = "./diff_foley_ckpt/cavmae_vgg.pth"
CLAP_HF_MODEL      = "laion/larger_clap_general"


# ── Loss functions ────────────────────────────────────────────────────────────

def _cosine_loss(ev: torch.Tensor, ea: torch.Tensor) -> torch.Tensor:
    """L = 1 − mean(ev · ea).  Unique minimum at ev·ea → +1.  No sign ambiguity."""
    return (1.0 - (ev * ea).sum(dim=-1)).mean()


def _gram_loss(ev: torch.Tensor, ea: torch.Tensor) -> torch.Tensor:
    """
    Bi-modal Gramian volume  L = mean √(1 − (ev·ea)²).
    WARNING: minimises |cos| → 1; can converge to anti-parallel.  Kept for comparison.
    """
    vv = (ev * ev).sum(dim=-1)
    aa = (ea * ea).sum(dim=-1)
    va = (ev * ea).sum(dim=-1)
    return torch.sqrt((vv * aa - va ** 2).abs().clamp(min=1e-8)).mean()


def _signed_gram_loss(ev: torch.Tensor, ea: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
    """
    L = gram_volume + λ·cosine_loss.
    Breaks the ±1 degeneracy: unique minimum at ev·ea → +1.  Default λ=1.0.
    """
    return _gram_loss(ev, ea) + lam * _cosine_loss(ev, ea)


def volume_computation2(video: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
    """Batched pairwise bi-modal Gram volume matrix (B1, B2).  Kept for eval."""
    B1, B2 = video.shape[0], audio.shape[0]
    vv = (video * video).sum(-1).unsqueeze(1).expand(-1, B2)
    aa = (audio * audio).sum(-1).unsqueeze(0).expand(B1, -1)
    va = video @ audio.T
    return torch.sqrt((vv * aa - va ** 2).abs().clamp(min=1e-8))


# ── Embedding backends ────────────────────────────────────────────────────────

class _CAVPBackend:
    """
    Diff-Foley CAVP encoder (default — no extra download needed).
    Audio encoder: cavp.encode_spec(mel, normalize=True) → (B, 512).
    Already in the same latent space as the LDM conditioning.
    """

    def __init__(self, cavp_model, ev_raw: torch.Tensor, device: torch.device):
        self.cavp   = cavp_model
        self.device = device
        self.ev = F.normalize(ev_raw.to(device).view(1, -1), dim=-1)   # (1, 512)

    def embed_audio(self, mel: torch.Tensor) -> torch.Tensor:
        """mel: (B, mel_bins, T) → (B, 512) normalised, differentiable w.r.t. mel.

        CAVP's encode_spec returns (B, 512, T') where T' is the CNN temporal
        output (typically 2 for an 8.2-second window). We mean-pool over the
        last dim to get a single (B, 512) clip-level embedding.
        """
        ea = self.cavp.encode_spec(mel, normalize=True)  # (B, 512) or (B, 512, T')
        if ea.dim() == 3:
            ea = ea.mean(dim=-1)   # (B, 512)
        return ea

    @property
    def ev_batch(self) -> torch.Tensor:
        return self.ev


class _CAVMAEBackend:
    """
    CAV-MAE-Scale+ encoder (Gong et al., ICLR 2023).

    Better audio-visual alignment than CAVP (65.9% vs ~60% on VGGSound).
    Uses masked-autoencoder pretraining + contrastive alignment.

    Requires:
      1. Clone:  git clone https://github.com/YuanGongND/cav-mae  Diff-Foley/cav-mae
      2. Download: wget -O diff_foley_ckpt/cavmae_vgg.pth \\
                   "https://www.dropbox.com/s/q66s3mu526mj2x6/vgg_66.0.pth?dl=1"

    Note: CAV-MAE's audio encoder expects mel spectrograms of shape (B, 1, 128, 1024).
    Diff-Foley's VAE decoder produces (B, 1, 128, 512); we pad time to 1024 here.
    """

    def __init__(self, ckpt_path: str, ev_raw: torch.Tensor, device: torch.device):
        import sys, os
        # CAV-MAE source must be on sys.path
        cavmae_src = os.path.join(os.path.dirname(ckpt_path), "..", "cav-mae", "src")
        if cavmae_src not in sys.path:
            sys.path.insert(0, os.path.abspath(cavmae_src))

        from models import CAVMAE  # from YuanGongND/cav-mae/src/models/
        model = CAVMAE()
        sd = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(sd, strict=False)
        self.model  = model.to(device).eval()
        self.device = device
        self.ev = F.normalize(ev_raw.to(device).view(1, -1), dim=-1)

    def embed_audio(self, mel: torch.Tensor) -> torch.Tensor:
        """
        mel : (B, mel_bins, T) from VAE decoder  →  (B, 512) normalised
        CAV-MAE expects (B, 1, 128, 1024); we pad along time axis.
        """
        B, H, W = mel.shape
        x = mel.unsqueeze(1)                          # (B, 1, H, W)
        if W < 1024:
            x = F.pad(x, (0, 1024 - W))              # pad time to 1024
        elif W > 1024:
            x = x[:, :, :, :1024]
        ea = self.model.forward_audio_encoder(x)      # uses CAVMAE audio branch
        return F.normalize(ea, dim=-1)

    @property
    def ev_batch(self) -> torch.Tensor:
        return self.ev


class _CLAPTextBackend:
    """
    LAION CLAP text-and-audio encoder for auxiliary text–audio guidance.

    HF model: "laion/larger_clap_general"
    Install:   pip install transformers

    The text embedding (et) is precomputed once from the text prompt and
    frozen throughout sampling.  Audio embedding (ea) is computed from the
    waveform reconstructed by Griffin-Lim from the decoded mel.

    This backend operates in CLAP's own 512-d space, separate from CAVP.
    Combine with the CAVP backend for full tri-modal guidance:
        L = L_cavp(ev, ea_cavp) + β · L_clap(et, ea_clap)
    """

    def __init__(self, text_prompt: str, device: torch.device, hf_model: str = CLAP_HF_MODEL):
        from transformers import ClapModel, ClapProcessor
        import librosa

        self.device    = device
        self._librosa  = librosa
        self.processor = ClapProcessor.from_pretrained(hf_model)
        self.model     = ClapModel.from_pretrained(hf_model).to(device).eval()

        # Precompute text embedding once — frozen during sampling
        with torch.no_grad():
            txt_in = self.processor(text=[text_prompt], return_tensors="pt",
                                    padding=True).to(device)
            self.et = F.normalize(self.model.get_text_features(**txt_in), dim=-1)  # (1, 512)

    def embed_audio(self, mel: torch.Tensor) -> torch.Tensor:
        """
        mel : (B, mel_bins, T) — we reconstruct a waveform via Griffin-Lim then
        pass it through CLAP's audio encoder.
        Returns (B, 512) normalised, differentiable w.r.t. mel.

        Griffin-Lim is non-differentiable, so gradients stop at this boundary —
        CLAP guidance is applied as a separate loss term added to the CAVP loss.
        The gradient w.r.t. z_t still flows through the CAVP path.
        """
        wavs = []
        mel_np = mel.detach().cpu().float().numpy()
        for i in range(mel_np.shape[0]):
            wav = self._librosa.feature.inverse.mel_to_audio(
                mel_np[i], sr=16000, n_iter=32
            )
            wavs.append(wav)

        inputs = self.processor(
            audios=wavs, return_tensors="pt", sampling_rate=16000, padding=True
        ).to(self.device)
        with torch.enable_grad():
            ea = self.model.get_audio_features(**inputs)
        return F.normalize(ea, dim=-1)

    @property
    def ev_batch(self) -> torch.Tensor:
        """Return text embedding in the role of 'target embedding'."""
        return self.et


# ── Main guidance class ───────────────────────────────────────────────────────

class GRAMGuidance:
    """
    Latent correction using a differentiable audio-visual alignment objective.

    Parameters
    ----------
    ldm        : Diff-Foley LatentDiffusion
    device     : torch.device
    cavp_model : CAVP_Inference (default backend; always required)
    ev         : (512,) pre-computed CAVP clip-level video embedding
    use_cavmae : bool — if True, swap in CAVMAEBackend for the CAVP backend
    cavmae_ckpt: path to cavmae_vgg.pth
    clap_prompt: str — if set, add CLAP text-audio loss with this prompt
    clap_beta  : weight on the CLAP loss term (default 0.5)
    """

    def __init__(
        self,
        ldm,
        device: torch.device,
        cavp_model,
        ev: torch.Tensor,
        use_cavmae: bool = False,
        cavmae_ckpt: str = CAVMAE_CHECKPOINT,
        clap_prompt: Optional[str] = None,
        clap_beta: float = 0.5,
    ):
        self.ldm        = ldm
        self.device     = device
        self.clap_beta  = clap_beta

        # Primary AV backend (CAVP or CAV-MAE)
        if use_cavmae:
            self._av = _CAVMAEBackend(cavmae_ckpt, ev, device)
        else:
            self._av = _CAVPBackend(cavp_model, ev, device)

        # Optional CLAP text backend
        self._clap: Optional[_CLAPTextBackend] = None
        if clap_prompt:
            print(f"[GRAMGuidance] Loading CLAP  model={CLAP_HF_MODEL!r}  prompt={clap_prompt!r}")
            self._clap = _CLAPTextBackend(clap_prompt, device)

    def guidance_step(
        self,
        z_t: torch.Tensor,
        noise_pred: Optional[torch.Tensor] = None,
        alpha_bar: Optional[float] = None,
        objective: ObjectiveType = "signed_gram",
        eta: float = 0.1,
        lam: float = 1.0,
        n_steps: int = 1,
        grad_clip: float = 1.0,
    ) -> torch.Tensor:
        """
        Apply one latent correction step.

        Parameters
        ----------
        z_t        : (B, C, H, W) current latent
        noise_pred : noise estimate ε̂ from the UNet at this step.
                     When provided (together with alpha_bar), the DDIM
                     clean estimate x̂₀ = (z_t − √(1−ᾱ)·ε̂_stopped) / √ᾱ
                     is decoded instead of the noisy z_t.  Strongly recommended.
        alpha_bar  : scalar ᾱ_t for the current timestep.
        objective  : "cosine" | "gram" | "signed_gram"
        eta        : guidance step size (use adaptive schedule via sampler)
        lam        : cosine weight in signed_gram
        n_steps    : inner gradient iterations (1 in MDG)
        grad_clip  : max grad norm before clipping

        Returns
        -------
        updated z_t, same shape, detached
        """
        assert objective in VALID_OBJECTIVES, \
            f"Unknown objective {objective!r}. Choose from {VALID_OBJECTIVES}"

        ev  = self._av.ev_batch   # (1, D)
        z_u = z_t.clone()

        for _ in range(n_steps):
            z_u = z_u.detach().requires_grad_(True)

            with torch.enable_grad():
                # ── Decode: use x̂₀ (DPS-x0) if noise_pred available, else z_t ──
                if noise_pred is not None and alpha_bar is not None:
                    ab = torch.tensor(alpha_bar, device=self.device)
                    # stop-grad on ε̂: gradient flows only via x̂₀ = f(z_t)
                    x0_hat = (z_u - (1.0 - ab).sqrt() * noise_pred.detach()) / ab.sqrt()
                    decode_input = x0_hat
                else:
                    decode_input = z_u

                # Use the VAE decoder directly to preserve the autograd graph.
                # ldm.decode_first_stage is @no_grad; differentiable_decode_first_stage
                # has a NameError for VQModelInterface in this codebase.
                # The decode path in both methods is just first_stage_model.decode(z).
                mel = self.ldm.first_stage_model.decode(decode_input)[:, 0, :, :]

                # ── Primary AV loss (CAVP or CAV-MAE space) ──────────────────
                ea   = self._av.embed_audio(mel)
                ev_n = F.normalize(ev.expand(ea.shape[0], -1), dim=-1)
                ea_n = F.normalize(ea, dim=-1)

                if objective == "cosine":
                    loss = _cosine_loss(ev_n, ea_n)
                elif objective == "gram":
                    loss = _gram_loss(ev_n, ea_n)
                else:
                    loss = _signed_gram_loss(ev_n, ea_n, lam=lam)

                # ── Optional CLAP text–audio auxiliary loss ───────────────────
                if self._clap is not None:
                    ea_clap = self._clap.embed_audio(mel)
                    et_clap = F.normalize(
                        self._clap.et.expand(ea_clap.shape[0], -1), dim=-1
                    )
                    loss = loss + self.clap_beta * _cosine_loss(et_clap, ea_clap)

            grad = torch.autograd.grad(loss, z_u)[0]

            if grad_clip > 0:
                gn = grad.norm()
                if gn > grad_clip:
                    grad = grad * (grad_clip / gn)

            with torch.no_grad():
                z_u = z_u - eta * grad

        return z_u.detach()
