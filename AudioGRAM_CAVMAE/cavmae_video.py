"""
AudioGRAM_CAVMAE — CAV-MAE video feature extraction.

This module extracts clip-level video embeddings using CAV-MAE's vision encoder.
These embeddings live in CAV-MAE's shared AV space (512-d), which is DIFFERENT
from CAVP's 512-d space.  Do not mix the two.

How it differs from CAVP video extraction
------------------------------------------
- CAVP (Diff-Foley's default): ResNet + Transformer trained with contrastive AV loss.
  Used for LDM conditioning (get_learned_conditioning → 768-d) and for double-guidance.
- CAV-MAE: ViT-B/16 with masked autoencoder + contrastive pretraining. Achieves
  higher AV alignment (65.9% vs ~60% on VGGSound zero-shot).

In AudioGRAM_CAVMAE we use:
  - CAVP for LDM conditioning (cond, raw_video_feat) — UNCHANGED from Diff-Foley
  - CAV-MAE for the guidance target embedding ev                  — NEW
  - CAV-MAE for the guidance audio embedding ea inside the loop   — NEW

Setup (run once):
    python AudioGRAM_CAVMAE/setup_cavmae.py

This clones YuanGongND/cav-mae into Diff-Foley/cav-mae/ and downloads the
VGGSound-fine-tuned checkpoint.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms


# ── Expected layout after setup_cavmae.py ────────────────────────────────────
_DEFAULT_CAVMAE_SRC  = os.path.join(
    os.path.dirname(__file__), "..", "Diff-Foley", "cav-mae", "src"
)
_DEFAULT_CAVMAE_CKPT = os.path.join(
    os.path.dirname(__file__), "..", "Diff-Foley", "inference",
    "diff_foley_ckpt", "cavmae_vgg.pth"
)


# ── Frame preprocessing ───────────────────────────────────────────────────────

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD  = (0.229, 0.224, 0.225)

_frame_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
])


def extract_video_frames(
    video_path: str,
    fps: int = 4,
    max_frames: int = 512,
) -> torch.Tensor:
    """
    Read a video file and return a (T, C, H, W) float32 tensor of frames,
    sampled at `fps` frames per second, capped at `max_frames`.

    Args:
        video_path: Path to the .mp4 file.
        fps:        Target sampling rate (Diff-Foley uses 4).
        max_frames: Safety cap.

    Returns:
        Tensor of shape (T, 3, 224, 224), values normalised to ImageNet stats.
    """
    cap = cv2.VideoCapture(video_path)
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    stride = max(1, int(round(native_fps / fps)))

    frames = []
    idx = 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(_frame_transform(frame_rgb))
        idx += 1
    cap.release()

    if not frames:
        raise ValueError(f"Could not extract any frames from {video_path}")

    return torch.stack(frames)   # (T, 3, 224, 224)


# ── CAV-MAE video encoder wrapper ─────────────────────────────────────────────

class CAVMAEVideoEncoder:
    """
    Wraps CAV-MAE's vision branch to extract per-frame video embeddings.

    Call extract(video_path) → numpy array (T, 512) of per-frame embeddings,
    same format as CAVP's cavp_feats from Extract_CAVP_Features.

    Parameters
    ----------
    ckpt_path : str
        Path to cavmae_vgg.pth (downloaded by setup_cavmae.py).
    cavmae_src : str
        Path to the cav-mae/src directory (cloned by setup_cavmae.py).
    device : torch.device
    fps : int
        Sampling rate for video frames (should match CAVP's 4 fps).
    batch_size : int
        Frames processed per forward pass (reduce if OOM).
    """

    def __init__(
        self,
        ckpt_path: str  = _DEFAULT_CAVMAE_CKPT,
        cavmae_src: str = _DEFAULT_CAVMAE_SRC,
        device: torch.device = torch.device("cuda"),
        fps: int   = 4,
        batch_size: int = 32,
    ):
        self.device     = device
        self.fps        = fps
        self.batch_size = batch_size

        # ── Load CAV-MAE ──────────────────────────────────────────────────────
        cavmae_src = str(Path(cavmae_src).resolve())
        if cavmae_src not in sys.path:
            sys.path.insert(0, cavmae_src)

        try:
            from models import CAVMAE  # noqa: F401  from YuanGongND/cav-mae/src/models/
        except ImportError:
            raise ImportError(
                "CAV-MAE source not found.\n"
                f"Expected path: {cavmae_src}\n"
                "Run:  python AudioGRAM_CAVMAE/setup_cavmae.py"
            )

        from models import CAVMAE

        print(f"[CAVMAEVideoEncoder] Loading checkpoint from {ckpt_path}")
        model = CAVMAE()
        sd = torch.load(ckpt_path, map_location="cpu")
        # The VGGSound checkpoint may have different key prefixes — strip 'module.'
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        model.load_state_dict(sd, strict=False)
        self.model = model.to(device).eval()
        print("[CAVMAEVideoEncoder] Loaded.")

    @torch.no_grad()
    def extract(self, video_path: str) -> np.ndarray:
        """
        Extract clip-level video embeddings for a video file.

        Returns
        -------
        numpy array of shape (T, 512) — one 512-d embedding per frame,
        compatible with the ev_raw expected by GRAMGuidanceCAVMAE.
        """
        frames = extract_video_frames(video_path, fps=self.fps)   # (T, 3, 224, 224)
        T = frames.shape[0]
        feats = []

        for start in range(0, T, self.batch_size):
            batch = frames[start : start + self.batch_size].to(self.device)  # (B, 3, H, W)
            # CAV-MAE vision encoder expects (B, C, H, W) — call the image encoder
            feat = self.model.forward_vision_encoder(batch)   # (B, 512)
            feat = F.normalize(feat, dim=-1)
            feats.append(feat.cpu().float().numpy())

        return np.concatenate(feats, axis=0)   # (T, 512)
