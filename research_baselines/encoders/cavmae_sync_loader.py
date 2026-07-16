# -*- coding: utf-8 -*-
"""
CAV-MAE Sync loader — frame-level audio-visual encoder (CVPR 2025).

Drop-in replacement for original CAV-MAE in contrastive guidance.
Weights: clone vendor/cav-mae-sync and download retrieval checkpoint from:
  https://github.com/edsonroteia/cav-mae-sync

Usage
-----
from research_baselines.encoders.cavmae_sync_loader import load_cavmae_sync
"""
from __future__ import annotations
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_BASELINES = Path(__file__).resolve().parents[1]
_VENDOR = _BASELINES / "vendor" / "cav-mae-sync"
_ORIG = Path(__file__).resolve().parents[2] / "AudioGRAM_CAVMAE" / "cav-mae"


def _ensure_paths():
    for p in (_VENDOR / "src", _ORIG / "src"):
        s = str(p)
        if p.exists() and s not in sys.path:
            sys.path.insert(0, s)


def load_cavmae_sync(
    ckpt_path: str | Path | None = None,
    device: torch.device | str = "cuda",
    fallback_original: bool = True,
):
    """
    Load CAV-MAE Sync if checkpoint exists, else fall back to original CAV-MAE.

    Returns (model, is_sync: bool).
    """
    _ensure_paths()
    device = torch.device(device)

    ckpt_path = Path(ckpt_path) if ckpt_path else _BASELINES / "checkpoints" / "cavmae_sync"
    if ckpt_path.is_dir():
        ckpt_files = list(ckpt_path.glob("*.pth")) + list(ckpt_path.glob("*.pt"))
        ckpt_path = ckpt_files[0] if ckpt_files else ckpt_path

    if ckpt_path.is_file() and _VENDOR.exists():
        try:
            from models.cav_mae_sync import CAVMAE  # type: ignore
            model = CAVMAE(
                img_size=(224, 224), patch_size=16, embed_dim=768,
                modality_specific_depth=11, num_heads=12, mlp_ratio=4,
                norm_layer=torch.nn.LayerNorm, norm_pix_loss=True,
                tr_pos=False, use_reg_tokens=True,
            )
            state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if "model" in state:
                state = state["model"]
            model.load_state_dict(state, strict=False)
            model.to(device).eval()
            for p in model.parameters():
                p.requires_grad_(False)
            return model, True
        except Exception as e:
            print(f"CAV-MAE Sync load failed ({e}), trying original CAV-MAE")

    if fallback_original:
        return load_original_cavmae(device)

    raise FileNotFoundError(
        f"No CAV-MAE Sync checkpoint at {ckpt_path}. "
        "Run: python research_baselines/setup_baselines.py --cavmae_sync"
    )


def load_original_cavmae(device: torch.device | str = "cuda"):
    """Load existing vgg_65.5 CAV-MAE checkpoint from AudioGRAM_CAVMAE."""
    _ensure_paths()
    device = torch.device(device)
    ckpt = Path(__file__).resolve().parents[2] / "AudioGRAM_CAVMAE" / "cav-mae" / "pretrained_models" / "cavmae_vgg.pth"
    if not ckpt.exists():
        ckpt = Path(__file__).resolve().parents[2] / "AudioGRAM_Flow_CAVMAE" / "cavmae_vgg.pth"
    if not ckpt.exists():
        raise FileNotFoundError("Run download_cavmae.py first")

    from models.cav_mae import CAVMAE  # type: ignore
    model = CAVMAE(
        img_size=(224, 224), patch_size=16, embed_dim=768,
        modality_specific_depth=11, num_heads=12, mlp_ratio=4,
        norm_layer=torch.nn.LayerNorm, norm_pix_loss=True, tr_pos=False,
    )
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, False


@torch.no_grad()
def embed_video(model, frames: torch.Tensor, is_sync: bool = False) -> torch.Tensor:
    """
    frames: (B, T, C, H, W) or (B, C, H, W)
    Returns (B, D) global embedding.
    """
    if frames.dim() == 5:
        frames = frames.mean(dim=1)
    if hasattr(model, "forward_visual_encoder"):
        feat = model.forward_visual_encoder(frames)
    else:
        v = model.patch_embed_v(frames)
        v = v + model.pos_embed_v[:, : v.size(1), :]
        v = v + model.modality_v
        for blk in model.blocks_v:
            v = blk(v)
        for blk in model.blocks_u:
            v = blk(v, "v")
        v = model.norm_v(v)
        feat = v.mean(dim=1)
    return F.normalize(feat, dim=-1)
