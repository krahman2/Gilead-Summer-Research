# -*- coding: utf-8 -*-
"""
CLAP encoder utilities — laion/clap-htsat-fused drop-in for AudioGRAM text guidance.

Usage
-----
from research_baselines.encoders.clap_htsat import load_clap_htsat, embed_text, embed_audio_mel
"""
from __future__ import annotations
import torch
import torch.nn.functional as F

DEFAULT_MODEL = "laion/clap-htsat-fused"
# HF CLAP processor output: (B, 1, time, freq)
HTSAT_TIME = 1001
HTSAT_FREQ = 64


def load_clap_htsat(model_name: str = DEFAULT_MODEL, device: torch.device | str = "cuda"):
    from transformers import ClapModel, ClapProcessor
    device = torch.device(device)
    model = ClapModel.from_pretrained(model_name).to(device).eval()
    processor = ClapProcessor.from_pretrained(model_name)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, processor


def mel_to_clap_input(mel: torch.Tensor) -> torch.Tensor:
    """MMAudio mel (B,128,T) -> CLAP (B,1,time,freq)."""
    if mel.dim() == 3:
        mel = mel.unsqueeze(1)
    if mel.shape[2] > mel.shape[3]:
        mel = mel.permute(0, 1, 3, 2)
    mel_r = F.interpolate(mel.float(), size=(HTSAT_FREQ, HTSAT_TIME),
                          mode="bilinear", align_corners=False)
    return mel_r.permute(0, 1, 3, 2)


@torch.enable_grad()
def embed_audio_mel(clap_model, mel: torch.Tensor) -> torch.Tensor:
    """Differentiable CLAP audio embedding from decoded mel."""
    x = mel_to_clap_input(mel)
    out = clap_model.get_audio_features(input_features=x)
    return F.normalize(out, dim=-1)


@torch.no_grad()
def embed_text(clap_model, processor, texts: list[str], device: torch.device) -> torch.Tensor:
    inputs = processor(text=texts, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    out = clap_model.get_text_features(**inputs)
    return F.normalize(out, dim=-1)
