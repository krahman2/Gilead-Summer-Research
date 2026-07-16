# -*- coding: utf-8 -*-
"""
Evaluate a trained AudioGRAM checkpoint on FoleyBench clips.

Usage
-----
python AudioGRAM_Training/eval/run_checkpoint.py \\
    --checkpoint AudioGRAM_Training/runs/audiogram_flow_final.pth \\
    --video foleybench_test/videos/5.mp4 \\
    --caption "Cars drift on a racetrack"
"""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

import torch
import torchaudio

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "MMAudio"))

from mmaudio.eval_utils import all_model_cfg, load_video
from mmaudio.model.flow_matching import FlowMatching
from mmaudio.model.networks import get_my_mmaudio
from mmaudio.model.utils.features_utils import FeaturesUtils


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--caption", default="audio matching the video")
    p.add_argument("--variant", default="large_44k_v2")
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--out", default="./AudioGRAM_Training/eval_outputs/sample.wav")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    cfg = all_model_cfg[args.variant]
    cfg.download_if_needed()

    os.chdir(_ROOT / "MMAudio")
    net = get_my_mmaudio(cfg.model_name).to(device, dtype).eval()
    net.load_weights(torch.load(args.checkpoint, map_location=device, weights_only=True))
    fu = FeaturesUtils(
        tod_vae_ckpt=str(cfg.vae_path),
        synchformer_ckpt=str(cfg.synchformer_ckpt),
        enable_conditions=True, mode=cfg.mode,
        bigvgan_vocoder_ckpt=str(cfg.bigvgan_16k_path) if cfg.bigvgan_16k_path else None,
        need_vae_encoder=False,
    ).to(device, dtype).eval()

    video_info = load_video(args.video, cfg.seq_cfg.duration)
    clip = video_info.clip_frames.unsqueeze(0).to(device, dtype)
    sync = video_info.sync_frames.unsqueeze(0).to(device, dtype)
    clip_f = fu.encode_video_with_clip(clip, batch_size=40)
    sync_f = fu.encode_video_with_sync(sync, batch_size=40)
    text_f = fu.encode_text([args.caption]).unsqueeze(1)
    net.update_seq_lengths(cfg.seq_cfg.latent_seq_len, clip.shape[1], sync.shape[1])
    pre = net.preprocess_conditions(clip_f, sync_f, text_f)
    empty = net.get_empty_conditions(1)

    fm = FlowMatching(num_steps=args.steps)
    cfg_strength = 4.5
    x0 = torch.randn(1, net.latent_seq_len, net.latent_dim, device=device, dtype=dtype)
    x = fm.to_data(
        lambda t, x: net.ode_wrapper(t, x, pre, empty, cfg_strength),
        x0,
    )
    x_unnorm = net.unnormalize(x)
    spec = fu.decode(x_unnorm)
    wav = fu.vocode(spec).float().cpu().reshape(1, -1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(out), wav.cpu(), cfg.seq_cfg.sampling_rate)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
