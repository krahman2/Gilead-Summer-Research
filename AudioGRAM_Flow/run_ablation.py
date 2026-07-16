"""
AudioGRAM_Flow – ablation runner.

Generates audio for a single video under multiple guidance modes and saves
results to:
    <out_dir>/<video_stem>/<mode>/sample_<i>.wav

Usage
-----
python AudioGRAM_Flow/run_ablation.py \\
    --video  Diff-Foley/inference/demo_videos/gun.mp4 \\
    --modes  off cosine signed_gram \\
    --samples 2 --steps 25
"""

from __future__ import annotations
import argparse
import os
import sys
import logging
from pathlib import Path

import torch
import torchaudio

# ── Path setup ─────────────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Diff-Foley" / "inference"))
sys.path.insert(0, str(_ROOT / "Diff-Foley"))
sys.path.insert(0, str(_ROOT / "MMAudio"))

from mmaudio.eval_utils import all_model_cfg, load_video, ModelConfig
from mmaudio.model.flow_matching import FlowMatching
from mmaudio.model.networks import MMAudio, get_my_mmaudio
from mmaudio.model.utils.features_utils import FeaturesUtils

from demo_util import Extract_CAVP_Features

from AudioGRAM_Flow.gram_guidance import FlowGRAMGuidance
from AudioGRAM_Flow.sampler import FlowGuidedSampler

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="AudioGRAM_Flow ablation")
    p.add_argument("--video",   required=True)
    p.add_argument("--modes",   nargs="+",
                   default=["off", "cfg", "cosine", "gram", "signed_gram"])
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--steps",   type=int, default=25)
    p.add_argument("--cfg_strength", type=float, default=4.5)
    p.add_argument("--gram_eta",     type=float, default=0.05)
    p.add_argument("--gram_warmup",  type=int,   default=5)
    p.add_argument("--duration",     type=float, default=8.0)
    p.add_argument("--variant",      default="large_44k_v2",
                   choices=list(all_model_cfg.keys()))
    p.add_argument("--out_dir",  default="./ablation_results_flow")
    p.add_argument("--seed",     type=int, default=42)
    # CAVP paths — relative to Diff-Foley/inference/ (we chdir there before loading)
    p.add_argument("--cavp_config",
                   default="./config/Stage1_CAVP.yaml")
    p.add_argument("--cavp_ckpt",
                   default="./diff_foley_ckpt/cavp_epoch66.ckpt")
    return p.parse_args()


# ── Model loading ──────────────────────────────────────────────────────────────

def load_mmaudio(variant: str, device: torch.device, dtype: torch.dtype):
    model_cfg: ModelConfig = all_model_cfg[variant]
    model_cfg.download_if_needed()

    # Work from MMAudio directory so relative weight paths resolve
    orig_dir = os.getcwd()
    os.chdir(_ROOT / "MMAudio")

    net: MMAudio = get_my_mmaudio(model_cfg.model_name).to(device, dtype).eval()
    net.load_weights(torch.load(str(model_cfg.model_path),
                                map_location=device, weights_only=True))

    feature_utils = FeaturesUtils(
        tod_vae_ckpt=str(model_cfg.vae_path),
        synchformer_ckpt=str(model_cfg.synchformer_ckpt),
        enable_conditions=True,
        mode=model_cfg.mode,
        bigvgan_vocoder_ckpt=(str(model_cfg.bigvgan_16k_path)
                              if model_cfg.bigvgan_16k_path else None),
        need_vae_encoder=False,
    )
    feature_utils = feature_utils.to(device, dtype).eval()

    os.chdir(orig_dir)
    return net, feature_utils, model_cfg


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype  = torch.bfloat16  # MMAudio runs in bfloat16

    video_path  = Path(args.video).resolve()
    video_stem  = video_path.stem
    out_dir     = Path(args.out_dir) / video_stem
    tmp_dir     = Path(args.out_dir) / "_temp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    _CAVP_MODES = {"cosine", "gram", "signed_gram"}
    need_cavp   = any(m in args.modes for m in _CAVP_MODES)

    # ── 1. Load MMAudio ────────────────────────────────────────────────────────
    log.info("Loading MMAudio (%s)…", args.variant)
    net, feature_utils, model_cfg = load_mmaudio(args.variant, device, dtype)
    seq_cfg = model_cfg.seq_cfg

    # ── 2. Load CAVP (guidance encoder + video embedder) ──────────────────────
    # Work from inference dir so CAVP config paths resolve
    orig_dir = os.getcwd()
    os.chdir(_ROOT / "Diff-Foley" / "inference")

    extract_cavp = Extract_CAVP_Features(
        fps=4, batch_size=40, device=device,
        config_path=args.cavp_config,
        ckpt_path=args.cavp_ckpt,
    )
    cavp_model = extract_cavp.stage1_model if need_cavp else None

    log.info("Extracting CAVP video embedding: %s", video_path)
    cavp_feats, _ = extract_cavp(
        str(video_path), start_second=0, truncate_second=args.duration,
        tmp_path=str(tmp_dir),
    )
    os.chdir(orig_dir)

    import torch.nn.functional as F
    import numpy as np
    ev = F.normalize(
        torch.from_numpy(cavp_feats).mean(dim=0).to(device).float(), dim=0
    )  # (512,)
    log.info("Video embedding: shape=%s  norm=%.4f", ev.shape, ev.norm().item())

    # ── 3. Build guidance + sampler ───────────────────────────────────────────
    gram_guidance = FlowGRAMGuidance(
        feature_utils=feature_utils,
        cavp_model=cavp_model,
        device=device,
    ) if need_cavp else None

    sampler = FlowGuidedSampler(
        net=net,
        feature_utils=feature_utils,
        gram_guidance=gram_guidance,
        device=device,
        num_steps=args.steps,
        cfg_strength=args.cfg_strength,
        gram_eta=args.gram_eta,
        gram_warmup=args.gram_warmup,
    )

    # ── 4. Load video for MMAudio conditioning ────────────────────────────────
    os.chdir(_ROOT / "MMAudio")
    video_info = load_video(video_path, args.duration)
    clip_frames = video_info.clip_frames.unsqueeze(0).to(device, dtype)
    sync_frames = video_info.sync_frames.unsqueeze(0).to(device, dtype)
    os.chdir(orig_dir)

    seq_cfg.duration = video_info.duration_sec
    net.update_seq_lengths(seq_cfg.latent_seq_len,
                            seq_cfg.clip_seq_len,
                            seq_cfg.sync_seq_len)

    clip_features = feature_utils.encode_video_with_clip(clip_frames, batch_size=40).clone()
    sync_features = feature_utils.encode_video_with_sync(sync_frames, batch_size=40).clone()
    text_features = net.get_empty_string_sequence(1)   # no text prompt
    neg_text_feat = net.get_empty_string_sequence(1)

    preprocessed_conditions = net.preprocess_conditions(
        clip_features, sync_features, text_features
    )
    empty_conditions = net.get_empty_conditions(1, negative_text_features=neg_text_feat)

    rng = torch.Generator(device=device)

    # ── 5. Run each mode ──────────────────────────────────────────────────────
    log.info("Sampling video=%s  modes=%s  samples=%d  steps=%d",
             video_stem, args.modes, args.samples, args.steps)

    for mode in args.modes:
        mode_dir = out_dir / mode
        mode_dir.mkdir(parents=True, exist_ok=True)

        for s in range(args.samples):
            rng.manual_seed(args.seed + s)
            x0 = torch.randn(
                1, net.latent_seq_len, net.latent_dim,
                device=device, dtype=dtype, generator=rng,
            )

            x1 = sampler.sample(
                x0=x0,
                preprocessed_conditions=preprocessed_conditions,
                empty_conditions=empty_conditions,
                ev=ev if mode in _CAVP_MODES else None,
                mode=mode,
            )

            # Decode latent → mel → waveform
            x1_unnorm = net.unnormalize(x1)
            spec  = feature_utils.decode(x1_unnorm)
            audio = feature_utils.vocode(spec).float().cpu()  # (B, [1,] T)
            audio = audio.reshape(-1).unsqueeze(0)             # (1, T) always

            save_path = mode_dir / f"sample_{s}.wav"
            torchaudio.save(str(save_path), audio, seq_cfg.sampling_rate)
            log.info("  saved: %s", save_path)

    log.info("Done. Results in: %s", out_dir)
    log.info("To score: python AudioGRAM/eval_cavp_cosine.py "
             "--video %s --results %s", args.video, out_dir)


if __name__ == "__main__":
    main()
