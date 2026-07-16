"""
AudioGRAM_Flow_Contrastive – contrastive GRAM ablation runner.

Modes tested:
  off                    : MMAudio CFG only
  cfg                    : same (explicit label)
  cosine_contrastive     : CAVP cosine attract + cosine repel
  gram_contrastive       : GRAM attract    + GRAM repel
  signed_gram_contrastive: signed_gram attract + GRAM repel  ← recommended

The NEGATIVE video embedding is extracted from one of the OTHER demo videos
(e.g., if target is gun.mp4, use car.mp4 as negative).

Usage
-----
python AudioGRAM_Flow_Contrastive/run_ablation.py \\
    --video      Diff-Foley/inference/demo_videos/gun.mp4 \\
    --neg_video  Diff-Foley/inference/demo_videos/drum.mp4 \\
    --modes      off cosine_contrastive signed_gram_contrastive \\
    --samples 2
"""

from __future__ import annotations
import argparse
import os
import sys
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Diff-Foley" / "inference"))
sys.path.insert(0, str(_ROOT / "Diff-Foley"))
sys.path.insert(0, str(_ROOT / "MMAudio"))

from mmaudio.eval_utils import all_model_cfg, load_video, ModelConfig
from mmaudio.model.networks import MMAudio, get_my_mmaudio
from mmaudio.model.utils.features_utils import FeaturesUtils

from demo_util import Extract_CAVP_Features

from AudioGRAM_Flow_Contrastive.gram_guidance import ContrastiveFlowGRAMGuidance
from AudioGRAM_Flow_Contrastive.sampler import ContrastiveFlowSampler

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def parse_args():
    p = argparse.ArgumentParser(description="AudioGRAM_Flow_Contrastive ablation")
    p.add_argument("--video",       required=True,
                   help="Target video (positive signal)")
    p.add_argument("--neg_video",   default=None,
                   help="Negative video for repulsion. If omitted, uses a random ev_neg.")
    p.add_argument("--modes",       nargs="+",
                   default=["off", "cfg",
                            "cosine_contrastive",
                            "gram_contrastive",
                            "signed_gram_contrastive"])
    p.add_argument("--samples",     type=int,   default=2)
    p.add_argument("--steps",       type=int,   default=25)
    p.add_argument("--cfg_strength",type=float, default=4.5)
    p.add_argument("--gram_eta",    type=float, default=0.05)
    p.add_argument("--gram_warmup", type=int,   default=5)
    p.add_argument("--contrastive_lambda", type=float, default=0.5,
                   help="Weight for the repulsion term")
    p.add_argument("--duration",    type=float, default=8.0)
    p.add_argument("--variant",     default="large_44k_v2",
                   choices=list(all_model_cfg.keys()))
    p.add_argument("--out_dir",     default="./ablation_results_flow_contrastive")
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--cavp_config",
                   default="./config/Stage1_CAVP.yaml")
    p.add_argument("--cavp_ckpt",
                   default="./diff_foley_ckpt/cavp_epoch66.ckpt")
    return p.parse_args()


def load_mmaudio(variant, device, dtype):
    model_cfg: ModelConfig = all_model_cfg[variant]
    model_cfg.download_if_needed()
    orig = os.getcwd()
    os.chdir(_ROOT / "MMAudio")
    net = get_my_mmaudio(model_cfg.model_name).to(device, dtype).eval()
    net.load_weights(torch.load(str(model_cfg.model_path),
                                map_location=device, weights_only=True))
    feature_utils = FeaturesUtils(
        tod_vae_ckpt=str(model_cfg.vae_path),
        synchformer_ckpt=str(model_cfg.synchformer_ckpt),
        enable_conditions=True, mode=model_cfg.mode,
        bigvgan_vocoder_ckpt=(str(model_cfg.bigvgan_16k_path)
                              if model_cfg.bigvgan_16k_path else None),
        need_vae_encoder=False,
    ).to(device, dtype).eval()
    os.chdir(orig)
    return net, feature_utils, model_cfg


def extract_cavp_embedding(extract_cavp, video_path: str, duration: float,
                             tmp_dir: str, device) -> torch.Tensor:
    feats, _ = extract_cavp(video_path, start_second=0, truncate_second=duration,
                             tmp_path=tmp_dir)
    ev = F.normalize(torch.from_numpy(feats).mean(0).to(device).float(), dim=0)
    return ev   # (512,)


def _resolve_path(p: str | Path) -> Path:
    """Resolve relative paths from repo root (safe after os.chdir)."""
    path = Path(p)
    if path.is_absolute():
        return path
    return (_ROOT / path).resolve()


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype  = torch.bfloat16

    video_path = _resolve_path(args.video)
    neg_path   = _resolve_path(args.neg_video) if args.neg_video else None
    video_stem = video_path.stem
    out_dir    = Path(args.out_dir) / video_stem
    tmp_dir    = Path(args.out_dir) / "_temp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    _CONTRAST_MODES = {"cosine_contrastive", "gram_contrastive", "signed_gram_contrastive"}
    need_cavp = any(m in args.modes for m in _CONTRAST_MODES)

    # ── 1. MMAudio ────────────────────────────────────────────────────────────
    log.info("Loading MMAudio (%s)…", args.variant)
    net, feature_utils, model_cfg = load_mmaudio(args.variant, device, dtype)
    seq_cfg = model_cfg.seq_cfg

    # ── 2. CAVP video embeddings ───────────────────────────────────────────────
    orig = os.getcwd()
    os.chdir(_ROOT / "Diff-Foley" / "inference")
    extract_cavp = Extract_CAVP_Features(
        fps=4, batch_size=40, device=device,
        config_path=args.cavp_config, ckpt_path=args.cavp_ckpt,
    )

    ev_pos = extract_cavp_embedding(
        extract_cavp, str(video_path), args.duration, str(tmp_dir), device
    )
    log.info("ev_pos: %s  norm=%.4f", ev_pos.shape, ev_pos.norm())

    if neg_path:
        ev_neg = extract_cavp_embedding(
            extract_cavp, str(neg_path), args.duration, str(tmp_dir), device
        )
        log.info("ev_neg (from %s): norm=%.4f", neg_path.stem, ev_neg.norm())
    else:
        # Use a random orthogonal embedding as negative
        ev_neg = F.normalize(torch.randn(512, device=device), dim=0)
        log.info("ev_neg: random unit vector (no neg_video supplied)")

    cavp_model = extract_cavp.stage1_model if need_cavp else None
    os.chdir(orig)

    # ── 3. Build sampler ──────────────────────────────────────────────────────
    gram_guidance = ContrastiveFlowGRAMGuidance(
        feature_utils=feature_utils,
        cavp_model=cavp_model,
        device=device,
        contrastive_lambda=args.contrastive_lambda,
    ) if need_cavp else None

    sampler = ContrastiveFlowSampler(
        net=net, feature_utils=feature_utils,
        gram_guidance=gram_guidance, device=device,
        num_steps=args.steps, cfg_strength=args.cfg_strength,
        gram_eta=args.gram_eta, gram_warmup=args.gram_warmup,
    )

    # ── 4. MMAudio video conditioning ─────────────────────────────────────────
    os.chdir(_ROOT / "MMAudio")
    video_info  = load_video(video_path, args.duration)
    os.chdir(orig)

    clip_frames = video_info.clip_frames.unsqueeze(0).to(device, dtype)
    sync_frames = video_info.sync_frames.unsqueeze(0).to(device, dtype)
    seq_cfg.duration = video_info.duration_sec
    net.update_seq_lengths(seq_cfg.latent_seq_len, seq_cfg.clip_seq_len, seq_cfg.sync_seq_len)

    clip_features = feature_utils.encode_video_with_clip(clip_frames, batch_size=40).clone()
    sync_features = feature_utils.encode_video_with_sync(sync_frames, batch_size=40).clone()
    text_features = net.get_empty_string_sequence(1)
    neg_text_feat = net.get_empty_string_sequence(1)
    preprocessed_conditions = net.preprocess_conditions(clip_features, sync_features, text_features)
    empty_conditions = net.get_empty_conditions(1, negative_text_features=neg_text_feat)

    rng = torch.Generator(device=device)

    # ── 5. Run modes ──────────────────────────────────────────────────────────
    log.info("video=%s  neg=%s  modes=%s  lambda=%.2f",
             video_stem,
             Path(args.neg_video).stem if args.neg_video else "random",
             args.modes, args.contrastive_lambda)

    for mode in args.modes:
        mode_dir = out_dir / mode
        mode_dir.mkdir(parents=True, exist_ok=True)

        for s in range(args.samples):
            rng.manual_seed(args.seed + s)
            x0 = torch.randn(1, net.latent_seq_len, net.latent_dim,
                             device=device, dtype=dtype, generator=rng)

            x1 = sampler.sample(
                x0, preprocessed_conditions, empty_conditions,
                ev_pos=ev_pos if mode in _CONTRAST_MODES else None,
                ev_neg=ev_neg if mode in _CONTRAST_MODES else None,
                mode=mode,
            )

            x1_unnorm = net.unnormalize(x1)
            spec      = feature_utils.decode(x1_unnorm)
            audio     = feature_utils.vocode(spec).float().cpu()
            audio     = audio.reshape(-1).unsqueeze(0)   # (1, T)

            save_path = mode_dir / f"sample_{s}.wav"
            torchaudio.save(str(save_path), audio, seq_cfg.sampling_rate)
            log.info("  saved: %s", save_path)

    log.info("Done. Results in: %s", out_dir)


if __name__ == "__main__":
    main()
