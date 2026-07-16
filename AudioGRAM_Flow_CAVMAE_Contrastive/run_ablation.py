"""
AudioGRAM_Flow_CAVMAE_Contrastive - ablation runner.

The most complex model in the AudioGRAM family:
  - MMAudio (CVPR 2025) as the base flow matching generator
  - CAV-MAE-Scale+ as the audio-visual encoder (stronger than CAVP/CNN14)
  - Signed Gram guidance as the attraction objective
  - Contrastive repulsion from a negative video embedding

Usage
-----
python AudioGRAM_Flow_CAVMAE_Contrastive/run_ablation.py \\
    --video     Diff-Foley/inference/demo_videos/gun.mp4 \\
    --neg_video Diff-Foley/inference/demo_videos/drum.mp4 \\
    --cavmae_ckpt AudioGRAM_Flow_CAVMAE/cavmae_vgg.pth \\
    --modes off contrastive \\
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
sys.path.insert(0, str(_ROOT / "AudioGRAM_CAVMAE" / "cav-mae" / "src"))

from mmaudio.eval_utils import all_model_cfg, load_video, ModelConfig
from mmaudio.model.networks import get_my_mmaudio
from mmaudio.model.utils.features_utils import FeaturesUtils

from AudioGRAM_Flow_CAVMAE_Contrastive.gram_guidance import ContrastiveFlowGRAMCAVMAE
from AudioGRAM_Flow_CAVMAE_Contrastive.sampler import ContrastiveFlowSamplerCAVMAE

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def parse_args():
    p = argparse.ArgumentParser(description="AudioGRAM_Flow_CAVMAE_Contrastive ablation")
    p.add_argument("--video",       required=True,
                   help="Target (positive) video path")
    p.add_argument("--neg_video",   default=None,
                   help="Negative video for repulsion. Omit for random unit vector.")
    p.add_argument("--modes",       nargs="+", default=["off", "contrastive"])
    p.add_argument("--samples",     type=int,   default=2)
    p.add_argument("--steps",       type=int,   default=25)
    p.add_argument("--cfg_strength",type=float, default=4.5)
    p.add_argument("--gram_eta",    type=float, default=0.05)
    p.add_argument("--gram_warmup", type=int,   default=5)
    p.add_argument("--contrastive_lambda", type=float, default=0.5)
    p.add_argument("--duration",    type=float, default=8.0)
    p.add_argument("--variant",     default="large_44k_v2",
                   choices=list(all_model_cfg.keys()))
    p.add_argument("--out_dir",     default="./ablation_results_cavmae_contrastive")
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--cavmae_ckpt",
                   default="./AudioGRAM_Flow_CAVMAE/cavmae_vgg.pth",
                   help="Path to CAV-MAE-Scale+ VGGSound checkpoint")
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


def load_cavmae(ckpt_path: str, device):
    """Load CAV-MAE-Scale+ model from checkpoint."""
    sys.path.insert(0, str(_ROOT / "AudioGRAM_CAVMAE" / "cav-mae" / "src"))
    import models as cavmae_models  # noqa: PLC0415

    model = cavmae_models.CAVMAEFT(
        label_dim=309,      # VGGSound has 309 classes
        img_size=224,
        audio_length=1024,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        modality_specific_depth=11,
        num_heads=12,
        norm_layer=torch.nn.LayerNorm,
        norm_pix_loss=False,
        tr_pos=True,
    )
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=False)
    return model.to(device).eval()


def _cavmae_embed_video_frames(cavmae_model, frames_t: torch.Tensor) -> torch.Tensor:
    """
    frames_t: (T, 3, 224, 224) - normalised video frames
    Returns  : (768,) normalised video embedding (average over frames).

    Replicates 'videoonly' mode but stops before mlp_head.
    """
    with torch.no_grad():
        all_feats = []
        for i in range(frames_t.shape[0]):
            v = frames_t[i].unsqueeze(0)    # (1, 3, 224, 224)
            v = cavmae_model.patch_embed_v(v)
            v = v + cavmae_model.pos_embed_v
            v = v + cavmae_model.modality_v
            for blk in cavmae_model.blocks_v:
                v = blk(v)
            for blk in cavmae_model.blocks_u:
                v = blk(v, "v")
            v = cavmae_model.norm_v(v)
            all_feats.append(v.mean(dim=1))  # (1, 768)
        feat = torch.cat(all_feats, dim=0).mean(dim=0)   # (768,)
    return F.normalize(feat, dim=0)


def extract_cavmae_video_embedding(cavmae_model, video_path: str,
                                    duration: float, device) -> torch.Tensor:
    """Extract normalised CAV-MAE video embedding for a video file."""
    import cv2
    cap      = cv2.VideoCapture(str(video_path))
    fps      = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # Sample at most 16 frames evenly spaced
    total_frames = int(fps * duration)
    sample_every = max(1, total_frames // 16)

    frames = []
    fi = 0
    while len(frames) < 16:
        ret, frame = cap.read()
        if not ret:
            break
        if fi % sample_every == 0:
            frame = cv2.resize(frame, (224, 224))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        fi += 1
    cap.release()

    if not frames:
        log.warning("No frames extracted from %s; using random ev.", video_path)
        return F.normalize(torch.randn(768, device=device), dim=0)

    import numpy as np
    frames_np = np.stack(frames).astype(np.float32) / 255.0
    frames_t  = torch.from_numpy(frames_np).permute(0, 3, 1, 2)  # (T, 3, 224, 224)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    frames_t = (frames_t - mean) / std
    frames_t = frames_t.to(device)

    return _cavmae_embed_video_frames(cavmae_model, frames_t)


def _resolve_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (_ROOT / path).resolve()


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype  = torch.bfloat16

    video_path  = _resolve_path(args.video)
    neg_path    = _resolve_path(args.neg_video) if args.neg_video else None
    video_stem  = video_path.stem
    out_dir     = Path(args.out_dir) / video_stem
    tmp_dir     = Path(args.out_dir) / "_temp"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # ?? 1. MMAudio ????????????????????????????????????????????????????????????
    log.info("Loading MMAudio (%s)...", args.variant)
    net, feature_utils, model_cfg = load_mmaudio(args.variant, device, dtype)
    seq_cfg = model_cfg.seq_cfg

    # ?? 2. CAV-MAE checkpoint ??????????????????????????????????????????????????
    ckpt_path = _resolve_path(args.cavmae_ckpt)
    if not ckpt_path.exists():
        log.error("CAV-MAE checkpoint not found: %s", ckpt_path)
        log.error("Run: python download_cavmae.py")
        sys.exit(1)

    log.info("Loading CAV-MAE from %s...", ckpt_path)
    cavmae_model = load_cavmae(str(ckpt_path), device)

    # ?? 3. CAV-MAE video embeddings ????????????????????????????????????????????
    log.info("Extracting CAV-MAE embeddings...")
    ev_pos = extract_cavmae_video_embedding(
        cavmae_model, str(video_path), args.duration, device
    )
    log.info("ev_pos: %s  norm=%.4f", ev_pos.shape, ev_pos.norm())

    if neg_path:
        ev_neg   = extract_cavmae_video_embedding(
            cavmae_model, str(neg_path), args.duration, device
        )
        log.info("ev_neg (%s): norm=%.4f", neg_path.stem, ev_neg.norm())
    else:
        ev_neg = F.normalize(torch.randn(ev_pos.shape[0], device=device), dim=0)
        log.info("ev_neg: random unit vector (no neg_video supplied)")

    # ?? 4. Guidance module ?????????????????????????????????????????????????????
    gram_guidance = ContrastiveFlowGRAMCAVMAE(
        feature_utils=feature_utils,
        cavmae_model=cavmae_model,
        device=device,
        contrastive_lambda=args.contrastive_lambda,
    )

    sampler = ContrastiveFlowSamplerCAVMAE(
        net=net, feature_utils=feature_utils,
        gram_guidance=gram_guidance, device=device,
        num_steps=args.steps, cfg_strength=args.cfg_strength,
        gram_eta=args.gram_eta, gram_warmup=args.gram_warmup,
    )

    # ?? 5. MMAudio video conditioning ??????????????????????????????????????????
    orig = os.getcwd()
    os.chdir(_ROOT / "MMAudio")
    video_info = load_video(video_path, args.duration)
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

    # ?? 6. Run modes ???????????????????????????????????????????????????????????
    log.info("video=%s  modes=%s  lambda=%.2f  eta=%.3f",
             video_stem, args.modes, args.contrastive_lambda, args.gram_eta)

    for mode in args.modes:
        mode_dir = out_dir / mode
        mode_dir.mkdir(parents=True, exist_ok=True)

        for s in range(args.samples):
            rng.manual_seed(args.seed + s)
            x0 = torch.randn(1, net.latent_seq_len, net.latent_dim,
                             device=device, dtype=dtype, generator=rng)

            x1 = sampler.sample(
                x0, preprocessed_conditions, empty_conditions,
                ev_pos=ev_pos if mode == "contrastive" else None,
                ev_neg=ev_neg if mode == "contrastive" else None,
                mode=mode,
            )

            x1_unnorm = net.unnormalize(x1)
            spec      = feature_utils.decode(x1_unnorm)
            audio     = feature_utils.vocode(spec).float().cpu()
            audio     = audio.reshape(-1).unsqueeze(0)

            save_path = mode_dir / f"sample_{s}.wav"
            torchaudio.save(str(save_path), audio, seq_cfg.sampling_rate)
            log.info("  saved: %s", save_path)

    log.info("Done. Results in: %s", out_dir)


if __name__ == "__main__":
    main()
