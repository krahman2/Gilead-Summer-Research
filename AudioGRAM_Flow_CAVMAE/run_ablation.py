"""
AudioGRAM_Flow_CAVMAE – ablation runner.

Same as AudioGRAM_Flow/run_ablation.py but uses CAV-MAE for guidance encoder.
CAV-MAE video features also provide the ev (video embedding) for GRAM loss.

Usage
-----
python AudioGRAM_Flow_CAVMAE/run_ablation.py \\
    --video  Diff-Foley/inference/demo_videos/gun.mp4 \\
    --modes  off cosine signed_gram \\
    --cavmae_ckpt AudioGRAM_CAVMAE/cav-mae/pretrained_models/cavmae_vgg.pth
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
from mmaudio.model.networks import MMAudio, get_my_mmaudio
from mmaudio.model.utils.features_utils import FeaturesUtils

from AudioGRAM_Flow_CAVMAE.gram_guidance import FlowGRAMGuidanceCAVMAE
from AudioGRAM_Flow_CAVMAE.sampler import FlowGuidedSamplerCAVMAE

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def parse_args():
    p = argparse.ArgumentParser(description="AudioGRAM_Flow_CAVMAE ablation")
    p.add_argument("--video",       required=True)
    p.add_argument("--modes",       nargs="+",
                   default=["off", "cfg", "cosine", "gram", "signed_gram"])
    p.add_argument("--samples",     type=int, default=2)
    p.add_argument("--steps",       type=int, default=25)
    p.add_argument("--cfg_strength",type=float, default=4.5)
    p.add_argument("--gram_eta",    type=float, default=0.05)
    p.add_argument("--gram_warmup", type=int,   default=5)
    p.add_argument("--duration",    type=float, default=8.0)
    p.add_argument("--variant",     default="large_44k_v2",
                   choices=list(all_model_cfg.keys()))
    p.add_argument("--out_dir",     default="./ablation_results_flow_cavmae")
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--cavmae_ckpt",
                   default="./AudioGRAM_CAVMAE/cav-mae/pretrained_models/cavmae_vgg.pth")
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


def load_cavmae(ckpt_path: str, device: torch.device):
    """Load CAV-MAE-Scale+ model for guidance."""
    import models as cavmae_models
    model = cavmae_models.CAVMAE(audio_length=1024, modality_specific_depth=11)
    state = torch.load(ckpt_path, map_location="cpu")
    if "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=False)
    model = model.to(device).eval()
    return model


def extract_cavmae_video_embedding(cavmae_model, video_path: str, device, fps: int = 4):
    """Extract video embedding from CAV-MAE vision encoder (same as AudioGRAM_CAVMAE)."""
    from AudioGRAM_CAVMAE.cavmae_video import CAVMAEVideoEncoder
    encoder = CAVMAEVideoEncoder(cavmae_model, fps=fps, device=device)
    feats = encoder.extract(video_path)   # (T, 512) numpy
    ev = F.normalize(
        torch.from_numpy(feats).mean(dim=0).to(device).float(), dim=0
    )
    return ev


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype  = torch.bfloat16

    video_path = Path(args.video).resolve()
    video_stem = video_path.stem
    out_dir    = Path(args.out_dir) / video_stem
    out_dir.mkdir(parents=True, exist_ok=True)

    _CAVMAE_MODES = {"cosine", "gram", "signed_gram"}
    need_cavmae   = any(m in args.modes for m in _CAVMAE_MODES)

    # ── 1. MMAudio ────────────────────────────────────────────────────────────
    log.info("Loading MMAudio (%s)…", args.variant)
    net, feature_utils, model_cfg = load_mmaudio(args.variant, device, dtype)
    seq_cfg = model_cfg.seq_cfg

    # ── 2. CAV-MAE ────────────────────────────────────────────────────────────
    cavmae_model = None
    ev = None
    if need_cavmae:
        log.info("Loading CAV-MAE from %s…", args.cavmae_ckpt)
        cavmae_model = load_cavmae(args.cavmae_ckpt, device)
        ev = extract_cavmae_video_embedding(cavmae_model, str(video_path), device)
        log.info("CAV-MAE video embedding: shape=%s  norm=%.4f", ev.shape, ev.norm())

    # ── 3. Build sampler ──────────────────────────────────────────────────────
    gram_guidance = FlowGRAMGuidanceCAVMAE(
        feature_utils=feature_utils,
        cavmae_model=cavmae_model,
        device=device,
    ) if need_cavmae else None

    sampler = FlowGuidedSamplerCAVMAE(
        net=net, feature_utils=feature_utils,
        gram_guidance=gram_guidance, device=device,
        num_steps=args.steps, cfg_strength=args.cfg_strength,
        gram_eta=args.gram_eta, gram_warmup=args.gram_warmup,
    )

    # ── 4. MMAudio video conditioning ─────────────────────────────────────────
    orig = os.getcwd()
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
    log.info("video=%s  modes=%s  samples=%d  steps=%d",
             video_stem, args.modes, args.samples, args.steps)

    for mode in args.modes:
        mode_dir = out_dir / mode
        mode_dir.mkdir(parents=True, exist_ok=True)

        for s in range(args.samples):
            rng.manual_seed(args.seed + s)
            x0 = torch.randn(1, net.latent_seq_len, net.latent_dim,
                             device=device, dtype=dtype, generator=rng)

            x1 = sampler.sample(
                x0, preprocessed_conditions, empty_conditions,
                ev=ev if mode in _CAVMAE_MODES else None,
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
