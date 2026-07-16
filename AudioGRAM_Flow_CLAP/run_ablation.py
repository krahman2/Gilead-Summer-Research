"""
AudioGRAM_Flow_CLAP - multi-modal text + visual guidance ablation runner.

Modes:
  off         : MMAudio CFG only (baseline)
  visual      : CAVP signed Gram only   (same as AudioGRAM_Flow signed_gram)
  text        : CLAP text cosine only   (NEW: semantic text guidance)
  multimodal  : CAVP Gram + CLAP text   (NOVEL: first combined V2A guidance)

Usage
-----
python AudioGRAM_Flow_CLAP/run_ablation.py \\
    --video       Diff-Foley/inference/demo_videos/gun.mp4 \\
    --text_prompt "sound of a gunshot" \\
    --modes       off visual text multimodal \\
    --samples     2

The CLAP model (~1.3 GB) is downloaded automatically on first use.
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
from mmaudio.model.networks import get_my_mmaudio
from mmaudio.model.utils.features_utils import FeaturesUtils

from demo_util import Extract_CAVP_Features

from AudioGRAM_Flow_CLAP.gram_guidance import TextGuidedFlowGRAM
from AudioGRAM_Flow_CLAP.sampler import TextGuidedFlowSampler

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def parse_args():
    p = argparse.ArgumentParser(description="AudioGRAM_Flow_CLAP multi-modal ablation")
    p.add_argument("--video",        required=True)
    p.add_argument("--text_prompt",  required=True,
                   help="Text description of the expected sound. E.g. 'sound of a gunshot'")
    p.add_argument("--modes",        nargs="+",
                   default=["off", "visual", "text", "multimodal"])
    p.add_argument("--samples",      type=int,   default=2)
    p.add_argument("--steps",        type=int,   default=25)
    p.add_argument("--cfg_strength", type=float, default=4.5)
    p.add_argument("--gram_eta",     type=float, default=0.05)
    p.add_argument("--gram_warmup",  type=int,   default=5)
    p.add_argument("--visual_weight",type=float, default=1.0,
                   help="Weight for CAVP visual Gram term")
    p.add_argument("--text_weight",  type=float, default=0.5,
                   help="Weight for CLAP text cosine term")
    p.add_argument("--duration",     type=float, default=8.0)
    p.add_argument("--variant",      default="large_44k_v2",
                   choices=list(all_model_cfg.keys()))
    p.add_argument("--out_dir",      default="./ablation_results_clap")
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--cavp_config",
                   default="./config/Stage1_CAVP.yaml")
    p.add_argument("--cavp_ckpt",
                   default="./diff_foley_ckpt/cavp_epoch66.ckpt")
    p.add_argument("--clap_model",   default="laion/larger_clap_general",
                   help="HuggingFace CLAP model name")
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


def load_clap(model_name: str, device):
    """Load LAION CLAP model and processor from HuggingFace."""
    from transformers import ClapModel, ClapProcessor
    log.info("Loading CLAP model: %s...", model_name)
    processor = ClapProcessor.from_pretrained(model_name)
    model     = ClapModel.from_pretrained(model_name).to(device).eval()
    return model, processor


def get_text_embedding(clap_model, processor, text: str, device) -> torch.Tensor:
    """Get frozen CLAP text embedding (512,)."""
    with torch.no_grad():
        inputs = processor(text=[text], return_tensors="pt", padding=True).to(device)
        et = clap_model.get_text_features(**inputs)
        return F.normalize(et.squeeze(0), dim=0)


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype  = torch.bfloat16

    video_path = Path(args.video).resolve()
    video_stem = video_path.stem
    out_dir    = Path(args.out_dir) / video_stem
    tmp_dir    = Path(args.out_dir) / "_temp"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    _NEED_VISUAL = {"visual", "multimodal"}
    _NEED_TEXT   = {"text", "multimodal"}
    need_visual  = any(m in _NEED_VISUAL for m in args.modes)
    need_text    = any(m in _NEED_TEXT   for m in args.modes)

    # ?? 1. MMAudio ????????????????????????????????????????????????????????????
    log.info("Loading MMAudio (%s)...", args.variant)
    net, feature_utils, model_cfg = load_mmaudio(args.variant, device, dtype)
    seq_cfg = model_cfg.seq_cfg

    # ?? 2. CAVP video embedding ???????????????????????????????????????????????
    ev = None
    cavp_model = None

    orig = os.getcwd()
    os.chdir(_ROOT / "Diff-Foley" / "inference")
    extract_cavp = Extract_CAVP_Features(
        fps=4, batch_size=40, device=device,
        config_path=args.cavp_config, ckpt_path=args.cavp_ckpt,
    )
    if need_visual:
        feats, _ = extract_cavp(str(video_path), start_second=0,
                                  truncate_second=args.duration,
                                  tmp_path=str(tmp_dir))
        ev = F.normalize(torch.from_numpy(feats).mean(0).to(device).float(), dim=0)
        log.info("CAVP ev: %s  norm=%.4f", ev.shape, ev.norm())
        cavp_model = extract_cavp.stage1_model
    os.chdir(orig)

    # ?? 3. CLAP text embedding ????????????????????????????????????????????????
    et = None
    clap_model = None

    if need_text:
        clap_model, clap_proc = load_clap(args.clap_model, device)
        et = get_text_embedding(clap_model, clap_proc, args.text_prompt, device)
        log.info("CLAP et: %s  prompt=%r", et.shape, args.text_prompt)

    # ?? 4. Build guidance + sampler ???????????????????????????????????????????
    gram_guidance = TextGuidedFlowGRAM(
        feature_utils=feature_utils,
        cavp_model=cavp_model,
        clap_model=clap_model,
        device=device,
        visual_weight=args.visual_weight,
        text_weight=args.text_weight,
    ) if (cavp_model or clap_model) else None

    sampler = TextGuidedFlowSampler(
        net=net, feature_utils=feature_utils,
        gram_guidance=gram_guidance, device=device,
        num_steps=args.steps, cfg_strength=args.cfg_strength,
        gram_eta=args.gram_eta, gram_warmup=args.gram_warmup,
    )

    # ?? 5. MMAudio video conditioning ?????????????????????????????????????????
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

    # ?? 6. Run modes ??????????????????????????????????????????????????????????
    log.info("video=%s  prompt=%r  modes=%s  vis_w=%.2f  txt_w=%.2f",
             video_stem, args.text_prompt, args.modes,
             args.visual_weight, args.text_weight)

    for mode in args.modes:
        mode_dir = out_dir / mode
        mode_dir.mkdir(parents=True, exist_ok=True)

        for s in range(args.samples):
            rng.manual_seed(args.seed + s)
            x0 = torch.randn(1, net.latent_seq_len, net.latent_dim,
                             device=device, dtype=dtype, generator=rng)

            x1 = sampler.sample(
                x0, preprocessed_conditions, empty_conditions,
                ev=ev,
                et=et,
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
