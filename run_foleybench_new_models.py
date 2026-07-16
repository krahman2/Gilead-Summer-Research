# -*- coding: utf-8 -*-
"""
run_foleybench_new_models.py
============================
Run the THREE NEW AudioGRAM models on all FoleyBench clips and save
audio to foleybench_eval/generated/<clip_id>/<mode>/sample_N.wav

New modes added:
  signed_gram_contrastive  - AudioGRAM_Flow_Contrastive (CAVP + repulsion)
  cavmae_contrastive       - AudioGRAM_Flow_CAVMAE_Contrastive (CAV-MAE + repulsion)
  multimodal               - AudioGRAM_Flow_CLAP (CAVP Gram + CLAP text)

Existing modes (off, cosine, signed_gram) are SKIPPED -- reuse prior results.

Usage
-----
python run_foleybench_new_models.py ^
    --foleybench_dir ./foleybench_test ^
    --out_dir        ./foleybench_eval ^
    --models         signed_gram_contrastive cavmae_contrastive multimodal ^
    --samples        3 ^
    --max_videos     50
"""
from __future__ import annotations
import argparse
import csv
import logging
import os
import sys
import torch
import torch.nn.functional as F
import torchaudio
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Diff-Foley" / "inference"))
sys.path.insert(0, str(_ROOT / "Diff-Foley"))
sys.path.insert(0, str(_ROOT / "MMAudio"))
sys.path.insert(0, str(_ROOT / "AudioGRAM_CAVMAE" / "cav-mae" / "src"))

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--foleybench_dir", default="./foleybench_test")
    p.add_argument("--out_dir",        default="./foleybench_eval")
    p.add_argument("--models",  nargs="+",
                   default=["signed_gram_contrastive", "cavmae_contrastive", "multimodal"])
    p.add_argument("--samples",        type=int,   default=3)
    p.add_argument("--steps",          type=int,   default=25,
                   help="Diffusion steps. Use 10 for cavmae_contrastive (slow backprop)")
    p.add_argument("--gram_warmup",    type=int,   default=5)
    p.add_argument("--gram_eta",       type=float, default=0.2)
    p.add_argument("--cfg_strength",   type=float, default=4.5)
    p.add_argument("--duration",       type=float, default=8.0)
    p.add_argument("--max_videos",     type=int,   default=None)
    p.add_argument("--variant",        default="large_44k_v2")
    p.add_argument("--cavp_config",    default="config/Stage1_CAVP.yaml")
    p.add_argument("--cavp_ckpt",      default="diff_foley_ckpt/cavp_epoch66.ckpt")
    p.add_argument("--cavmae_ckpt",
                   default="./AudioGRAM_Flow_CAVMAE/cavmae_vgg.pth")
    p.add_argument("--contrastive_lambda", type=float, default=0.5)
    p.add_argument("--text_weight",    type=float, default=0.5)
    p.add_argument("--visual_weight",  type=float, default=1.0)
    p.add_argument("--clap_model",     default="laion/larger_clap_general")
    p.add_argument("--seed",           type=int,   default=42)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Load all models once
# ---------------------------------------------------------------------------

def load_mmaudio(variant, device, dtype):
    from mmaudio.eval_utils import all_model_cfg, ModelConfig
    from mmaudio.model.networks import get_my_mmaudio
    from mmaudio.model.utils.features_utils import FeaturesUtils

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


def load_cavp(args, device):
    from demo_util import Extract_CAVP_Features
    orig = os.getcwd()
    os.chdir(_ROOT / "Diff-Foley" / "inference")
    extractor = Extract_CAVP_Features(
        fps=4, batch_size=40, device=device,
        config_path=args.cavp_config, ckpt_path=args.cavp_ckpt,
    )
    os.chdir(orig)
    return extractor


def load_cavmae(ckpt_path: str, device):
    import models as cavmae_models
    model = cavmae_models.CAVMAEFT(
        label_dim=309, img_size=224, audio_length=1024, patch_size=16,
        in_chans=3, embed_dim=768, modality_specific_depth=11, num_heads=12,
        norm_layer=torch.nn.LayerNorm, norm_pix_loss=False, tr_pos=True,
    )
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=False)
    return model.to(device).eval()


def load_clap(model_name: str, device):
    import os as _os
    _os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import ClapModel, ClapProcessor
    log.info("Loading CLAP model...")
    proc  = ClapProcessor.from_pretrained(model_name)
    model = ClapModel.from_pretrained(model_name).to(device).eval()
    return model, proc


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------

def _resolve(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (_ROOT / path).resolve()


def cavp_embed_video(extractor, video_path, duration, tmp_dir, device):
    video_path = _resolve(video_path)
    tmp_dir = _resolve(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    orig = os.getcwd()
    os.chdir(_ROOT / "Diff-Foley" / "inference")
    feats, _ = extractor(str(video_path), start_second=0,
                         truncate_second=duration, tmp_path=str(tmp_dir))
    os.chdir(orig)
    return F.normalize(torch.from_numpy(feats).mean(0).to(device).float(), dim=0)


def cavmae_embed_video(cavmae_model, video_path, duration, device):
    import cv2, numpy as np
    cap   = cv2.VideoCapture(str(video_path))
    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(fps * duration)
    step  = max(1, total // 16)
    frames, fi = [], 0
    while len(frames) < 16:
        ret, f = cap.read()
        if not ret: break
        if fi % step == 0:
            f = cv2.resize(f, (224, 224))
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        fi += 1
    cap.release()
    if not frames:
        return F.normalize(torch.randn(768, device=device), dim=0)

    arr = np.stack(frames).astype(np.float32) / 255.0
    t   = torch.from_numpy(arr).permute(0, 3, 1, 2)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    t = ((t - mean) / std).to(device)

    with torch.no_grad():
        feats = []
        for i in range(t.shape[0]):
            v = t[i].unsqueeze(0)
            v = cavmae_model.patch_embed_v(v)
            v = v + cavmae_model.pos_embed_v + cavmae_model.modality_v
            for blk in cavmae_model.blocks_v: v = blk(v)
            for blk in cavmae_model.blocks_u: v = blk(v, "v")
            v = cavmae_model.norm_v(v)
            feats.append(v.mean(dim=1))
        feat = torch.cat(feats).mean(0)
    return F.normalize(feat, dim=0)


def clap_embed_text(clap_model, proc, text: str, device):
    from transformers import ClapProcessor
    with torch.no_grad():
        inp = proc(text=[text], return_tensors="pt", padding=True).to(device)
        et  = clap_model.get_text_features(**inp)
        return F.normalize(et.squeeze(0), dim=0)


# ---------------------------------------------------------------------------
# Samplers (imported from each module)
# ---------------------------------------------------------------------------

def run_sample(net, feature_utils, model_cfg, sampler, video_path,
               duration, device, dtype, args,
               ev=None, ev_neg=None, et=None, mode="off"):
    from mmaudio.eval_utils import load_video
    orig = os.getcwd()
    os.chdir(_ROOT / "MMAudio")
    video_info = load_video(video_path, duration)
    os.chdir(orig)

    seq_cfg = model_cfg.seq_cfg
    seq_cfg.duration = video_info.duration_sec
    net.update_seq_lengths(seq_cfg.latent_seq_len, seq_cfg.clip_seq_len,
                           seq_cfg.sync_seq_len)

    clip_frames = video_info.clip_frames.unsqueeze(0).to(device, dtype)
    sync_frames = video_info.sync_frames.unsqueeze(0).to(device, dtype)
    clip_features = feature_utils.encode_video_with_clip(clip_frames, batch_size=40).clone()
    sync_features = feature_utils.encode_video_with_sync(sync_frames, batch_size=40).clone()
    text_features  = net.get_empty_string_sequence(1)
    neg_text_feat  = net.get_empty_string_sequence(1)
    pre_conds = net.preprocess_conditions(clip_features, sync_features, text_features)
    empty_conds = net.get_empty_conditions(1, negative_text_features=neg_text_feat)

    rng = torch.Generator(device=device)
    wavs = []
    for s in range(args.samples):
        rng.manual_seed(args.seed + s)
        x0 = torch.randn(1, net.latent_seq_len, net.latent_dim,
                         device=device, dtype=dtype, generator=rng)
        # Each sampler has different signature
        try:
            if et is not None and ev is not None:
                x1 = sampler.sample(x0, pre_conds, empty_conds, ev=ev, et=et, mode=mode)
            elif ev_neg is not None and ev is not None:
                x1 = sampler.sample(x0, pre_conds, empty_conds,
                                    ev_pos=ev, ev_neg=ev_neg, mode=mode)
            elif ev is not None:
                x1 = sampler.sample(x0, pre_conds, empty_conds, ev=ev, mode=mode)
            else:
                x1 = sampler.sample(x0, pre_conds, empty_conds, ev=None, mode=mode)
        except TypeError:
            # Fallback: try positional
            x1 = sampler.sample(x0, pre_conds, empty_conds, None, mode=mode)

        x1_unnorm = net.unnormalize(x1)
        spec      = feature_utils.decode(x1_unnorm)
        audio     = feature_utils.vocode(spec).float().cpu().reshape(-1).unsqueeze(0)
        wavs.append((audio, seq_cfg.sampling_rate))
    return wavs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype  = torch.bfloat16

    fb_dir   = _resolve(args.foleybench_dir)
    out_dir  = _resolve(args.out_dir)
    vid_dir  = fb_dir / "videos"
    cap_csv  = fb_dir / "captions.csv"

    # Read captions
    captions: dict[str, str] = {}
    with open(cap_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            clip_id = str(row.get("id", row.get("clip_id", ""))).strip()
            caption = str(row.get("caption", "")).strip()
            if clip_id:
                captions[clip_id] = caption

    # Collect video files
    videos = sorted(vid_dir.glob("*.mp4"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0)
    if args.max_videos:
        videos = videos[:args.max_videos]
    log.info("Found %d videos. Running models: %s", len(videos), args.models)

    # ?? 1. MMAudio ?????????????????????????????????????????????????????????????
    log.info("Loading MMAudio...")
    net, feature_utils, model_cfg = load_mmaudio(args.variant, device, dtype)

    # ?? 2. Model-specific setups ???????????????????????????????????????????????
    do_contrastive   = "signed_gram_contrastive" in args.models
    do_cavmae        = "cavmae_contrastive"       in args.models
    do_clap          = "multimodal"               in args.models

    cavp_extractor   = None
    cavmae_model     = None
    clap_model       = None
    clap_proc        = None

    if do_contrastive or do_clap:
        log.info("Loading CAVP extractor...")
        cavp_extractor = load_cavp(args, device)

    if do_cavmae:
        ckpt = Path(args.cavmae_ckpt)
        if not ckpt.exists():
            log.error("CAV-MAE checkpoint not found: %s  -- run download_cavmae.py", ckpt)
            sys.exit(1)
        log.info("Loading CAV-MAE...")
        cavmae_model = load_cavmae(str(ckpt), device)

    if do_clap:
        log.info("Loading CLAP...")
        clap_model, clap_proc = load_clap(args.clap_model, device)

    # ?? 3. Build sampler objects ???????????????????????????????????????????????
    contrastive_sampler  = None
    cavmae_sampler       = None
    clap_sampler         = None

    if do_contrastive:
        from AudioGRAM_Flow_Contrastive.gram_guidance import ContrastiveFlowGRAMGuidance
        from AudioGRAM_Flow_Contrastive.sampler import ContrastiveFlowSampler
        guidance = ContrastiveFlowGRAMGuidance(
            feature_utils=feature_utils,
            cavp_model=cavp_extractor.stage1_model if cavp_extractor else None,
            device=device,
            contrastive_lambda=args.contrastive_lambda,
        )
        contrastive_sampler = ContrastiveFlowSampler(
            net=net, feature_utils=feature_utils, gram_guidance=guidance,
            device=device, num_steps=args.steps, cfg_strength=args.cfg_strength,
            gram_eta=args.gram_eta,
        )

    if do_cavmae:
        from AudioGRAM_Flow_CAVMAE_Contrastive.gram_guidance import ContrastiveFlowGRAMCAVMAE
        from AudioGRAM_Flow_CAVMAE_Contrastive.sampler import ContrastiveFlowSamplerCAVMAE
        guidance = ContrastiveFlowGRAMCAVMAE(
            feature_utils=feature_utils, cavmae_model=cavmae_model,
            device=device, contrastive_lambda=args.contrastive_lambda,
        )
        cavmae_sampler = ContrastiveFlowSamplerCAVMAE(
            net=net, feature_utils=feature_utils, gram_guidance=guidance,
            device=device, num_steps=args.steps, cfg_strength=args.cfg_strength,
            gram_eta=args.gram_eta,
        )

    if do_clap:
        from AudioGRAM_Flow_CLAP.gram_guidance import TextGuidedFlowGRAM
        from AudioGRAM_Flow_CLAP.sampler import TextGuidedFlowSampler
        guidance = TextGuidedFlowGRAM(
            feature_utils=feature_utils,
            cavp_model=cavp_extractor.stage1_model if cavp_extractor else None,
            clap_model=clap_model, device=device,
            visual_weight=args.visual_weight,
            text_weight=args.text_weight,
        )
        clap_sampler = TextGuidedFlowSampler(
            net=net, feature_utils=feature_utils, gram_guidance=guidance,
            device=device, num_steps=args.steps, cfg_strength=args.cfg_strength,
            gram_eta=args.gram_eta,
        )

    # ?? 4. Per-video inference ?????????????????????????????????????????????????
    for vi, vid_path in enumerate(videos):
        clip_id = vid_path.stem
        caption = captions.get(clip_id, "audio matching the video content")
        log.info("[%d/%d] clip=%s  caption=%r", vi+1, len(videos), clip_id, caption[:60])

        tmp_dir = out_dir / "generated" / clip_id / "_temp_new"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        # Embeddings (lazy per video)
        ev_cavp    = None
        ev_cavmae  = None
        ev_neg     = None   # random unit vector for contrastive repulsion
        et_clap    = None

        if do_contrastive or do_clap:
            try:
                ev_cavp = cavp_embed_video(
                    cavp_extractor, vid_path, args.duration, tmp_dir, device
                )
                ev_neg = F.normalize(torch.randn_like(ev_cavp), dim=0)
            except Exception as e:
                log.warning("CAVP embed failed for %s: %s", clip_id, e)

        if do_cavmae:
            try:
                ev_cavmae = cavmae_embed_video(cavmae_model, vid_path, args.duration, device)
                ev_neg_cm = F.normalize(torch.randn_like(ev_cavmae), dim=0)
            except Exception as e:
                log.warning("CAV-MAE embed failed for %s: %s", clip_id, e)
                ev_neg_cm = None

        if do_clap:
            try:
                et_clap = clap_embed_text(clap_model, clap_proc, caption, device)
            except Exception as e:
                log.warning("CLAP text embed failed: %s", e)

        # ?? Run each new model ???????????????????????????????????????????????
        # signed_gram_contrastive
        if do_contrastive and ev_cavp is not None and contrastive_sampler is not None:
            mode_dir = out_dir / "generated" / clip_id / "signed_gram_contrastive"
            if mode_dir.exists() and len(list(mode_dir.glob("*.wav"))) >= args.samples:
                log.info("  [skip] signed_gram_contrastive already done")
            else:
                mode_dir.mkdir(parents=True, exist_ok=True)
                try:
                    wavs = run_sample(
                        net, feature_utils, model_cfg, contrastive_sampler,
                        vid_path, args.duration, device, dtype, args,
                        ev=ev_cavp, ev_neg=ev_neg,
                        mode="signed_gram_contrastive",
                    )
                    for s, (audio, sr) in enumerate(wavs):
                        torchaudio.save(str(mode_dir / f"sample_{s}.wav"), audio, sr)
                    log.info("  signed_gram_contrastive: %d samples saved", len(wavs))
                except Exception as e:
                    log.error("  signed_gram_contrastive FAILED: %s", e)

        # cavmae_contrastive
        if do_cavmae and ev_cavmae is not None and cavmae_sampler is not None:
            mode_dir = out_dir / "generated" / clip_id / "cavmae_contrastive"
            if mode_dir.exists() and len(list(mode_dir.glob("*.wav"))) >= args.samples:
                log.info("  [skip] cavmae_contrastive already done")
            else:
                mode_dir.mkdir(parents=True, exist_ok=True)
                try:
                    wavs = run_sample(
                        net, feature_utils, model_cfg, cavmae_sampler,
                        vid_path, args.duration, device, dtype, args,
                        ev=ev_cavmae, ev_neg=ev_neg_cm,
                        mode="contrastive",
                    )
                    for s, (audio, sr) in enumerate(wavs):
                        torchaudio.save(str(mode_dir / f"sample_{s}.wav"), audio, sr)
                    log.info("  cavmae_contrastive: %d samples saved", len(wavs))
                except Exception as e:
                    log.error("  cavmae_contrastive FAILED: %s", e)

        # multimodal (CLAP)
        if do_clap and ev_cavp is not None and et_clap is not None and clap_sampler is not None:
            mode_dir = out_dir / "generated" / clip_id / "multimodal"
            if mode_dir.exists() and len(list(mode_dir.glob("*.wav"))) >= args.samples:
                log.info("  [skip] multimodal already done")
            else:
                mode_dir.mkdir(parents=True, exist_ok=True)
                try:
                    wavs = run_sample(
                        net, feature_utils, model_cfg, clap_sampler,
                        vid_path, args.duration, device, dtype, args,
                        ev=ev_cavp, et=et_clap,
                        mode="multimodal",
                    )
                    for s, (audio, sr) in enumerate(wavs):
                        torchaudio.save(str(mode_dir / f"sample_{s}.wav"), audio, sr)
                    log.info("  multimodal: %d samples saved", len(wavs))
                except Exception as e:
                    log.error("  multimodal FAILED: %s", e)

    log.info("Generation done.  Outputs: %s/generated/", out_dir)
    log.info("Run score_all_models.py next to compute CAVP + CLAP metrics.")


if __name__ == "__main__":
    main()
