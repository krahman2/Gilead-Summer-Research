# -*- coding: utf-8 -*-
"""
train.py — Fine-tune MMAudio flow with AudioGRAM alignment losses.

Usage
-----
python AudioGRAM_Training/train.py --config AudioGRAM_Training/configs/train_flow_audiogram.yaml
python AudioGRAM_Training/train.py --config AudioGRAM_Training/configs/train_flow_audiogram.yaml --max_train_samples 2 --num_epochs 1
"""
from __future__ import annotations
import argparse
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Diff-Foley" / "inference"))
sys.path.insert(0, str(_ROOT / "Diff-Foley"))
sys.path.insert(0, str(_ROOT / "MMAudio"))
sys.path.insert(0, str(_ROOT / "research_baselines"))

from mmaudio.eval_utils import all_model_cfg, load_video, ModelConfig
from mmaudio.model.flow_matching import FlowMatching
from mmaudio.model.networks import get_my_mmaudio
from mmaudio.model.utils.features_utils import FeaturesUtils
from mmaudio.model.utils.sample_utils import log_normal_sample

from demo_util import Extract_CAVP_Features
from AudioGRAM_Training.data.foleybench_dataset import FoleyBenchTrainDataset
from AudioGRAM_Training.losses.representation_alignment import representation_alignment_loss
from AudioGRAM_Training.losses.contrastive_av import contrastive_av_loss

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_mmaudio(variant: str, device, dtype):
    model_cfg: ModelConfig = all_model_cfg[variant]
    model_cfg.download_if_needed()
    orig = os.getcwd()
    os.chdir(_ROOT / "MMAudio")
    net = get_my_mmaudio(model_cfg.model_name).to(device, dtype)
    net.load_weights(torch.load(str(model_cfg.model_path), map_location=device, weights_only=True))
    feature_utils = FeaturesUtils(
        tod_vae_ckpt=str(model_cfg.vae_path),
        synchformer_ckpt=str(model_cfg.synchformer_ckpt),
        enable_conditions=True,
        mode=model_cfg.mode,
        bigvgan_vocoder_ckpt=str(model_cfg.bigvgan_16k_path) if model_cfg.bigvgan_16k_path else None,
        need_vae_encoder=True,
    ).to(device, dtype)
    os.chdir(orig)
    return net, feature_utils, model_cfg


def build_sample_cache(cfg, dataset, net, feature_utils, cavp_extractor, device, dtype):
    """Pre-encode all training samples (slow once, fast training loops)."""
    cache = []
    tmp = Path(cfg["output_dir"]) / "_cavp_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    orig = os.getcwd()

    for i in tqdm(range(len(dataset)), desc="Caching samples"):
        s = dataset[i]
        os.chdir(_ROOT / "MMAudio")
        video_info = load_video(s["video_path"], cfg["duration_sec"])
        os.chdir(orig)

        clip = video_info.clip_frames.unsqueeze(0).to(device, dtype)
        sync = video_info.sync_frames.unsqueeze(0).to(device, dtype)
        net.update_seq_lengths(
            net.latent_seq_len, video_info.clip_frames.shape[0], video_info.sync_frames.shape[0],
        )
        clip_f = feature_utils.encode_video_with_clip(clip, batch_size=40)
        sync_f = feature_utils.encode_video_with_sync(sync, batch_size=40)
        text_f = feature_utils.encode_text([s["caption"]]).unsqueeze(1)

        if s["wav"] is not None:
            wav = s["wav"].unsqueeze(0).to(device, dtype)
        with torch.no_grad():
            dist = feature_utils.encode_audio(wav)
            a_mean = dist.mean.transpose(1, 2) if dist.mean.dim() == 3 else dist.mean
            a_std = dist.std.transpose(1, 2) if dist.std.dim() == 3 else dist.std
        else:
            a_mean = torch.zeros(1, net.latent_seq_len, net.latent_dim, device=device, dtype=dtype)
            a_std = torch.ones_like(a_mean)

        ev = None
        if cavp_extractor is not None:
            os.chdir(_ROOT / "Diff-Foley" / "inference")
            feats, _ = cavp_extractor(
                s["video_path"], start_second=0, truncate_second=cfg["duration_sec"],
                tmp_path=str(tmp),
            )
            os.chdir(orig)
            ev = F.normalize(torch.from_numpy(feats).mean(dim=0).to(device).float(), dim=0)

        cache.append({
            "clip_id": s["clip_id"],
            "caption": s["caption"],
            "video_path": s["video_path"],
            "clip_f": clip_f, "sync_f": sync_f, "text_f": text_f,
            "a_mean": a_mean, "a_std": a_std, "ev": ev,
        })
    return cache


def embed_cavp_audio(cavp_model, mel: torch.Tensor) -> torch.Tensor:
    if mel.dim() == 4:
        mel = mel.squeeze(1)
    ea = cavp_model.encode_spec(mel, normalize=True)
    if ea.dim() == 3:
        ea = ea.mean(dim=-1)
    return ea


def train_step(cfg, net, fm, feature_utils, cavp_model, clap_bundle, neg_evs,
               sample, device, dtype, rng):
    clip_f = sample["clip_f"]
    sync_f = sample["sync_f"]
    text_f = sample["text_f"]
    a_mean, a_std = sample["a_mean"], sample["a_std"]

    a_randn = torch.empty_like(a_mean).normal_(generator=rng)
    x1 = net.normalize(a_mean + a_std * a_randn)
    t = log_normal_sample(x1, generator=rng, m=0.0, s=1.0)
    x0, x1, xt, (clip_f, sync_f, text_f) = fm.get_x0_xt_c(
        x1, t, Cs=[clip_f, sync_f, text_f], generator=rng,
    )

    if random.random() < 0.1:
        clip_f = net.empty_clip_feat.expand_as(clip_f)
        sync_f = net.empty_sync_feat.expand_as(sync_f)
    if random.random() < 0.1:
        text_f = net.empty_string_feat.expand_as(text_f)

    pred_v = net(xt, clip_f, sync_f, text_f, t)
    flow_loss = fm.loss(pred_v, x0, x1).mean()
    total = cfg["lambda_flow"] * flow_loss
    align_loss = torch.tensor(0.0, device=device)
    contra_loss = torch.tensor(0.0, device=device)
    clap_loss = torch.tensor(0.0, device=device)

    need_aux = (cfg["lambda_align"] + cfg["lambda_contrastive"] + cfg["lambda_clap"]) > 0
    if need_aux and cavp_model is not None:
        t_val = t[0].item()
        x1_hat = (xt + (1.0 - t_val) * pred_v.detach()).float().requires_grad_(True)
        inner_vae = feature_utils.tod.vae
        mel = inner_vae.decode(
            x1_hat.to(next(inner_vae.parameters()).dtype).transpose(1, 2),
        ).float()

        if cfg["lambda_align"] > 0 and sample["ev"] is not None:
            ea = embed_cavp_audio(cavp_model, mel)
            ev = sample["ev"].unsqueeze(0)
            align_loss = representation_alignment_loss(ea, ev=ev)
            total = total + cfg["lambda_align"] * align_loss

        if cfg["lambda_contrastive"] > 0 and sample["ev"] is not None and neg_evs:
            ea = embed_cavp_audio(cavp_model, mel)
            ev_neg = random.choice(neg_evs).unsqueeze(0)
            contra_loss = contrastive_av_loss(ea, sample["ev"].unsqueeze(0), ev_neg,
                                              cfg["contrastive_lambda"])
            total = total + cfg["lambda_contrastive"] * contra_loss

        if cfg["lambda_clap"] > 0 and clap_bundle is not None:
            clap_model, clap_proc = clap_bundle
            from encoders.clap_htsat import embed_audio_mel, embed_text
            ea_clap = embed_audio_mel(clap_model, mel)
            et = embed_text(clap_model, clap_proc, [sample["caption"]], device)
            clap_loss = representation_alignment_loss(ea_clap, et=et, w_av=0.0, w_at=1.0)
            total = total + cfg["lambda_clap"] * clap_loss

    return total, flow_loss, align_loss, contra_loss, clap_loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="AudioGRAM_Training/configs/train_flow_audiogram.yaml")
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--num_epochs", type=int, default=None)
    args = p.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = _ROOT / cfg_path
    cfg = load_config(cfg_path)
    if args.max_train_samples is not None:
        cfg["max_train_samples"] = args.max_train_samples
    if args.num_epochs is not None:
        cfg["num_epochs"] = args.num_epochs

    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, cfg.get("dtype", "bfloat16"))

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading MMAudio (%s)...", cfg["variant"])
    net, feature_utils, _ = load_mmaudio(cfg["variant"], device, dtype)
    net.train()
    fm = FlowMatching(min_sigma=0.0, inference_mode="euler", num_steps=25)

    cavp_extractor = None
    cavp_model = None
    if cfg.get("use_cavp"):
        os.chdir(_ROOT / "Diff-Foley" / "inference")
        cavp_extractor = Extract_CAVP_Features(
            fps=4, batch_size=40, device=device,
            config_path=cfg["cavp_config"], ckpt_path=cfg["cavp_ckpt"],
        )
        cavp_model = cavp_extractor.stage1_model
        os.chdir(_ROOT)

    clap_bundle = None
    if cfg.get("use_clap"):
        from encoders.clap_htsat import load_clap_htsat
        clap_bundle = load_clap_htsat(cfg.get("clap_model", "laion/clap-htsat-fused"), device)

    dataset = FoleyBenchTrainDataset(
        cfg["data_root"], duration_sec=cfg["duration_sec"],
        max_samples=cfg.get("max_train_samples"),
    )
    if len(dataset) == 0:
        log.error("No training samples. Run download_foleybench.py first.")
        sys.exit(1)

    log.info("Pre-encoding %d samples...", len(dataset))
    cache = build_sample_cache(cfg, dataset, net, feature_utils, cavp_extractor, device, dtype)
    neg_evs = [c["ev"] for c in cache if c["ev"] is not None]

    optim = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"],
                              weight_decay=cfg.get("weight_decay", 1e-6))
    rng = torch.Generator(device=device)
    rng.manual_seed(42)

    log.info("Training for %d epochs", cfg["num_epochs"])
    for epoch in range(cfg["num_epochs"]):
        random.shuffle(cache)
        pbar = tqdm(cache, desc=f"epoch {epoch+1}/{cfg['num_epochs']}")
        for sample in pbar:
            optim.zero_grad(set_to_none=True)
            loss, fl, al, cl, cpl = train_step(
                cfg, net, fm, feature_utils, cavp_model, clap_bundle, neg_evs,
                sample, device, dtype, rng,
            )
            loss.backward()
            if cfg.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"])
            optim.step()
            pbar.set_postfix(flow=f"{fl.item():.3f}", align=f"{al.item():.3f}")

        if (epoch + 1) % cfg.get("save_every_epochs", 2) == 0:
            ckpt = out_dir / f"audiogram_flow_epoch{epoch+1}.pth"
            torch.save(net.state_dict(), ckpt)
            log.info("Saved %s", ckpt)

    final = out_dir / "audiogram_flow_final.pth"
    torch.save(net.state_dict(), final)
    log.info("Training complete -> %s", final)


if __name__ == "__main__":
    main()
