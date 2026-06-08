"""Run Diff-Foley baseline inference on a demo video.

Usage (from repo root, with difffoley env active):
    cd inference && python run_gen.py

Optional env vars:
    VIDEO_PATH   default: ./demo_videos/gun.mp4
    SAVE_PATH    default: ./generate_samples/gun
    SAMPLE_NUM   default: 4
"""

from __future__ import annotations

import os
import sys

import numpy as np
import soundfile as sf
import torch
from omegaconf import OmegaConf

# Repo root on path (same as the upstream notebook)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from demo_util import Extract_CAVP_Features, inverse_op
from diff_foley.util import instantiate_from_config


def load_model(config_path: str, ckpt_path: str):
    print(f"Loading model from {ckpt_path}")
    config = OmegaConf.load(config_path)
    model = instantiate_from_config(config.model)
    state = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    model.load_state_dict(state, strict=False)
    model.cuda()
    model.eval()
    return model


def main() -> None:
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Activate a GPU env on the lab machine.")

    video_path = os.environ.get("VIDEO_PATH", "./demo_videos/gun.mp4")
    save_path = os.environ.get("SAVE_PATH", "./generate_samples/gun")
    tmp_path = "./generate_samples/temp_folder"
    sample_num = int(os.environ.get("SAMPLE_NUM", "4"))

    cfg_scale = 4.5
    cg_scale = 50.0
    steps = 25
    sampler = "DPM_Solver"
    use_double_guidance = True
    start_second = 0
    truncate_second = 8.2
    truncate_len = 32

    os.makedirs(save_path, exist_ok=True)

    extract_cavp = Extract_CAVP_Features(
        fps=4,
        batch_size=40,
        device=device,
        config_path="./config/Stage1_CAVP.yaml",
        ckpt_path="./diff_foley_ckpt/cavp_epoch66.ckpt",
    )

    ldm = load_model("./config/Stage2_LDM.yaml", "./diff_foley_ckpt/ldm_epoch240.ckpt")

    classifier = None
    if use_double_guidance:
        classifier = load_model(
            "./config/Double_Guidance_Classifier.yaml",
            "./diff_foley_ckpt/double_guidance_classifier.ckpt",
        )

    print(f"Extracting CAVP features: {video_path}")
    cavp_feats, _ = extract_cavp(
        video_path, start_second, truncate_second, tmp_path=tmp_path
    )

    video_feat = torch.from_numpy(cavp_feats).unsqueeze(0).repeat(sample_num, 1, 1).to(device)
    window_num = video_feat.shape[1] // truncate_len
    if window_num == 0:
        raise RuntimeError(
            f"Video too short for truncate_len={truncate_len}. "
            f"Got {video_feat.shape[1]} CAVP frames."
        )

    audio_list = []
    for i in range(window_num):
        s, e = i * truncate_len, (i + 1) * truncate_len
        embed = ldm.get_learned_conditioning(video_feat[:, s:e])
        uncond = torch.zeros(embed.shape).to(device)

        print(f"Generating window {i + 1}/{window_num} (double guidance={use_double_guidance})")
        if use_double_guidance:
            samples, _ = ldm.sample_log_with_classifier_diff_sampler(
                embed,
                origin_cond=video_feat,
                batch_size=video_feat.shape[0],
                sampler_name=sampler,
                ddim_steps=steps,
                unconditional_guidance_scale=cfg_scale,
                unconditional_conditioning=uncond,
                classifier=classifier,
                classifier_guide_scale=cg_scale,
            )
        else:
            samples, _ = ldm.sample_log_diff_sampler(
                embed,
                batch_size=sample_num,
                sampler_name=sampler,
                ddim_steps=steps,
                unconditional_guidance_scale=cfg_scale,
                unconditional_conditioning=uncond,
            )

        spec = ldm.decode_first_stage(samples)[:, 0, :, :].detach().cpu().numpy()
        audio_list.append([inverse_op(spec[k]) for k in range(spec.shape[0])])

    for i in range(sample_num):
        wav = np.concatenate([audio_list[w][i] for w in range(window_num)], axis=0)
        out = os.path.join(save_path, f"sample_{i}.wav")
        sf.write(out, wav, 16000)
        print(f"wrote: {out}")

    print("done")


if __name__ == "__main__":
    main()
