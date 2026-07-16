"""
AudioGRAM_CAVMAE — ablation runner.

What this does differently from AudioGRAM/run_ablation.py
----------------------------------------------------------
  1. LDM conditioning (cond, raw_video_feat) still comes from CAVP —
     these are needed for the LDM's UNet (trained on CAVP features).
  2. Guidance target embedding (ev) comes from CAV-MAE's video encoder —
     different 512-d space, better AV alignment quality.
  3. Guidance audio embedding (ea) comes from CAV-MAE's audio encoder.
  4. Modes are simplified: off / cfg / cosine / gram / signed_gram.
     (No cg/double — those need the trained Alignment Classifier which
     operates in CAVP space.  Add them back if you want a direct comparison.)

Usage (from Diff-Foley/inference/):
    python ../../AudioGRAM_CAVMAE/run_ablation.py \\
        --video   ./demo_videos/gun.mp4 \\
        --modes   off cfg cosine signed_gram \\
        --samples 2 \\
        --out_dir ./ablation_results_cavmae
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

# ── Path setup ────────────────────────────────────────────────────────────────
_HERE  = os.path.dirname(os.path.abspath(__file__))
_REPO  = os.path.abspath(os.path.join(_HERE, "..", "Diff-Foley"))
_INFER = os.path.join(_REPO, "inference")

for _p in [_REPO, _INFER, os.path.dirname(_HERE)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from demo_util import Extract_CAVP_Features, inverse_op
from diff_foley.util import instantiate_from_config
from AudioGRAM_CAVMAE.sampler import AblationSamplerCAVMAE, VALID_MODES
from AudioGRAM_CAVMAE.cavmae_video import CAVMAEVideoEncoder


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_model(config_path: str, ckpt_path: str, label: str):
    print(f"Loading {label} from {ckpt_path}")
    cfg   = OmegaConf.load(config_path)
    model = instantiate_from_config(cfg.model)
    state = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    model.load_state_dict(state, strict=False)
    return model.cuda().eval()


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="AudioGRAM_CAVMAE: DDIM + CAV-MAE guidance ablation"
    )
    p.add_argument("--video",   required=True)
    p.add_argument("--modes",   nargs="+", default=list(VALID_MODES),
                   choices=list(VALID_MODES))
    p.add_argument("--samples", type=int,   default=2)
    p.add_argument("--steps",   type=int,   default=50)
    p.add_argument("--out_dir", default="./ablation_results_cavmae")
    p.add_argument("--seed",    type=int,   default=42)

    # Guidance hyperparams
    p.add_argument("--cfg_scale",    type=float, default=4.5)
    p.add_argument("--gram_eta",     type=float, default=0.1)
    p.add_argument("--gram_warmup",  type=float, default=0.3)
    p.add_argument("--gram_lam",     type=float, default=1.0)
    p.add_argument("--grad_clip",    type=float, default=1.0)

    p.add_argument("--use_x0",        action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--adaptive_eta",  action=argparse.BooleanOptionalAction, default=True)

    # Checkpoint paths
    p.add_argument("--cavp_config",  default="./config/Stage1_CAVP.yaml")
    p.add_argument("--cavp_ckpt",    default="./diff_foley_ckpt/cavp_epoch66.ckpt")
    p.add_argument("--ldm_config",   default="./config/Stage2_LDM.yaml")
    p.add_argument("--ldm_ckpt",     default="./diff_foley_ckpt/ldm_epoch240.ckpt")
    p.add_argument("--cavmae_ckpt",  default="./diff_foley_ckpt/cavmae_vgg.pth")
    p.add_argument("--cavmae_src",   default="../cav-mae/src")

    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args   = parse_args()
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required.")

    # ── 1. Extract CAVP features (for LDM conditioning) ──────────────────────
    print("\n[1/4] Extracting CAVP conditioning features...")
    extract_cavp = Extract_CAVP_Features(
        fps=4, batch_size=40, device=device,
        config_path=args.cavp_config, ckpt_path=args.cavp_ckpt,
    )
    tmp_dir = os.path.join(args.out_dir, "_temp")
    os.makedirs(tmp_dir, exist_ok=True)
    cavp_feats, _ = extract_cavp(
        args.video, start_second=0, truncate_second=8.2, tmp_path=tmp_dir,
    )   # cavp_feats: numpy (T, 512)

    # ── 2. Extract CAV-MAE video features (for guidance ev) ──────────────────
    print("\n[2/4] Extracting CAV-MAE video features (for guidance)...")
    cavmae_encoder = CAVMAEVideoEncoder(
        ckpt_path=args.cavmae_ckpt,
        cavmae_src=args.cavmae_src,
        device=device,
        fps=4,
    )
    cavmae_feats = cavmae_encoder.extract(args.video)   # (T, 512) numpy — CAV-MAE space

    # ── 3. Load LDM ───────────────────────────────────────────────────────────
    print("\n[3/4] Loading LDM...")
    ldm = load_model(args.ldm_config, args.ldm_ckpt, "LDM")

    # ── 4. Build sampler ──────────────────────────────────────────────────────
    sampler = AblationSamplerCAVMAE(
        ldm=ldm,
        device=device,
        ddim_steps=args.steps,
        cfg_scale=args.cfg_scale,
        gram_eta=args.gram_eta,
        gram_warmup=args.gram_warmup,
        gram_lam=args.gram_lam,
        gram_grad_clip=args.grad_clip,
        use_x0_estimate=args.use_x0,
        adaptive_eta=args.adaptive_eta,
        cavmae_ckpt=args.cavmae_ckpt,
        cavmae_src=args.cavmae_src,
    )

    print(f"\n[4/4] Sampling — video: {args.video}")
    print(f"  modes={args.modes}  samples={args.samples}  steps={args.steps}")

    video_name = os.path.splitext(os.path.basename(args.video))[0]
    save_dir   = os.path.join(args.out_dir, video_name)
    os.makedirs(save_dir, exist_ok=True)

    # Window parameters (matching Diff-Foley's 32-frame, 4fps setup)
    WINDOW   = 32
    B        = 1
    T_CAVP   = cavp_feats.shape[0]
    n_wins   = max(1, (T_CAVP + WINDOW // 2) // WINDOW)

    for mode in args.modes:
        for s in range(args.samples):
            seed = args.seed + s

            # Per-window generation loop (same as AudioGRAM)
            audio_chunks = []
            for w in range(n_wins):
                t0 = w * WINDOW
                t1 = min(t0 + WINDOW, T_CAVP)

                # CAVP conditioning for this window (LDM input)
                win_cavp = cavp_feats[t0:t1]
                if win_cavp.shape[0] < WINDOW:
                    pad  = np.zeros((WINDOW - win_cavp.shape[0], 512), dtype=np.float32)
                    win_cavp = np.concatenate([win_cavp, pad], axis=0)

                raw_feat = torch.from_numpy(win_cavp).unsqueeze(0).to(device)  # (1,32,512)
                cond     = ldm.get_learned_conditioning(raw_feat.float())        # (1,32,768)
                uncond   = torch.zeros_like(cond)

                # CAV-MAE ev for this window (guidance input — different space)
                win_cavmae = cavmae_feats[t0:t1]
                ev_window  = torch.from_numpy(win_cavmae).mean(0)               # (512,)

                z = sampler.sample(
                    mode=mode,
                    cond=cond,
                    uncond=uncond,
                    latent_shape=(B, 4, 16, 64),
                    ev=ev_window if mode in {"cosine", "gram", "signed_gram"} else None,
                    seed=seed + w * 100,
                )

                mel_hat = ldm.decode_first_stage(z)   # (B, 1, 128, 512)
                wav     = inverse_op(mel_hat[0, 0].cpu().float().numpy())
                audio_chunks.append(wav)

            audio = np.concatenate(audio_chunks)
            out_path = os.path.join(save_dir, f"{mode}_s{s}.wav")
            sf.write(out_path, audio, 22050)
            print(f"  Saved: {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
