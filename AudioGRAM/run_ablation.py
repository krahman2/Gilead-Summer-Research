"""
AudioGRAM — ablation runner  (v2).

Usage (from  Diff-Foley/inference/  with the difffoley conda env):

    python ../../AudioGRAM/run_ablation.py \\
        --video   ./demo_videos/gun.mp4 \\
        --modes   off cfg cg double cosine signed_gram double_gram \\
        --samples 4 \\
        --steps   50 \\
        --gram_lam 1.0 \\
        --out_dir  ./ablation_results

v2 improvements
---------------
  --use_x0          (default True)   Decode x̂₀ estimate instead of noisy z_t.
                                     More stable gradients; warmup can be 0.
  --adaptive_eta    (default True)   Linearly decay η_t = η·(1−t/T).
  --per_window_ev   (default True)   Compute ev per 32-frame window rather than
                                     global mean, giving temporally resolved guidance.
  --text_prompt     (optional str)   Add CLAP text-audio loss.
                                     Requires:  pip install transformers
                                     Auto-downloads: laion/larger_clap_general
  --clap_beta       (default 0.5)    Weight on CLAP text-audio loss.
  --use_cavmae      (flag)           Use CAV-MAE instead of CAVP for AV guidance.
                                     Requires checkpoint download (see gram_guidance.py).

Guidance modes
--------------
  off          Unconditional.
  cfg          Classifier-free guidance only.
  cg           Classifier guidance only (trained alignment head).
  double       CFG + CG — Diff-Foley's default.
  cosine       CFG + cosine CAVP alignment  (L = 1−cos)
  gram         CFG + bi-modal volume         (L = √(1−cos²))   [sign-ambiguous]
  signed_gram  CFG + signed GRAM  [recommended]  (L = √(1−cos²)+λ·(1−cos))
  double_gram  double + signed_gram post-step

Data flow per 32-frame window
------------------------------
  cavp_feats     numpy (T, 512)      raw per-frame CAVP video embeddings
  ev_window      tensor (512,)       mean of current window, L2-norm'd  ← NEW default
  raw_win        tensor (B, 32, 512) raw features → classifier (512-d)
  cond           tensor (B, 32, 768) get_learned_conditioning → UNet (768-d)
  latent_shape   (B, 4, 16, 64)     fixed by Diff-Foley VAE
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
from AudioGRAM.sampler import AblationSampler, VALID_MODES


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
    p = argparse.ArgumentParser(description="AudioGRAM v2: 8-mode guidance ablation")

    # Core
    p.add_argument("--video",   required=True)
    p.add_argument("--modes",   nargs="+", default=list(VALID_MODES),
                   choices=list(VALID_MODES))
    p.add_argument("--samples", type=int,   default=4)
    p.add_argument("--steps",   type=int,   default=50)
    p.add_argument("--out_dir", default="./ablation_results")
    p.add_argument("--seed",    type=int,   default=42)

    # Guidance hyperparams
    p.add_argument("--cfg_scale",   type=float, default=4.5)
    p.add_argument("--cg_scale",    type=float, default=50.0)
    p.add_argument("--gram_eta",    type=float, default=0.1)
    p.add_argument("--gram_warmup", type=float, default=0.3,
                   help="With --use_x0 (default), 0.3 is safe even without warmup.")
    p.add_argument("--gram_lam",    type=float, default=1.0,
                   help="λ: cosine weight in signed_gram / double_gram.")
    p.add_argument("--grad_clip",   type=float, default=1.0)

    # v2 improvements (all on by default)
    p.add_argument("--use_x0",        action=argparse.BooleanOptionalAction, default=True,
                   help="Decode x̂₀ estimate (DPS-x0 style) instead of noisy z_t.")
    p.add_argument("--adaptive_eta",  action=argparse.BooleanOptionalAction, default=True,
                   help="Linearly decay η from gram_eta to 0 over sampling loop.")
    p.add_argument("--per_window_ev", action=argparse.BooleanOptionalAction, default=True,
                   help="Use per-window video embedding instead of global clip mean.")

    # Optional backends
    p.add_argument("--text_prompt",   type=str, default=None,
                   help="Add CLAP text-audio loss.  E.g. 'sound of a gunshot'.")
    p.add_argument("--clap_beta",     type=float, default=0.5,
                   help="Weight on CLAP text-audio auxiliary loss.")
    p.add_argument("--use_cavmae",    action="store_true",
                   help="Use CAV-MAE instead of CAVP as the AV encoder backend. "
                        "Requires downloading cavmae_vgg.pth (see gram_guidance.py).")
    p.add_argument("--cavmae_ckpt",   default="./diff_foley_ckpt/cavmae_vgg.pth")

    # Checkpoint paths
    p.add_argument("--cavp_config", default="./config/Stage1_CAVP.yaml")
    p.add_argument("--cavp_ckpt",   default="./diff_foley_ckpt/cavp_epoch66.ckpt")
    p.add_argument("--ldm_config",  default="./config/Stage2_LDM.yaml")
    p.add_argument("--ldm_ckpt",    default="./diff_foley_ckpt/ldm_epoch240.ckpt")
    p.add_argument("--clf_config",  default="./config/Double_Guidance_Classifier.yaml")
    p.add_argument("--clf_ckpt",    default="./diff_foley_ckpt/double_guidance_classifier.ckpt")

    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args   = parse_args()
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required.")

    _CLASSIFIER_MODES = {"cg", "double", "double_gram"}
    _CAVP_MODES       = {"cosine", "gram", "signed_gram", "double_gram"}

    need_clf  = any(m in args.modes for m in _CLASSIFIER_MODES)
    need_cavp = any(m in args.modes for m in _CAVP_MODES)

    # ── 1. Load models ────────────────────────────────────────────────────────
    extract_cavp = Extract_CAVP_Features(
        fps=4, batch_size=40, device=device,
        config_path=args.cavp_config, ckpt_path=args.cavp_ckpt,
    )
    ldm        = load_model(args.ldm_config, args.ldm_ckpt, "LDM")
    classifier = load_model(args.clf_config, args.clf_ckpt, "Classifier") \
                 if need_clf else None

    # Print active improvements
    print("\n[AudioGRAM v2 settings]")
    print(f"  x0 guidance  : {args.use_x0}")
    print(f"  adaptive eta : {args.adaptive_eta}  (base eta={args.gram_eta})")
    print(f"  per-window ev: {args.per_window_ev}")
    print(f"  text prompt  : {args.text_prompt!r}")
    print(f"  CAV-MAE      : {args.use_cavmae}")

    # ── 2. Build sampler ──────────────────────────────────────────────────────
    sampler = AblationSampler(
        ldm=ldm,
        classifier=classifier,
        device=device,
        cavp_model=extract_cavp.stage1_model if need_cavp else None,
        ddim_steps=args.steps,
        cfg_scale=args.cfg_scale,
        cg_scale=args.cg_scale,
        gram_eta=args.gram_eta,
        gram_warmup=args.gram_warmup,
        gram_lam=args.gram_lam,
        gram_grad_clip=args.grad_clip,
        use_x0_estimate=args.use_x0,
        adaptive_eta=args.adaptive_eta,
        use_cavmae=args.use_cavmae,
        cavmae_ckpt=args.cavmae_ckpt,
        clap_prompt=args.text_prompt,
        clap_beta=args.clap_beta,
    )

    # ── 3. Extract CAVP features ──────────────────────────────────────────────
    print(f"\nExtracting CAVP features: {args.video}")
    tmp_dir = os.path.join(args.out_dir, "_temp")
    os.makedirs(tmp_dir, exist_ok=True)
    cavp_feats, _ = extract_cavp(
        args.video, start_second=0, truncate_second=8.2, tmp_path=tmp_dir,
    )
    # cavp_feats: numpy (T, 512)

    B     = args.samples
    TRUNC = 32

    video_feat = (
        torch.from_numpy(cavp_feats)
        .unsqueeze(0).repeat(B, 1, 1).to(device)
    )   # (B, T, 512)

    window_num = video_feat.shape[1] // TRUNC
    if window_num == 0:
        raise RuntimeError(
            f"Video too short: {video_feat.shape[1]} CAVP frames, need ≥ {TRUNC}."
        )

    # Global clip-level ev (fallback / non-per-window)
    ev_global = F.normalize(
        torch.from_numpy(cavp_feats).mean(dim=0).to(device), dim=-1
    ) if need_cavp else None

    latent_shape = (B, 4, 16, 64)

    # ── 4. Run ablation ───────────────────────────────────────────────────────
    video_name = os.path.splitext(os.path.basename(args.video))[0]

    for mode in args.modes:
        print(f"\n{'='*60}\n  Guidance mode: {mode}\n{'='*60}")
        mode_dir = os.path.join(args.out_dir, video_name, mode)
        os.makedirs(mode_dir, exist_ok=True)

        audio_windows: list = []

        for win_i in range(window_num):
            s = win_i * TRUNC
            e = s + TRUNC

            raw_win = video_feat[:, s:e]                      # (B, 32, 512)
            cond    = ldm.get_learned_conditioning(raw_win)   # (B, 32, 768)
            uncond  = torch.zeros_like(cond)

            # Per-window ev: use local mean instead of global clip mean
            if need_cavp:
                if args.per_window_ev:
                    ev = F.normalize(
                        torch.from_numpy(cavp_feats[s:e]).mean(axis=0).to(device),
                        dim=-1,
                    )   # (512,)  — local, temporally resolved
                else:
                    ev = ev_global  # (512,)  — global mean (v1 behaviour)
            else:
                ev = None

            z_0 = sampler.sample(
                mode=mode,
                cond=cond,
                uncond=uncond,
                raw_video_feat=raw_win,
                latent_shape=latent_shape,
                ev=ev,
                seed=args.seed + win_i,
            )

            mel = ldm.decode_first_stage(z_0)[:, 0, :, :].detach().cpu().numpy()
            audio_windows.append([inverse_op(mel[k]) for k in range(B)])

        for i in range(B):
            wav = np.concatenate([audio_windows[w][i] for w in range(window_num)])
            out = os.path.join(mode_dir, f"sample_{i}.wav")
            sf.write(out, wav, 16000)
            print(f"  saved: {out}")

    print(f"\nDone. Results in: {os.path.join(args.out_dir, video_name)}/")


if __name__ == "__main__":
    main()
