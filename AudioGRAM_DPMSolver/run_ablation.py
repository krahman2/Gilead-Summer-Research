"""
AudioGRAM_DPMSolver — ablation runner using DPM-Solver-2.

Why this is different from AudioGRAM/run_ablation.py
------------------------------------------------------
AudioGRAM uses DDIM at 50 steps.  This runner uses DPM-Solver-2 at 25 steps,
identical to Diff-Foley's original run_gen.py.

The key comparison this enables:
  AudioGRAM_DPMSolver cosine      vs  AudioGRAM cosine
                      signed_gram vs              signed_gram
                      double      vs  run_gen.py (exact match expected)

If DPMSolver + cosine/signed_gram scores better than DDIM + cosine/signed_gram,
it means the solver quality matters (and we should port AudioGRAM to DPM-Solver).
If they're similar, the guidance mechanism is the dominant factor.

Usage (from Diff-Foley/inference/):
    python ../../AudioGRAM_DPMSolver/run_ablation.py \\
        --video   ./demo_videos/gun.mp4 \\
        --modes   off cfg double cosine signed_gram \\
        --samples 2 \\
        --out_dir ./ablation_results_dpmsolver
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
from AudioGRAM_DPMSolver.sampler import DPMSolverGuidanceSampler, VALID_MODES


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
        description="AudioGRAM_DPMSolver: DPM-Solver-2 + CAVP guidance ablation"
    )
    p.add_argument("--video",   required=True)
    p.add_argument("--modes",   nargs="+", default=list(VALID_MODES),
                   choices=list(VALID_MODES))
    p.add_argument("--samples", type=int,   default=2)
    p.add_argument("--steps",   type=int,   default=25,
                   help="DPM-Solver NFE (default 25, matching run_gen.py)")
    p.add_argument("--out_dir", default="./ablation_results_dpmsolver")
    p.add_argument("--seed",    type=int,   default=42)

    # Guidance hyperparams
    p.add_argument("--cfg_scale",    type=float, default=4.5)
    p.add_argument("--cg_scale",     type=float, default=50.0)
    p.add_argument("--gram_eta",     type=float, default=0.1)
    p.add_argument("--gram_warmup",  type=float, default=0.3)
    p.add_argument("--gram_lam",     type=float, default=1.0)
    p.add_argument("--grad_clip",    type=float, default=1.0)

    # Checkpoint paths
    p.add_argument("--cavp_config",  default="./config/Stage1_CAVP.yaml")
    p.add_argument("--cavp_ckpt",    default="./diff_foley_ckpt/cavp_epoch66.ckpt")
    p.add_argument("--ldm_config",   default="./config/Stage2_LDM.yaml")
    p.add_argument("--ldm_ckpt",     default="./diff_foley_ckpt/ldm_epoch240.ckpt")
    p.add_argument("--clf_config",   default="./config/Double_Guidance_Classifier.yaml")
    p.add_argument("--clf_ckpt",     default="./diff_foley_ckpt/double_guidance_classifier.ckpt")

    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args   = parse_args()
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required.")

    _CLASSIFIER_MODES = {"double"}
    _CAVP_MODES       = {"cosine", "signed_gram"}

    need_clf  = any(m in args.modes for m in _CLASSIFIER_MODES)
    need_cavp = any(m in args.modes for m in _CAVP_MODES)

    # ── 1. Extract CAVP features ──────────────────────────────────────────────
    print("\n[1/3] Extracting CAVP features...")
    extract_cavp = Extract_CAVP_Features(
        fps=4, batch_size=40, device=device,
        config_path=args.cavp_config, ckpt_path=args.cavp_ckpt,
    )
    tmp_dir = os.path.join(args.out_dir, "_temp")
    os.makedirs(tmp_dir, exist_ok=True)
    cavp_feats, _ = extract_cavp(
        args.video, start_second=0, truncate_second=8.2, tmp_path=tmp_dir,
    )   # cavp_feats: numpy (T, 512)

    # ── 2. Load models ────────────────────────────────────────────────────────
    print("\n[2/3] Loading models...")
    ldm        = load_model(args.ldm_config, args.ldm_ckpt, "LDM")
    classifier = load_model(args.clf_config, args.clf_ckpt, "Classifier") \
                 if need_clf else None

    # ── 3. Build sampler ──────────────────────────────────────────────────────
    sampler = DPMSolverGuidanceSampler(
        ldm=ldm,
        classifier=classifier,
        device=device,
        cavp_model=extract_cavp.stage1_model if need_cavp else None,
        dpm_steps=args.steps,
        cfg_scale=args.cfg_scale,
        cg_scale=args.cg_scale,
        gram_eta=args.gram_eta,
        gram_warmup=args.gram_warmup,
        gram_lam=args.gram_lam,
        gram_grad_clip=args.grad_clip,
    )

    print(f"\n[3/3] Sampling — video: {args.video}")
    print(f"  modes={args.modes}  samples={args.samples}  steps={args.steps}")

    video_name = os.path.splitext(os.path.basename(args.video))[0]
    save_dir   = os.path.join(args.out_dir, video_name)
    os.makedirs(save_dir, exist_ok=True)

    WINDOW   = 32
    B        = 1
    T_CAVP   = cavp_feats.shape[0]
    n_wins   = max(1, (T_CAVP + WINDOW // 2) // WINDOW)

    for mode in args.modes:
        for s in range(args.samples):
            seed = args.seed + s
            audio_chunks = []

            for w in range(n_wins):
                t0 = w * WINDOW
                t1 = min(t0 + WINDOW, T_CAVP)

                win_cavp = cavp_feats[t0:t1]
                if win_cavp.shape[0] < WINDOW:
                    pad      = np.zeros((WINDOW - win_cavp.shape[0], 512), dtype=np.float32)
                    win_cavp = np.concatenate([win_cavp, pad], axis=0)

                raw_feat = torch.from_numpy(win_cavp).unsqueeze(0).to(device)
                cond     = ldm.get_learned_conditioning(raw_feat.float())
                uncond   = torch.zeros_like(cond)

                ev_window = torch.from_numpy(cavp_feats[t0:t1]).mean(0)   # (512,)

                z = sampler.sample(
                    mode=mode,
                    cond=cond,
                    uncond=uncond,
                    raw_video_feat=raw_feat,
                    latent_shape=(B, 4, 16, 64),
                    ev=ev_window if mode in _CAVP_MODES else None,
                    seed=seed + w * 100,
                )

                mel_hat = ldm.decode_first_stage(z)
                wav     = inverse_op(mel_hat[0, 0].cpu().float().numpy())
                audio_chunks.append(wav)

            audio    = np.concatenate(audio_chunks)
            out_path = os.path.join(save_dir, f"{mode}_s{s}.wav")
            sf.write(out_path, audio, 22050)
            print(f"  Saved: {out_path}")

    print("\nDone.")
    print(f"\nTo score these results:")
    print(f"  python AudioGRAM/eval_cavp_cosine.py \\")
    print(f"      --video {args.video} \\")
    print(f"      --results_dir {save_dir} \\")
    print(f"      --cavp_config ./config/Stage1_CAVP.yaml \\")
    print(f"      --cavp_ckpt   ./diff_foley_ckpt/cavp_epoch66.ckpt")


if __name__ == "__main__":
    main()
