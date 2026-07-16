# -*- coding: utf-8 -*-
"""
score_all_models.py
===================
Score ALL AudioGRAM model outputs with CAVP + CLAP + CLAP-FAD and
print a single comparison table.

Works with both:
  - Demo video results  (ablation_results_flow/<video>/<mode>/sample_N.wav)
  - FoleyBench results  (foleybench_eval/generated/<clip_id>/<mode>/sample_N.wav)

Usage
-----
# FoleyBench (reads captions from captions.csv for CLAP)
python score_all_models.py ^
    --results_dir  ./foleybench_eval/generated ^
    --captions_csv ./foleybench_test/captions.csv ^
    --ref_audio    ./foleybench_test/audio ^
    --modes        off signed_gram signed_gram_contrastive cavmae_contrastive multimodal

# Demo videos (you supply one text prompt per video via --demo_prompts)
python score_all_models.py ^
    --results_dir  ./ablation_results_demo ^
    --demo_prompts "gun:sound of a gunshot" "car:sound of a car engine" "drum:sound of drums"
"""
from __future__ import annotations
import multiprocessing
multiprocessing.freeze_support()

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Diff-Foley" / "inference"))
sys.path.insert(0, str(_ROOT / "Diff-Foley"))

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir",  required=True,
                   help="Root dir: <results_dir>/<video_or_clip>/<mode>/sample_N.wav")
    p.add_argument("--captions_csv", default=None,
                   help="FoleyBench captions CSV for per-video CLAP prompts")
    p.add_argument("--ref_audio",    default=None,
                   help="Directory of ground-truth WAVs for FAD (optional)")
    p.add_argument("--modes",        nargs="+",
                   default=["off", "signed_gram",
                             "signed_gram_contrastive",
                             "cavmae_contrastive",
                             "multimodal"])
    p.add_argument("--cavp_config",  default="config/Stage1_CAVP.yaml")
    p.add_argument("--cavp_ckpt",    default="diff_foley_ckpt/cavp_epoch66.ckpt")
    p.add_argument("--clap_model",   default="laion/larger_clap_general")
    p.add_argument("--demo_prompts", nargs="*", default=[],
                   help="For demo mode: 'video_name:text prompt' pairs")
    p.add_argument("--device",       default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--skip_cavp",    action="store_true")
    p.add_argument("--skip_clap",    action="store_true")
    p.add_argument("--skip_fad",     action="store_true")
    p.add_argument("--out_csv",      default=None,
                   help="Save summary CSV here (default: results_dir/../score_summary.csv)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Load models
# ---------------------------------------------------------------------------

def load_cavp(cavp_config, cavp_ckpt, device):
    from demo_util import Extract_CAVP_Features
    orig = os.getcwd()
    os.chdir(_ROOT / "Diff-Foley" / "inference")
    ext = Extract_CAVP_Features(
        fps=4, batch_size=40, device=device,
        config_path=cavp_config, ckpt_path=cavp_ckpt,
    )
    os.chdir(orig)
    return ext


def load_clap(model_name: str, device):
    from transformers import ClapModel, ClapProcessor
    print(f"Loading CLAP ({model_name})...")
    proc  = ClapProcessor.from_pretrained(model_name)
    model = ClapModel.from_pretrained(model_name).to(device).eval()
    return model, proc


# ---------------------------------------------------------------------------
# CAVP scoring  (mel params match eval_cavp_cosine.py / LDM training)
# ---------------------------------------------------------------------------

_CAVP_SR      = 22050
_CAVP_N_FFT   = 1024
_CAVP_HOP     = 256
_CAVP_N_MELS  = 128
_CAVP_FMIN    = 125
_CAVP_FMAX    = 7600
_CAVP_FRAMES  = 512


def _wav_to_cavp_mel(wav_path: str) -> torch.Tensor | None:
    """Load a WAV and return (1, 128, 512) mel matching CAVP training."""
    try:
        import librosa
        wav, sr = librosa.load(wav_path, sr=_CAVP_SR, mono=True)
        mel = librosa.feature.melspectrogram(
            y=wav, sr=_CAVP_SR,
            n_fft=_CAVP_N_FFT, hop_length=_CAVP_HOP,
            n_mels=_CAVP_N_MELS, fmin=_CAVP_FMIN, fmax=_CAVP_FMAX,
            power=1.0,
        )
        mel = (np.log10(np.maximum(mel, 1e-8)) * 20 + 100) / 100  # [0,1]
        T = mel.shape[1]
        if T < _CAVP_FRAMES:
            mel = np.pad(mel, ((0, 0), (0, _CAVP_FRAMES - T)))
        else:
            mel = mel[:, :_CAVP_FRAMES]
        return torch.from_numpy(mel).float().unsqueeze(0)   # (1, 128, 512)
    except Exception as e:
        print(f"  [mel err] {wav_path}: {e}")
        return None


# Cache: video_path -> ev tensor (avoid re-extracting per wav)
_ev_cache: dict[str, torch.Tensor] = {}

@torch.no_grad()
def cavp_score_wav(wav_path: str, video_path: str, cavp_ext, duration: float,
                   tmp_dir: Path, device) -> float | None:
    """CAVP cosine similarity between a .wav and a video."""
    try:
        # Video embedding (cached per video)
        if video_path not in _ev_cache:
            orig = os.getcwd()
            os.chdir(_ROOT / "Diff-Foley" / "inference")
            feats, _ = cavp_ext(video_path, start_second=0,
                                 truncate_second=duration, tmp_path=str(tmp_dir))
            os.chdir(orig)
            ev = F.normalize(torch.from_numpy(feats).mean(0).to(device).float(), dim=0)
            _ev_cache[video_path] = ev

        ev = _ev_cache[video_path]

        # Audio embedding
        mel = _wav_to_cavp_mel(wav_path)
        if mel is None:
            return None
        cavp_model = cavp_ext.stage1_model
        ea = cavp_model.encode_spec(mel.to(device), normalize=True)
        if ea.dim() == 3:
            ea = ea.mean(dim=-1)
        ea = F.normalize(ea.squeeze(0), dim=0)

        return float((ea * ev).sum().item())
    except Exception as e:
        print(f"  [CAVP err] {wav_path}: {e}")
        return None


# ---------------------------------------------------------------------------
# CLAP scoring
# ---------------------------------------------------------------------------

SR_CLAP = 48_000

def load_wav_48k(path: str) -> torch.Tensor | None:
    try:
        import soundfile as sf
        import librosa
        wav, sr = sf.read(path)
        if wav.ndim > 1: wav = wav.mean(axis=1)
        if sr != SR_CLAP:
            wav = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=SR_CLAP)
        return torch.tensor(wav, dtype=torch.float32)
    except Exception as e:
        print(f"  [load err] {path}: {e}")
        return None


@torch.no_grad()
def clap_score(wav_tensor: torch.Tensor, text: str,
               clap_model, clap_proc, device) -> float | None:
    try:
        inp_a = clap_proc(audios=[wav_tensor.numpy()], return_tensors="pt",
                          sampling_rate=SR_CLAP, padding=True).to(device)
        ea = clap_model.get_audio_features(**inp_a)
        inp_t = clap_proc(text=[text], return_tensors="pt", padding=True).to(device)
        et = clap_model.get_text_features(**inp_t)
        ea = F.normalize(ea.squeeze(0), dim=0)
        et = F.normalize(et.squeeze(0), dim=0)
        return float((ea * et).sum().item())
    except Exception as e:
        print(f"  [CLAP err] {e}")
        return None


# ---------------------------------------------------------------------------
# CLAP-FAD
# ---------------------------------------------------------------------------

def clap_fad(gen_wavs: list[str], ref_wavs: list[str],
             clap_model, clap_proc, device) -> float | None:
    """Compute FAD using CLAP embeddings."""
    def embed_wavs(paths):
        embs = []
        for p in paths:
            wav = load_wav_48k(p)
            if wav is None: continue
            with torch.no_grad():
                inp = clap_proc(audios=[wav.numpy()], return_tensors="pt",
                                sampling_rate=SR_CLAP, padding=True).to(device)
                e = clap_model.get_audio_features(**inp)
                embs.append(F.normalize(e.squeeze(0), dim=0).cpu().numpy())
        return np.stack(embs) if embs else None

    gen_emb = embed_wavs(gen_wavs)
    ref_emb = embed_wavs(ref_wavs)
    if gen_emb is None or ref_emb is None:
        return None

    mu1, sigma1 = gen_emb.mean(0), np.cov(gen_emb, rowvar=False)
    mu2, sigma2 = ref_emb.mean(0), np.cov(ref_emb, rowvar=False)

    diff = mu1 - mu2
    from scipy import linalg
    eps = 1e-6
    if sigma1.ndim < 2: sigma1 = np.diag(np.full(len(mu1), float(sigma1)))
    if sigma2.ndim < 2: sigma2 = np.diag(np.full(len(mu2), float(sigma2)))
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fad = float(diff @ diff + np.trace(sigma1 + sigma2 - 2 * covmean))
    return fad


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args   = parse_args()
    device = torch.device(args.device)
    results_dir = Path(args.results_dir)

    # ?? Read captions ??????????????????????????????????????????????????????????
    captions: dict[str, str] = {}
    if args.captions_csv:
        with open(args.captions_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                cid = str(row.get("id", row.get("clip_id", ""))).strip()
                cap = str(row.get("caption", "")).strip()
                if cid: captions[cid] = cap
    for item in args.demo_prompts:
        name, _, prompt = item.partition(":")
        captions[name.strip()] = prompt.strip()

    # ?? Discover video/clip directories ???????????????????????????????????????
    video_dirs = [d for d in sorted(results_dir.iterdir())
                  if d.is_dir() and not d.name.startswith("_")]

    print(f"\nScoring {len(video_dirs)} clips, modes: {args.modes}")
    print(f"Device: {device}\n")

    # ?? Load scoring models ????????????????????????????????????????????????????
    cavp_ext   = None
    clap_model = None
    clap_proc  = None

    if not args.skip_cavp:
        try:
            cavp_ext = load_cavp(args.cavp_config, args.cavp_ckpt, device)
        except Exception as e:
            print(f"[warn] CAVP load failed: {e}")

    if not args.skip_clap:
        try:
            clap_model, clap_proc = load_clap(args.clap_model, device)
        except Exception as e:
            print(f"[warn] CLAP load failed: {e}")

    # ?? Per-clip scoring ???????????????????????????????????????????????????????
    # scores[mode][metric] = list of floats
    scores: dict[str, dict[str, list]] = {
        m: {"cavp": [], "clap": [], "fad_wavs": []} for m in args.modes
    }

    for vd in video_dirs:
        clip_id  = vd.name
        caption  = captions.get(clip_id, "")
        tmp_dir  = vd / "_score_temp"
        tmp_dir.mkdir(exist_ok=True)

        # Find original video for CAVP
        # Look in foleybench_test/videos/ or ablation_results_flow/ etc.
        video_candidates = [
            _ROOT / "foleybench_test" / "videos" / f"{clip_id}.mp4",
            _ROOT / "Diff-Foley" / "inference" / "demo_videos" / f"{clip_id}.mp4",
        ]
        vid_path = next((v for v in video_candidates if v.exists()), None)

        ref_wav = None
        if args.ref_audio:
            ref_wav = Path(args.ref_audio) / f"{clip_id}.wav"
            if not ref_wav.exists():
                ref_wav = None

        for mode in args.modes:
            mode_dir = vd / mode
            if not mode_dir.exists():
                continue
            wavs = sorted(mode_dir.glob("*.wav"))
            if not wavs:
                continue

            for wav_p in wavs:
                # CAVP
                if cavp_ext and vid_path and not args.skip_cavp:
                    score = cavp_score_wav(
                        str(wav_p), str(vid_path), cavp_ext, 8.0, tmp_dir, device
                    )
                    if score is not None:
                        scores[mode]["cavp"].append(score)

                # CLAP
                if clap_model and caption and not args.skip_clap:
                    wav_t = load_wav_48k(str(wav_p))
                    if wav_t is not None:
                        sc = clap_score(wav_t, caption, clap_model, clap_proc, device)
                        if sc is not None:
                            scores[mode]["clap"].append(sc)

                scores[mode]["fad_wavs"].append(str(wav_p))

    # ?? CLAP-FAD ???????????????????????????????????????????????????????????????
    fad_scores: dict[str, float | None] = {}
    if clap_model and args.ref_audio and not args.skip_fad:
        ref_wavs = sorted(Path(args.ref_audio).glob("*.wav"))
        ref_list = [str(r) for r in ref_wavs]
        if ref_list:
            for mode in args.modes:
                gen_list = scores[mode]["fad_wavs"]
                if gen_list:
                    print(f"Computing CLAP-FAD for {mode} ({len(gen_list)} gen vs {len(ref_list)} ref)...")
                    fad_scores[mode] = clap_fad(gen_list, ref_list, clap_model, clap_proc, device)

    # ?? Print table ????????????????????????????????????????????????????????????
    def fmt(vals: list) -> str:
        if not vals: return "  n/a  "
        return f"{np.mean(vals):.4f} +-{np.std(vals):.4f} (n={len(vals)})"

    sep = "-" * 90
    print(sep)
    print(f"{'Mode':<30} {'CAVP':^26} {'CLAP':^26} {'CLAP-FAD':>8}")
    print(sep)
    rows = []
    for mode in args.modes:
        cavp_vals = scores[mode]["cavp"]
        clap_vals = scores[mode]["clap"]
        fad_val   = fad_scores.get(mode, None)
        fad_s     = f"{fad_val:.2f}" if fad_val is not None else "   n/a"
        rows.append((mode, cavp_vals, clap_vals, fad_s))

    for mode, cv, lv, fad_s in rows:
        print(f"{mode:<30} {fmt(cv):<26} {fmt(lv):<26} {fad_s:>8}")
    print(sep)

    # ?? Save CSV ???????????????????????????????????????????????????????????????
    out_csv = Path(args.out_csv) if args.out_csv else Path(args.results_dir).parent / "score_summary_all.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mode", "cavp_mean", "cavp_std", "cavp_n",
                     "clap_mean", "clap_std", "clap_n", "clap_fad"])
        for mode, cv, lv, fad_s in rows:
            w.writerow([
                mode,
                f"{np.mean(cv):.5f}" if cv else "",
                f"{np.std(cv):.5f}"  if cv else "",
                len(cv),
                f"{np.mean(lv):.5f}" if lv else "",
                f"{np.std(lv):.5f}"  if lv else "",
                len(lv),
                fad_s,
            ])
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
