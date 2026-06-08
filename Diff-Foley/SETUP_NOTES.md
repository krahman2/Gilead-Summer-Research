# Diff-Foley — Project & Setup Notes

> Carry-over notes so any machine / fresh chat can pick up where we left off.
> Last updated: 2026-06-03.

---

## 1. Research context (for catching up)

**Summer project:** Training-free multimodal guidance for **assistive** video-to-audio (V2A) generation.

**Research question:** Can training-free GRAM/volume-based multimodal guidance improve the
semantic consistency, temporal synchronization, and *assistive usefulness* of V2A generation
**without retraining** the generative backbone — especially on accessibility-oriented scenes
where a misleading sound cue is costly?

**Why Diff-Foley as the backbone:**
- Video-native V2A (not text-to-audio like AudioLDM).
- Strong temporal sync (CAVP + alignment classifier "double guidance").
- Does **not** use GRAM / volume guidance → leaves room for our novel contribution.
- The MDG paper (arXiv 2509.24550) already applied GRAM volume guidance on **AudioLDM**;
  doing it on **Diff-Foley** (video-native) + assistive evaluation is the distinct angle.

**Related papers (in the parent Gilead folder):**
- `2306.17203v1.pdf` — Diff-Foley (this repo)
- `2301.12503v3.pdf` — AudioLDM (backbone used by MDG)
- `2509.24550v1.pdf` — Training-free Multimodal (volume/GRAM) Guidance = MDG
- `2604.23909v1.pdf` — AMAVA (our prior assistive V2A work)
- `Proposal_SGhose_Kazi-1.pdf` — the funded proposal

---

## 2. Current status / next step

**Goal right now:** Run Diff-Foley **as-is** to generate baseline V2A samples for demo videos.
This establishes the baseline before adding GRAM volume guidance later.

**Decision:** Run on the **lab Linux + CUDA machine** (AILamp / Polaris). See Section 4.

---

## 3. Environment findings (why not Mac / Colab)

- **MacBook Air (arm64, no NVIDIA GPU):** Diff-Foley hardcodes `.cuda()` and pins CUDA-only
  deps (torch 1.13.1, flash-attn). Cannot run as-is.
- **Colab default (Python 3.12 + torch 2.11):** the CAVP encoder needs **mmcv 1.x**
  (`mmcv.runner`, `mmcv.utils`), which has **no wheel** and **won't compile** on torch 2.11.
  Blocker. Would need condacolab (py3.10 + torch2.1 + cu118) to fix.
- **Lab CUDA box:** cleanest — recreate the author's intended env (below).

Note: `flash_attn` is in `requirements.txt` but **not imported anywhere** → skip it.

---

## 4. Lab CUDA setup (DO THIS AT THE LAB)

Assumes a Linux machine with an NVIDIA GPU, conda available, and CUDA 11.x driver.

```bash
# 0) Clone (use YOUR fork if you've made one; see Section 8)
git clone https://github.com/luosiallen/Diff-Foley.git
cd Diff-Foley

# 1) Fresh env — Python 3.8 matches the old mmcv-full 1.7.1 wheels
conda create -n difffoley python=3.8 -y
conda activate difffoley

# 2) ffmpeg (needed for video re-encoding in demo_util.py)
conda install -c conda-forge ffmpeg -y

# 3) PyTorch 1.13.1 + CUDA 11.7 (matches the repo era)
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
  --extra-index-url https://download.pytorch.org/whl/cu117

# 4) mmcv-full 1.7.1 — MUST match torch/cuda (this is the make-or-break dep)
pip install mmcv-full==1.7.1 \
  -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13/index.html

# 5) Remaining inference deps
#    pytorch-lightning 1.8.6 keeps the OLD import path the code uses
#    (`from pytorch_lightning.utilities.distributed import rank_zero_only`)
#    so NO code patch is needed.
pip install pytorch-lightning==1.8.6 omegaconf einops \
  librosa==0.9.2 soundfile opencv-python ftfy regex tqdm

# 6) OpenAI CLIP (demo_util.py does `import clip`)
pip install git+https://github.com/openai/CLIP.git
```

### Download checkpoints (~6 GB → `inference/diff_foley_ckpt/`)

```python
# scripts: run from repo root in the difffoley env
from huggingface_hub import hf_hub_download
import os, shutil
repo = "SimianLuo/Diff-Foley"
need = ["cavp_epoch66.ckpt", "ldm_epoch240.ckpt", "double_guidance_classifier.ckpt"]
dst = "inference/diff_foley_ckpt"; os.makedirs(dst, exist_ok=True)
for f in need:
    p = hf_hub_download(repo_id=repo, filename=f"diff_foley_ckpt/{f}")
    shutil.copy(p, os.path.join(dst, f)); print("ok:", f)
```
(`pip install huggingface_hub` first if missing.)

### Run it

Easiest: open `inference/diff_foley_inference.ipynb` and run top-to-bottom.
The demo videos are already in `inference/demo_videos/` (gun.mp4, drum.mp4, car.mp4).

Default inference params (from the notebook): `cfg_scale=4.5`, `cg_scale=50`,
`steps=25`, sampler `DPM_Solver`, `use_double_guidance=True`.

---

## 5. Standalone generation script (alternative to the notebook)

Save as `inference/run_gen.py`, run from inside `inference/`:

```python
import os, sys, torch, numpy as np, soundfile as sf
from omegaconf import OmegaConf
sys.path.append("/".join(os.getcwd().split("/")[:-1]))  # repo root on path
from diff_foley.util import instantiate_from_config
from demo_util import Extract_CAVP_Features, inverse_op

device = torch.device("cuda")

# ---- Stage 1: CAVP ----
extract_cavp = Extract_CAVP_Features(
    fps=4, batch_size=40, device=device,
    config_path="./config/Stage1_CAVP.yaml",
    ckpt_path="./diff_foley_ckpt/cavp_epoch66.ckpt")

# ---- Stage 2: LDM ----
def load_model(cfg_path, ckpt):
    cfg = OmegaConf.load(cfg_path)
    m = instantiate_from_config(cfg.model)
    sd = torch.load(ckpt, map_location="cpu")["state_dict"]
    m.load_state_dict(sd, strict=False); m.cuda().eval(); return m

ldm = load_model("./config/Stage2_LDM.yaml", "./diff_foley_ckpt/ldm_epoch240.ckpt")

# ---- Double guidance classifier (optional but recommended) ----
use_double_guidance = True
classifier = load_model("./config/Double_Guidance_Classifier.yaml",
                        "./diff_foley_ckpt/double_guidance_classifier.ckpt") if use_double_guidance else None

# ---- Input ----
video_path = "./demo_videos/gun.mp4"
save_path  = "./generate_samples/gun"; os.makedirs(save_path, exist_ok=True)
tmp_path   = "./generate_samples/temp_folder"
start_second, truncate_second = 0, 8.2

cavp_feats, new_video_path = extract_cavp(video_path, start_second, truncate_second, tmp_path=tmp_path)

# ---- Generate ----
sample_num, cfg_scale, cg_scale, steps, sampler = 4, 4.5, 50, 25, "DPM_Solver"
video_feat = torch.from_numpy(cavp_feats).unsqueeze(0).repeat(sample_num, 1, 1).to(device)

truncate_len = 32
window_num = video_feat.shape[1] // truncate_len
audio_list = []
for i in range(window_num):
    s, e = i*truncate_len, (i+1)*truncate_len
    embed = ldm.get_learned_conditioning(video_feat[:, s:e])
    uncond = torch.zeros(embed.shape).to(device)
    if use_double_guidance:
        samples, _ = ldm.sample_log_with_classifier_diff_sampler(
            embed, origin_cond=video_feat, batch_size=video_feat.shape[0],
            sampler_name=sampler, ddim_steps=steps,
            unconditional_guidance_scale=cfg_scale, unconditional_conditioning=uncond,
            classifier=classifier, classifier_guide_scale=cg_scale)
    else:
        samples, _ = ldm.sample_log_diff_sampler(
            embed, batch_size=sample_num, sampler_name=sampler, ddim_steps=steps,
            unconditional_guidance_scale=cfg_scale, unconditional_conditioning=uncond)
    spec = ldm.decode_first_stage(samples)[:, 0, :, :].detach().cpu().numpy()
    audio_list.append([inverse_op(spec[k]) for k in range(spec.shape[0])])

for i in range(sample_num):
    wav = np.concatenate([audio_list[w][i] for w in range(window_num)], 0)
    sf.write(os.path.join(save_path, f"sample_{i}.wav"), wav, 16000)
print("done")
```

---

## 6. Known gotchas

- **GPU required:** code hardcodes `torch.device("cuda")` and `model.cuda()`.
- **mmcv 1.x only:** CAVP uses `mmcv.runner` / `mmcv.utils` (removed in mmcv 2.x). Pin 1.7.1.
- **pytorch-lightning:** use 1.8.6 to keep `pytorch_lightning.utilities.distributed.rank_zero_only`.
  If a newer PL is forced, patch `diff_foley/models/diffusion/ddpm.py` line ~19 to
  `from pytorch_lightning.utilities.rank_zero import rank_zero_only`.
- **fps=4** for CAVP — do not change.
- **32-frame windows:** long videos are split into 32-frame chunks, generated, then concatenated.
- **Griffin-Lim** vocoder (`inverse_op`) is approximate — audio is a bit "phasey". Expected.
- **Colab note:** default runtime (py3.12/torch2.11) breaks mmcv; if you must use Colab,
  use condacolab → py3.10 + torch2.1.0+cu118 + mmcv-full 1.7.1.

---

## 7. Where guidance lives (for the LATER GRAM work)

When we add training-free GRAM/volume guidance, the hook point is the denoising loop,
right where classifier guidance is applied:

- `diff_foley/models/diffusion/ddim.py`
  - `cal_classifier_loglikelihood_grad()` (clearest example of a gradient nudge)
  - `p_sample_ddim_with_classifier()`
- `diff_foley/models/diffusion/dpm_solver/dpm_solver.py`
  - the `guidance_type == "double-guide"` block (~line 1377) — CFG + CG combined
- `diff_foley/models/diffusion/ddpm.py`
  - `sample_log_with_classifier_diff_sampler()` (entry point)
  - `decode_first_stage()` (latent → mel spec; needed to feed GRAM's audio encoder)

Plan: add a second gradient term `- η * ∇_z V(e_v, e_a, e_p)` (GRAM volume) alongside the
existing classifier gradient. GRAM encoders: EVAClip-ViT-G (video), BEATS (audio), BERT (text),
from https://github.com/ispamm/GRAM . Text = assistive scene description (new for Diff-Foley).

---

## 8. Cursor ↔ lab git loop (so edits sync)

To edit in Cursor and run at the lab:

1. Make your own GitHub repo (fork the original or push this clone to a new remote):
   ```bash
   # after creating an empty repo on github, e.g. github.com/<you>/Diff-Foley
   git remote add myfork https://github.com/<you>/Diff-Foley.git
   git add -A && git commit -m "Add setup notes + my changes"
   git push -u myfork main
   ```
2. In Cursor: edit → commit → `git push myfork`.
3. At the lab: `git pull myfork main` → run.

(Keep large checkpoints OUT of git — they're downloaded separately; add
`inference/diff_foley_ckpt/` to `.gitignore`.)
