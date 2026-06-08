# Project context (conversation carry-over)

> **This file replaces chat history.** Cursor chats do not sync across machines.
> Update this when you make important decisions.

Last updated: 2026-06-08

---

## One-line goal

Add **training-free GRAM/volume multimodal guidance** on top of **Diff-Foley** (video-native V2A),
then evaluate on **assistive-perception** scenes — without retraining the diffusion backbone.

---

## Key decisions (already made)

| Decision | Choice | Why |
|----------|--------|-----|
| Backbone | **Diff-Foley** (not AudioLDM) | Video-native, strong temporal sync, no GRAM yet → clearer novelty vs MDG paper |
| MDG paper role | Reference / baseline idea | Already did volume guidance on AudioLDM; we extend to Diff-Foley + assistive eval |
| Training | **No full retraining** this summer | Realistic scope: pretrained checkpoints + inference-time guidance |
| Mac local run | **No** (for now) | Code hardcodes CUDA; mmcv 1.x needs old torch stack |
| Colab | Tried; blocked on **mmcv** vs py3.12/torch2.11 | Lab CUDA is the clean "run as-is" path |
| GRAM roles | **Guidance first** (not replace CAVP) | CAVP stays as LDM conditioning; GRAM volume nudges latents at denoising time |
| Text input | Scene descriptions (assistive) | Diff-Foley doesn't use text today; GRAM enables tri-modal (video+audio+text) |

---

## Research question (working)

Can training-free GRAM/volume-based multimodal guidance improve semantic consistency,
temporal synchronization, and assistive usefulness of Diff-Foley-style V2A generation
without retraining — on accessibility-oriented environmental scenes?

---

## Diff-Foley pipeline (mental model)

```
video → CAVP features → LDM (cross-attn) → latent → mel spec → Griffin-Lim → wav
                              ↑
                    double guidance (CFG + alignment classifier)
```

**Future hook:** add `- η ∇ volume` alongside classifier gradient in:
- `diff_foley/models/diffusion/ddim.py` (`cal_classifier_loglikelihood_grad`)
- `diff_foley/models/diffusion/dpm_solver/dpm_solver.py` (`double-guide` block)

---

## Concepts we covered (short)

- **wav2spec.py:** waveform → log-mel → normalize to [0,1] for training
- **CAVP:** CLIP-style contrastive A-V features + temporal contrast; Diff-Foley's Stage 1
- **CFG:** conditional vs unconditional noise blend at inference
- **Classifier guidance:** alignment classifier gradient pushes synced audio-video pairs
- **GRAM volume:** tri-modal geometry in embedding space; small volume = aligned
- **Newer than CAVP:** CAV-MAE Sync, SCAV, GRAM, WAVE — we are not swapping CAVP now

---

## Environment (lab)

- Python 3.8, torch 1.13.1+cu117, **mmcv-full 1.7.1**, pytorch-lightning 1.8.6
- See `Diff-Foley/requirements-inference.txt` and `scripts/setup_lab_env.sh`
- Checkpoints from Hugging Face `SimianLuo/Diff-Foley` (not in git)

---

## Next actions

1. Push this repo to your GitHub fork
2. At lab: clone → `setup_lab_env.sh` → `download_checkpoints.py` → `inference/run_gen.py`
3. Confirm baseline samples on `demo_videos/gun.mp4` (etc.)
4. Then start GRAM guidance integration

---

## Open questions (not decided yet)

- Exact assistive clip list + human eval protocol
- Whether to compare against MDG-on-AudioLDM as optional reference baseline
- Prompt strategy for GRAM text (human captions vs VLM like AMAVA/Gemini)
