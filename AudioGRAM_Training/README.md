# AudioGRAM Training — Beat SOTA by Training, Not Just Guidance

This folder is **separate** from inference-only `AudioGRAM_Flow*`. Here we fine-tune
the MMAudio flow backbone with AudioGRAM alignment objectives baked into the loss.

## Strategy

| Phase | What | Why |
|-------|------|-----|
| **1. Fine-tune** | FoleyBench / VGGSound + alignment losses | Hunyuan-style representation alignment at train time beats inference-only GRAM |
| **2. Scale** | Full VGGSound via `MMAudio/training/` | Match MMAudio paper data scale |
| **3. Evaluate** | FoleyBench + Hunyuan/ThinkSound baselines | Compare in `research_baselines/outputs/` |

### Training losses

```
L_total = λ_flow · L_flow_matching          # standard MMAudio objective
        + λ_align · L_cavp_align            # audio ↔ video (CAVP cosine)
        + λ_contrastive · L_gram_contrast   # attract pos video, repel neg video
        + λ_clap · L_clap_align             # audio ↔ caption (CLAP-HTSAT)
```

Inference-only AudioGRAM applies similar terms as **gradients at sample time**.
Training applies them as **supervision on the weights** — the path SOTA models use.

## Folder layout

```
AudioGRAM_Training/
  train.py                         # Main fine-tuning entry point
  configs/train_flow_audiogram.yaml
  losses/                          # Alignment + contrastive losses
  data/foleybench_dataset.py
  scripts/prepare_latents.py       # Optional latent cache
  eval/run_checkpoint.py           # Generate from trained checkpoint
  runs/                            # Checkpoints (gitignored)
  cache/                           # Precomputed latents (gitignored)
```

## Quick start

```powershell
# 1. Ensure FoleyBench data exists
python download_foleybench.py --n 200 --out_dir ./foleybench_test

# 2. Smoke test (2 clips, 1 epoch)
python AudioGRAM_Training/train.py `
    --config AudioGRAM_Training/configs/train_flow_audiogram.yaml `
    --max_train_samples 2 --num_epochs 1

# 3. Full fine-tune on FoleyBench
python AudioGRAM_Training/train.py `
    --config AudioGRAM_Training/configs/train_flow_audiogram.yaml

# 4. Generate from checkpoint
python AudioGRAM_Training/eval/run_checkpoint.py `
    --checkpoint AudioGRAM_Training/runs/audiogram_flow_final.pth `
    --video foleybench_test/videos/5.mp4 `
    --caption "Cars drift on a racetrack" `
    --out AudioGRAM_Training/eval_outputs/5.wav

# 5. Score vs baselines
python score_all_models.py `
    --results_dir ./AudioGRAM_Training/eval_outputs `
    ...
```

## Scaling to beat SOTA

1. **Start here (FoleyBench fine-tune)** — validate that alignment losses improve CLAP/CAVP vs frozen MMAudio.
2. **VGGSound latents** — use `MMAudio/training/extract_audio_latents.py` + `extract_video_latents.py` on full VGGSound.
3. **Multi-GPU** — port `train.py` to MMAudio's Hydra distributed setup (`MMAudio/train.py`) and inject our losses in `Runner.train_fn`.
4. **CAV-MAE Sync encoder** — swap CAVP for Sync in alignment loss once weights are in `research_baselines/checkpoints/cavmae_sync/`.
5. **CoT captions** — enrich training captions via `research_baselines/thinksound/cot_captions.py`.

## Targets (FoleyBench / MMAudio paper)

| Metric | Our baseline | MMAudio paper | HunyuanVideo-Foley |
|--------|-------------|---------------|-------------------|
| CLAP | ~0.24–0.25 | ~0.33 | ~0.33 |
| CAVP | ~0.40 | — | — |
| DeSync | — | 0.80 | 0.74 |

Goal: close the CLAP gap through **training**, not stronger inference guidance alone.

## Related folders

- `research_baselines/` — external SOTA models to benchmark against
- `AudioGRAM_Flow*` — inference-only guidance (current production path)
- `MMAudio/` — upstream flow backbone + full-scale training code
