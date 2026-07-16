# Research Baselines

External SOTA models and encoder upgrades, isolated from the main AudioGRAM inference code.

## Folder layout

```
research_baselines/
  setup_baselines.py          # Clone repos + download HF weights
  run_all_baselines.py        # Unified FoleyBench runner
  hunyuan_foley/              # Tencent HunyuanVideo-Foley
  thinksound/                 # ThinkSound + CoT caption helper
  controlfoley/               # Xiaomi ControlFoley
  encoders/                   # CLAP-HTSAT, CAV-MAE Sync loaders
  upgraded_guidance/          # Drop-in upgrades for our flow stack
  vendor/                     # Cloned third-party repos (gitignored)
  checkpoints/                # Downloaded weights (gitignored)
  outputs/                    # Generated audio (gitignored)
```

## Quick start

```powershell
# 1. Clone repos and download weights (pick what you need)
python research_baselines/setup_baselines.py --all

# Or individually:
python research_baselines/setup_baselines.py --hunyuan --thinksound --controlfoley --cavmae_sync --clap

# 2. Run everything on 5 FoleyBench clips
python research_baselines/run_all_baselines.py `
    --models hunyuan thinksound controlfoley clap_htsat cavmae_sync cot_multimodal `
    --max_videos 5

# 3. Score outputs (reuse existing scorer)
python score_all_models.py `
    --results_dir ./research_baselines/outputs/hunyuan_foley `
    --captions_csv ./foleybench_test/captions.csv `
    --ref_audio ./foleybench_test/audio `
    --modes off `
    --out_csv ./research_baselines/outputs/hunyuan_scores.csv
```

## Individual runners

| Model | Command |
|-------|---------|
| HunyuanVideo-Foley | `python research_baselines/hunyuan_foley/run_foleybench.py --max_videos 10` |
| ThinkSound | `python research_baselines/thinksound/run_foleybench.py --max_videos 5` |
| ControlFoley | `python research_baselines/controlfoley/run_foleybench.py --mode tv2a` |
| CLAP-HTSAT upgrade | `python research_baselines/upgraded_guidance/run_clap_htsat.py --video ... --text_prompt "..."` |
| CAV-MAE Sync upgrade | `python research_baselines/upgraded_guidance/run_cavmae_sync.py --video ... --neg_video ...` |
| CoT + our multimodal | `python research_baselines/thinksound/cot_captions.py --caption "..." --quiet` then `run_foleybench_clip.py --model multimodal` |

## Notes

- **HunyuanVideo-Foley** needs ~8–12 GB VRAM (XL with offload). Linux is primary; Windows may need WSL.
- **ThinkSound / ControlFoley** infer scripts vary by release — check `vendor/*/README.md` after clone.
- **CAV-MAE Sync** retrieval weights: download from [edsonroteia/cav-mae-sync](https://github.com/edsonroteia/cav-mae-sync) into `checkpoints/cavmae_sync/`.
- **CLAP-HTSAT** is a one-line model swap via `AudioGRAM_Flow_CLAP` (`laion/clap-htsat-fused`).

## CoT captions (low effort, high value)

ThinkSound's key idea without their full pipeline:

```powershell
python research_baselines/thinksound/cot_captions.py `
    --caption "A dog barks at the mailman" --quiet
```

Pipe the enriched text into our existing multimodal flow model.
