# AudioGRAM Weekly Progress Report
**Week of June 30 – July 6, 2026**

---

## Goal This Week

Extend our video-to-audio system (AudioGRAM) with new guidance methods, run them on demo videos and the FoleyBench benchmark, and compare how well generated audio matches the video and caption.

All generation this week used the **MMAudio flow model** — the newer, faster backbone — with guidance layered on top. The older Diff-Foley diffusion model was not used for generation; it only supplies visual features for scoring and some guidance signals.

---

## What We Built

We implemented three new guidance variants on top of the existing flow-based AudioGRAM stack:

| Model | Idea (plain language) |
|-------|----------------------|
| **Contrastive guidance** | Push generated audio toward matching the video, and away from a mismatched “wrong” video |
| **Multimodal (CLAP) guidance** | Same visual matching as before, plus a text signal from the caption |
| **CAV-MAE contrastive** | Same contrastive idea, but using a stronger audio–video encoder (CAV-MAE) instead of CAVP |

We also set up the supporting pieces:

- Downloaded and integrated the CAV-MAE pretrained checkpoint
- Scripts to run generation on demo clips and FoleyBench in batch
- Scripts to score outputs with CAVP (video–audio alignment), CLAP (caption–audio alignment), and CLAP-FAD (distribution similarity to reference audio)

---

## What We Ran

### Demo videos (gun, car, drum)

Short test clips with multiple guidance modes and a few samples each.

**Takeaways:**
- **CAV-MAE contrastive** scored highest on video–audio alignment (CAVP ~0.43 vs ~0.42 for simpler modes)
- **Text / multimodal** modes scored best on caption–audio alignment (CLAP ~0.15–0.16 vs ~0.12 for visual-only)
- CAV-MAE is **much slower** (~10–30 seconds per generation step), so we used fewer steps (10 instead of 25) for those runs

### FoleyBench benchmark (50 clips)

Standard foley evaluation set with video, reference audio, and captions.

**Baseline (already done earlier):** `off`, `cosine`, and `signed_gram` on 49 clips — all three behaved almost identically.

**New this week:** `signed_gram_contrastive` and `multimodal` on 50 clips, 3 samples each (~32 min total generation time).

**CAV-MAE contrastive was not run on the full 50-clip batch** due to runtime.

---

## Results Summary

### FoleyBench (50 clips) — main benchmark numbers

| Guidance mode | Video–audio match (CAVP) | Caption–audio match (CLAP) | CLAP-FAD |
|---------------|---------------------------|----------------------------|----------|
| No guidance (off) | 0.40 | 0.24 | 0.65 |
| Signed Gram | 0.40 | 0.24 | 0.65 |
| **Contrastive** | 0.40 | **0.25** | 0.66 |
| **Multimodal (text + visual)** | 0.40 | **0.25** | 0.66 |

*Higher is better for CAVP and CLAP. Lower is better for FAD.*

**What this means:**
- Baseline guidance modes (`off`, `cosine`, `signed_gram`) show **no meaningful difference** on FoleyBench — differences are within normal run-to-run noise.
- The **new contrastive and multimodal modes improve caption alignment (CLAP) slightly** (~+0.016), but video alignment (CAVP) stays flat.
- Compared to published MMAudio numbers on similar tasks (CLAP ~0.33), we are still **below SOTA**, suggesting room to improve the base model or guidance strength — not just the guidance type.

### Demo videos — qualitative signal

On short demos, patterns were clearer: CAV-MAE helped video matching; text guidance helped caption matching. FoleyBench is harder and noisier, so gains are smaller and harder to see in averages.

---

## Issues We Hit and Fixed

- **Path bugs** when running from different working directories (videos not found on FoleyBench first run — fixed and re-ran successfully)
- **CAV-MAE integration** required adapting to the model’s actual API (no single “encode audio” shortcut)
- **CLAP input format** had to match what the model expects for gradients to work during generation
- **Windows / GPU** — scoring and generation had to run sequentially to avoid crashes; CLAP scoring uses a workaround for paths with spaces

---

## Where Outputs Live

| What | Location |
|------|----------|
| Demo generations | `ablation_results_demo/` |
| Demo scores | `ablation_results_demo/demo_scores.csv` |
| FoleyBench generations | `foleybench_eval/generated/` |
| Full FoleyBench scores | `foleybench_eval/score_summary_all.csv` |
| Baseline-only scores | `foleybench_eval/score_summary_baseline.csv` |

---

## Next Steps

1. **Listen to specific FoleyBench clips** — averages hide per-clip wins/losses. Use `run_foleybench_clip.py` to regenerate and A/B any clip of interest.

2. **Run CAV-MAE contrastive on a small FoleyBench subset** (e.g. 5–10 clips) — it looked promising on demos but is too slow for 50+ clips without a dedicated overnight run.

3. **Tune guidance strength** — current settings may be too weak for FoleyBench; try higher guidance weight (e.g. 0.3–0.5) on a few clips before scaling up.

4. **Scale FoleyBench** — extend from 50 to the full 200-clip test set once a preferred mode and settings are chosen.

5. **Optional metrics** — PANN-FAD and other MMAudio paper metrics were deferred due to tooling crashes on Windows; revisit if needed for paper-style comparison.

6. **Decide focus** — contrastive vs multimodal vs CAV-MAE based on listening tests, not just CSV averages.

---

## Bottom Line

This week we went from “three guidance ideas on paper” to **working code, demo runs, and a 50-clip FoleyBench evaluation** on the flow model. The new contrastive and multimodal guidance show a **small but consistent CLAP bump** on FoleyBench; video alignment and FAD are unchanged. Demo runs suggest **CAV-MAE is the most promising direction for video matching**, but it needs a targeted efficiency pass before large-scale benchmarks. The immediate priority is **qualitative listening on hard clips** and **light hyperparameter tuning** before committing to a full 200-clip run.
