# Zoha's Testing Guide — Download → Run → Score → Compare

This is a focused, step-by-step guide for running the full testing pipeline:  
**download a video → run Diff-Foley → run AudioGRAM → score both → compare results.**

No background context needed — just follow the steps in order.

---

## Prerequisites

1. You have cloned the repo and are on the `Zoha` branch (see `COLLABORATORS_GUIDE.md` steps 1–5)
2. You have a CUDA GPU and the conda `difffoley` environment is activated: `conda activate difffoley`
3. Checkpoints are downloaded to `Diff-Foley/inference/diff_foley_ckpt/`

---

## Step 1 — Install yt-dlp and ffmpeg

These tools download and trim YouTube videos.

```bash
pip install yt-dlp
```

**ffmpeg** (needed for trimming):
- Linux: `sudo apt install ffmpeg`
- Mac: `brew install ffmpeg`
- Windows: download from https://ffmpeg.org/download.html and add to PATH

Verify both work:
```bash
yt-dlp --version
ffmpeg -version
```

---

## Step 2 — Download a test video from YouTube

### Option A — Search by keyword (easiest, most reliable)

```bash
cd Diff-Foley/inference/demo_videos

# Download the best video matching a search query, trim to 10 seconds
yt-dlp "ytsearch1:dog barking close up" \
    --match-filter "duration > 10" \
    -f "bestvideo[ext=mp4]+bestaudio[ext=m4a]/mp4" \
    -o "dog_bark_raw.%(ext)s" \
    --extractor-args "youtube:player_client=android,web"

# Trim to exactly 10 seconds starting at 0:05 (skip intros)
ffmpeg -i dog_bark_raw.mp4 -ss 00:00:05 -t 00:00:10 -c copy dog_bark.mp4
rm dog_bark_raw.mp4
```

### Option B — Use a specific URL

```bash
cd Diff-Foley/inference/demo_videos

yt-dlp "https://www.youtube.com/watch?v=YOUR_VIDEO_ID" \
    -f "bestvideo[ext=mp4]+bestaudio[ext=m4a]/mp4" \
    -o "myvideo_raw.%(ext)s" \
    --extractor-args "youtube:player_client=android,web"

ffmpeg -i myvideo_raw.mp4 -ss 00:00:05 -t 00:00:10 -c copy myvideo.mp4
rm myvideo_raw.mp4
```

### Good video categories to test (based on what Diff-Foley was trained on)

These work best because Diff-Foley was trained on VGGSound, which focuses on:

| Sound type | Example search query |
|---|---|
| Dog barking | `"dog barking close up"` |
| Rain / water | `"heavy rain falling"` |
| Fire crackling | `"campfire crackling close up"` |
| Ocean waves | `"ocean waves crashing beach"` |
| Crowd cheering | `"crowd cheering stadium"` |
| Gunshot | `"gunshot sound effect"` |
| Car engine | `"car engine revving"` |
| Drums | `"drum kit playing"` |
| Piano | `"piano playing close up"` |

### Tip: use the 3 built-in demo videos first

These are already in the repo and don't need to be downloaded:

```
Diff-Foley/inference/demo_videos/gun.mp4
Diff-Foley/inference/demo_videos/car.mp4
Diff-Foley/inference/demo_videos/drum.mp4
```

---

## Step 3 — Run the original Diff-Foley

This is the baseline — the published model without our changes.

```bash
cd Diff-Foley/inference

python run_gen.py \
    --video_path ./demo_videos/dog_bark.mp4 \
    --save_path  ./ablation_results/dog_bark/diff_foley_original_s0.wav
```

Do this **before** AudioGRAM so you have a direct comparison point.  
The output WAV goes to `ablation_results/dog_bark/diff_foley_original_s0.wav`.

Repeat for as many videos as you want:
```bash
python run_gen.py --video_path ./demo_videos/gun.mp4  --save_path ./ablation_results/gun/diff_foley_original_s0.wav
python run_gen.py --video_path ./demo_videos/car.mp4  --save_path ./ablation_results/car/diff_foley_original_s0.wav
python run_gen.py --video_path ./demo_videos/drum.mp4 --save_path ./ablation_results/drum/diff_foley_original_s0.wav
```

---

## Step 4 — Run AudioGRAM on the same video

This runs our system with multiple guidance strategies and saves one WAV per strategy.

```bash
cd Diff-Foley/inference

python ../../AudioGRAM/run_ablation.py \
    --video   ./demo_videos/dog_bark.mp4 \
    --modes   off cfg double cosine signed_gram \
    --samples 2 \
    --steps   50 \
    --out_dir ./ablation_results
```

This creates:
```
ablation_results/dog_bark/
├── off_s0.wav           (no guidance)
├── off_s1.wav
├── cfg_s0.wav           (classifier-free guidance only)
├── cfg_s1.wav
├── double_s0.wav        (Diff-Foley's method, our DDIM reimplementation)
├── double_s1.wav
├── cosine_s0.wav        (our training-free cosine method)
├── cosine_s1.wav
├── signed_gram_s0.wav   (our best method)
└── signed_gram_s1.wav
```

To run all demo videos in one go:

```bash
for VIDEO in gun car drum; do
    python ../../AudioGRAM/run_ablation.py \
        --video   ./demo_videos/${VIDEO}.mp4 \
        --modes   off cfg double cosine signed_gram \
        --samples 2 \
        --out_dir ./ablation_results
done
```

---

## Step 5 — Score and compare all methods

This computes CAVP cosine similarity for every WAV in the results folder.  
Higher = better audio-video alignment.

```bash
cd Diff-Foley/inference

python ../../AudioGRAM/eval_cavp_cosine.py \
    --video       ./demo_videos/dog_bark.mp4 \
    --results_dir ./ablation_results/dog_bark \
    --cavp_config ./config/Stage1_CAVP.yaml \
    --cavp_ckpt   ./diff_foley_ckpt/cavp_epoch66.ckpt
```

### Example output table

```
Condition                N    Mean     Std    Min    Max
---------------------  ---  ------  ------  -----  -----
signed_gram              2   0.413   0.007  0.408  0.419
cosine                   2   0.412   0.008  0.406  0.418
diff_foley_original      1   0.408     —    0.408  0.408
double                   2   0.399   0.010  0.391  0.407
cfg                      2   0.395   0.012  0.385  0.405
off                      2   0.371   0.015  0.359  0.383
```

### What to look for

| Comparison | Interpretation |
|---|---|
| `signed_gram` > `double` | Our training-free method beats Diff-Foley's trained classifier |
| `signed_gram` > `cosine` | The GRAM geometry adds value beyond simple cosine alignment |
| `cosine` > `double` | Even the simpler training-free method beats the trained one |
| `double` > `cosine` | The trained classifier has an advantage (drum, piano categories) |
| `off` lowest | Sanity check — guidance always helps |

---

## Step 6 — Run at scale (many videos)

Once you're comfortable with one video, run across all your downloaded videos:

```bash
cd Diff-Foley/inference

# Run AudioGRAM on all videos in demo_videos/
for VIDEO in demo_videos/*.mp4; do
    NAME=$(basename "$VIDEO" .mp4)
    echo "=== Processing $NAME ==="
    
    # Original Diff-Foley baseline
    python run_gen.py \
        --video_path "$VIDEO" \
        --save_path  "./ablation_results/${NAME}/diff_foley_original_s0.wav"
    
    # AudioGRAM
    python ../../AudioGRAM/run_ablation.py \
        --video   "$VIDEO" \
        --modes   off cfg double cosine signed_gram \
        --samples 4 \
        --out_dir ./ablation_results
done
```

Score everything:

```bash
for VIDEO in demo_videos/*.mp4; do
    NAME=$(basename "$VIDEO" .mp4)
    echo ""
    echo "===== $NAME ====="
    python ../../AudioGRAM/eval_cavp_cosine.py \
        --video       "$VIDEO" \
        --results_dir "./ablation_results/${NAME}" \
        --cavp_config ./config/Stage1_CAVP.yaml \
        --cavp_ckpt   ./diff_foley_ckpt/cavp_epoch66.ckpt
done
```

---

## Quick reference — full pipeline in one block

Copy-paste this to test a single new video from scratch:

```bash
conda activate difffoley
cd "path/to/Gilead-Summer-Research/Diff-Foley/inference"

# 1. Download video (change the search query)
QUERY="rain falling on leaves"
NAME="rain"
yt-dlp "ytsearch1:${QUERY}" \
    --match-filter "duration > 10" \
    -f "bestvideo[ext=mp4]+bestaudio[ext=m4a]/mp4" \
    -o "demo_videos/${NAME}_raw.%(ext)s" \
    --extractor-args "youtube:player_client=android,web"
ffmpeg -i demo_videos/${NAME}_raw.mp4 -ss 5 -t 10 -c copy demo_videos/${NAME}.mp4
rm demo_videos/${NAME}_raw.mp4

# 2. Diff-Foley baseline
mkdir -p ablation_results/${NAME}
python run_gen.py \
    --video_path demo_videos/${NAME}.mp4 \
    --save_path  ablation_results/${NAME}/diff_foley_original_s0.wav

# 3. AudioGRAM (all our modes)
python ../../AudioGRAM/run_ablation.py \
    --video   demo_videos/${NAME}.mp4 \
    --modes   off cfg double cosine signed_gram \
    --samples 2 \
    --out_dir ./ablation_results

# 4. Score and compare
python ../../AudioGRAM/eval_cavp_cosine.py \
    --video       demo_videos/${NAME}.mp4 \
    --results_dir ablation_results/${NAME} \
    --cavp_config ./config/Stage1_CAVP.yaml \
    --cavp_ckpt   ./diff_foley_ckpt/cavp_epoch66.ckpt
```

---

## Common issues

| Error | Fix |
|---|---|
| `CUDA required` | You must have an NVIDIA GPU. Check `nvidia-smi` |
| `FileNotFoundError: config/Stage1_CAVP.yaml` | Run from `Diff-Foley/inference/`, not from the repo root |
| `No such file: diff_foley_ckpt/...` | Download checkpoints (Step 4 in COLLABORATORS_GUIDE.md) |
| `yt-dlp: Video unavailable` | Try a different search query or use `--extractor-args "youtube:player_client=android,web"` |
| `ffmpeg: command not found` | Install ffmpeg and add it to your PATH |
| `UnicodeEncodeError` (Windows only) | Set `PYTHONIOENCODING=utf-8` before running |

---

## Sharing your results

When you have results to share:

```bash
git checkout Zoha
git add AudioGRAM/         # if you made any changes
git commit -m "add results for dog_bark, rain, fire videos"
git push origin Zoha
```

Then open a Pull Request at:  
https://github.com/krahman2/Gilead-Summer-Research/compare

Or just share your score tables with Kazi directly.
