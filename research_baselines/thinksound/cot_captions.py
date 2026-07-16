# -*- coding: utf-8 -*-
"""
Chain-of-thought caption enrichment for video-to-audio.

ThinkSound uses an MLLM to reason about what sounds should occur before
generation. This module provides a lightweight version we can plug into
AudioGRAM_Flow_CLAP without running the full ThinkSound pipeline.

Usage
-----
python research_baselines/thinksound/cot_captions.py \\
    --caption "A dog barks" --video foleybench_test/videos/1.mp4

# Pipe into our multimodal flow model:
python run_foleybench_clip.py --model multimodal \\
    --caption "$(python research_baselines/thinksound/cot_captions.py --caption '...' --quiet)"
"""
from __future__ import annotations
import argparse
import re


COT_TEMPLATE = """\
Sound design plan:
1. Identify the main sound source and action from the scene.
2. Describe the acoustic environment (indoor/outdoor, reverb, background noise).
3. Note timing: when sounds start, peak, and end relative to the video.
4. Specify texture and intensity (sharp/soft, loud/quiet).

Scene caption: {caption}
Detailed foley description: """


def enrich_caption(caption: str, video_path: str | None = None, use_mllm: bool = False) -> str:
    """
    Return an enriched text prompt for audio generation.

    Default: structured template expansion (no extra model).
    Optional: set use_mllm=True to call a local HF model if installed.
    """
    caption = caption.strip()
    if not caption:
        caption = "audio matching the video"

    if use_mllm and video_path:
        try:
            return _mllm_caption(caption, video_path)
        except Exception:
            pass

    # Rule-based expansion — fast, works offline
    base = caption.rstrip(".")
    parts = [
        f"The audio should depict: {base}.",
        "Match the timing of visible actions in the video.",
        "Include realistic ambient context appropriate to the scene.",
        "Prioritize clear, synchronized foley over music or speech.",
    ]
    if _looks_like_impact(base):
        parts.append("Emphasize sharp transient onset and natural decay.")
    if _looks_like_continuous(base):
        parts.append("Maintain steady texture with subtle variation over time.")
    return " ".join(parts)


def _looks_like_impact(text: str) -> bool:
    return bool(re.search(r"\b(hit|crash|slam|bang|knock|clap|gun|explod|drop)\b", text, re.I))


def _looks_like_continuous(text: str) -> bool:
    return bool(re.search(r"\b(rain|wind|engine|motor|stream|hum|buzz|drift|race)\b", text, re.I))


def _mllm_caption(caption: str, video_path: str) -> str:
    """Optional: Qwen2-VL or similar for richer CoT (requires transformers + GPU)."""
    from transformers import AutoProcessor, AutoModelForVision2Seq
    import torch

    model_id = "Qwen/Qwen2-VL-2B-Instruct"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForVision2Seq.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="auto",
    )
    prompt = COT_TEMPLATE.format(caption=caption)
    messages = [{
        "role": "user",
        "content": [
            {"type": "video", "video": video_path},
            {"type": "text", "text": prompt},
        ],
    }]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
    inputs = inputs.to(model.device)
    out = model.generate(**inputs, max_new_tokens=128)
    text = processor.decode(out[0], skip_special_tokens=True)
    return text.strip() or enrich_caption(caption, use_mllm=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--caption", required=True)
    p.add_argument("--video", default=None)
    p.add_argument("--use_mllm", action="store_true")
    p.add_argument("--quiet", action="store_true", help="Print caption only (for shell piping)")
    args = p.parse_args()

    result = enrich_caption(args.caption, args.video, args.use_mllm)
    if args.quiet:
        print(result)
    else:
        print("Original:", args.caption)
        print("Enriched:", result)


if __name__ == "__main__":
    main()
