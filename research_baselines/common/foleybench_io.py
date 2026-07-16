"""Load FoleyBench clips for baseline evaluation."""
from __future__ import annotations
import csv
from pathlib import Path

from .paths import FOLEYBENCH_CAPTIONS, FOLEYBENCH_VIDEOS, ROOT


def _resolve(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_file():
        return p
    candidate = ROOT / path_str
    if candidate.is_file():
        return candidate
    return p


def load_captions(csv_path: Path | None = None) -> dict[str, str]:
    csv_path = csv_path or FOLEYBENCH_CAPTIONS
    out: dict[str, str] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            clip_id = str(row.get("id", row.get("clip_id", ""))).strip()
            caption = str(row.get("caption", "")).strip()
            if clip_id:
                out[clip_id] = caption
    return out


def iter_clips(
    max_videos: int | None = None,
    csv_path: Path | None = None,
) -> list[tuple[str, Path, str]]:
    """Return [(clip_id, video_path, caption), ...] sorted by numeric id."""
    captions = load_captions(csv_path)
    videos = sorted(
        FOLEYBENCH_VIDEOS.glob("*.mp4"),
        key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem,
    )
    clips: list[tuple[str, Path, str]] = []
    for v in videos:
        clip_id = v.stem
        caption = captions.get(clip_id, "audio matching the video")
        clips.append((clip_id, v.resolve(), caption))
    if max_videos:
        clips = clips[:max_videos]
    return clips
