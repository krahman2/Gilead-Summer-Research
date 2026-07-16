"""
FoleyBench / VGGSound-style dataset for AudioGRAM training.

Each sample: video, caption, optional ground-truth audio wav.
Latents are computed on-the-fly via MMAudio VAE encoder.
"""
from __future__ import annotations
import csv
from pathlib import Path

import torch
from torch.utils.data import Dataset
import torchaudio


class FoleyBenchTrainDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        duration_sec: float = 8.0,
        sample_rate: int = 44100,
        max_samples: int | None = None,
    ):
        self.root = Path(root)
        self.duration_sec = duration_sec
        self.sample_rate = sample_rate
        self.samples: list[dict] = []

        csv_path = self.root / "captions.csv"
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                clip_id = str(row.get("id", row.get("clip_id", ""))).strip()
                if not clip_id:
                    continue
                video = self.root / "videos" / f"{clip_id}.mp4"
                audio = self.root / "audio" / f"{clip_id}.wav"
                if not video.is_file():
                    continue
                self.samples.append({
                    "clip_id": clip_id,
                    "video": video,
                    "audio": audio if audio.is_file() else None,
                    "caption": row.get("caption", "audio matching the video").strip(),
                })

        if max_samples:
            self.samples = self.samples[:max_samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        wav = None
        if s["audio"] is not None:
            wav, sr = torchaudio.load(str(s["audio"]))
            if sr != self.sample_rate:
                wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
            max_len = int(self.duration_sec * self.sample_rate)
            wav = wav[:, :max_len]
            if wav.shape[1] < max_len:
                wav = torch.nn.functional.pad(wav, (0, max_len - wav.shape[1]))
        return {
            "clip_id": s["clip_id"],
            "video_path": str(s["video"]),
            "caption": s["caption"],
            "wav": wav,
        }
