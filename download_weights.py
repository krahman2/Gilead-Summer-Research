# -*- coding: utf-8 -*-
import urllib.request
from pathlib import Path

weights = Path(__file__).resolve().parent / "av-benchmark" / "weights"
weights.mkdir(parents=True, exist_ok=True)

files = {
    "music_speech_audioset_epoch_15_esc_89.98.pt":
        "https://huggingface.co/lukewys/laion_clap/resolve/main/music_speech_audioset_epoch_15_esc_89.98.pt",
}

for name, url in files.items():
    dst = weights / name
    if dst.exists():
        print(f"Already exists: {name} ({dst.stat().st_size // 1024 // 1024} MB)")
        continue
    print(f"Downloading {name} ...")
    urllib.request.urlretrieve(url, dst)
    print(f"Saved: {dst} ({dst.stat().st_size // 1024 // 1024} MB)")

# Check synchformer
sync = weights / "synchformer_state_dict.pth"
if sync.exists():
    print(f"Synchformer OK ({sync.stat().st_size // 1024 // 1024} MB)")
else:
    print("Synchformer missing - downloading...")
    url = "https://github.com/hkchengrex/MMAudio/releases/download/v0.1/synchformer_state_dict.pth"
    urllib.request.urlretrieve(url, sync)
    print(f"Saved: {sync}")

print("All weights ready.")
