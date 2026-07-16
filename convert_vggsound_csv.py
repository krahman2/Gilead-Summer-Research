import csv, json
from pathlib import Path

ROOT = Path(__file__).parent
COLS = ["youtube_id", "start_seconds", "label", "split"]

rows = []
with open(ROOT / "vggsound_test" / "vggsound.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f, fieldnames=COLS):
        rows.append(row)

out = ROOT / "vggsound_test" / "vggsound_annotations.json"
out.write_text(json.dumps(rows))
print(f"Saved {len(rows)} total annotations ? {out}")

test = [r for r in rows if r["split"] == "test"]
print(f"Test split : {len(test)} clips")
classes = set(r["label"] for r in test)
print(f"Classes    : {len(classes)}")
print("Sample entries:")
for r in test[:3]:
    print(f"  {r['youtube_id']}  t={r['start_seconds']}s  [{r['label']}]")
